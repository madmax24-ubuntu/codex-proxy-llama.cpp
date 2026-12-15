#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


VERSION = "1.1.0"
MARKER = "generated_by_codex_proxy_llama_cpp"


@dataclass
class Settings:
    upstream: str
    model: str
    display_name: str
    codex_home: Path
    proxy_host: str
    proxy_port: int
    live_context: int
    usable_context: int
    advertised_context: int
    effective_percent: int
    auto_compact: int
    profile: str
    language: str
    reasoning_effort: str
    reasoning_levels: list[str]
    thinking_mode: str
    reasoning_budgets: dict[str, int]
    input_modalities: list[str]
    subagents: bool = False
    user_input: bool = False
    windows_mxc: bool = False


def request_json(url: str, timeout: float = 10) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    if os.environ.get("LLAMA_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['LLAMA_API_KEY']}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def normalize_upstream(value: str) -> str:
    value = value.strip().rstrip("/")
    if value.endswith("/v1"):
        value = value[:-3]
    parsed = urllib.parse.urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("upstream must be an http(s) URL such as http://127.0.0.1:8080")
    if parsed.path not in {"", "/"}:
        raise ValueError("upstream must not contain a path; /v1 is added automatically")
    return value.rstrip("/")


def probe_models(upstream: str) -> list[dict[str, Any]]:
    payload = request_json(f"{upstream}/v1/models")
    models = payload.get("data")
    if not isinstance(models, list) or not models:
        raise RuntimeError("/v1/models returned no models")
    return [item for item in models if isinstance(item, dict)]


def model_context(model: dict[str, Any]) -> int:
    values = [
        model.get("meta", {}).get("n_ctx") if isinstance(model.get("meta"), dict) else None,
        model.get("context_window"),
        model.get("max_model_len"),
    ]
    for value in values:
        try:
            number = int(value)
            if number > 0:
                return number
        except (TypeError, ValueError):
            pass
    return 0


def advertised_for_exact_effective(target: int, percent: int) -> int:
    candidate = math.ceil(target * 100 / percent)
    while math.floor(candidate * percent / 100) > target:
        candidate -= 1
    while math.floor((candidate + 1) * percent / 100) <= target:
        candidate += 1
    return candidate


def available_port(host: str, preferred: int) -> int:
    for port in range(preferred, preferred + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"no free port found in range {preferred}-{preferred + 99}")


def prompt(label: str, default: str) -> str:
    answer = input(f"{label} [{default}]: ").strip()
    return answer or default


def choose_model(models: list[dict[str, Any]], requested: str | None, interactive: bool) -> dict[str, Any]:
    if requested:
        match = next((item for item in models if str(item.get("id")) == requested), None)
        if not match:
            ids = ", ".join(str(item.get("id")) for item in models)
            raise ValueError(f"model {requested!r} was not found; available: {ids}")
        return match
    if len(models) == 1 or not interactive:
        return models[0]
    print("Available models:")
    for index, item in enumerate(models, 1):
        context = model_context(item)
        suffix = f", n_ctx={context}" if context else ""
        print(f"  {index}. {item.get('id')}{suffix}")
    selected = int(prompt("Model number", "1"))
    if selected < 1 or selected > len(models):
        raise ValueError("model number is out of range")
    return models[selected - 1]


def detect_profile(model_id: str, requested: str) -> str:
    if requested != "auto":
        return requested
    return "qwen" if "qwen" in model_id.lower() else "generic"


def profile_defaults(profile: str) -> tuple[list[str], str, str, dict[str, int]]:
    if profile == "qwen":
        return ["low", "medium", "xhigh"], "xhigh", "qwen", {"low": 1024, "medium": 2048, "high": 0, "xhigh": 4096}
    return ["low", "medium", "high"], "high", "generic", {"low": 0, "medium": 0, "high": 0, "xhigh": 0}


def toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def language_instruction(language: str) -> str:
    if not language:
        return ""
    return (
        f"Always communicate with the user in {language}. All progress updates, status messages, and notifications before tool calls must be strictly in {language}. Never switch languages because code, logs, tools, or "
        f"documentation use another language. Preserve code, commands, identifiers, paths, and exact errors as written."
    )


def render_config(settings: Settings) -> str:
    catalog_path = settings.codex_home / "model_catalog.json"
    provider = "llamacpp_proxy"
    compact_prompt = (
        "Interrupted. You are creating a CONTEXT CHECKPOINT SUMMARY for the next model. Output only a dense checkpoint "
        "whose first line is # CONTEXT CHECKPOINT SUMMARY. Use these Markdown headings in order: ## CURRENT TASK, "
        "## WORK COMPLETED, ## DECISIONS AND CONSTRAINTS, ## STATE SNAPSHOT, ## OPEN ISSUES, ## PARKED TASKS, "
        "## NEXT ACTION. Preserve the current request, exact progress, changed files, tests, decisions, constraints, errors, "
        "identifiers, numeric limits, and next concrete action. Merge still-relevant facts from older checkpoints without "
        "thinning them. Every heading is mandatory; write '- None.' when empty. Target 1200-1800 tokens, start NEXT ACTION "
        "before token 2000, and finish it with a complete sentence. Do not expose chain-of-thought, "
        "call tools, or continue implementation."
    )
    instructions = language_instruction(settings.language)
    if settings.subagents:
        instructions += "\nUse at most one subagent for a bounded independent review when requested or when a second opinion materially helps. Give it success criteria, verify its findings, and close it. Do not have both agents edit the same files."
    if settings.user_input:
        instructions += (
            "\nUse the available native question tool (message_user__request_user_input or request_user_input) "
            "when the user asks to decide first or when a consequential choice depends on their preferences. "
            "Check available evidence first unless asked to clarify before starting. Offer concrete options, "
            "wait for the answer, then resume the task with the original constraints. Ask in chat if the tool "
            "is unavailable. Respect delegated choices and avoid repeating answered questions."
        )
    lines = [
        f"# {MARKER} = {toml_string(VERSION)}",
        f"model = {toml_string(settings.model)}",
        f"model_provider = {toml_string(provider)}",
        f"model_catalog_json = {toml_string(str(catalog_path))}",
        f"model_reasoning_effort = {toml_string(settings.reasoning_effort)}",
        'model_reasoning_summary = "none"',
        "model_supports_reasoning_summaries = false",
        "hide_agent_reasoning = true",
        "show_raw_agent_reasoning = false",
        "suppress_unstable_features_warning = true",
        f"model_context_window = {settings.advertised_context}",
        f"model_auto_compact_token_limit = {settings.auto_compact}",
        'model_auto_compact_token_limit_scope = "total"',
        "tool_output_token_limit = 20000",
        f"developer_instructions = {toml_string(instructions.strip())}",
        f"compact_prompt = {toml_string(compact_prompt)}",
        'web_search = "disabled"',
        "",
        "[features]",
        "apply_patch_streaming_events = true",
        "enable_request_compression = false",
        f"multi_agent = {str(settings.subagents).lower()}",
        "shell_snapshot = false",
        "tool_search = false",
        "tool_search_always_defer_mcp_tools = false",
        "",
        f"[model_providers.{provider}]",
        'name = "Local model via llama.cpp compatibility proxy"',
        f"base_url = {toml_string(f'http://{settings.proxy_host}:{settings.proxy_port}/v1')}",
        'wire_api = "responses"',
        "requires_openai_auth = false",
        "supports_websockets = false",
        "request_max_retries = 2",
        "stream_max_retries = 0",
        "stream_idle_timeout_ms = 900000",
        "",
    ]
    if settings.user_input:
        lines.insert(lines.index("[features]") + 1, "default_mode_request_user_input = true")
    if settings.subagents:
        lines.extend(["[agents]", "max_concurrent_threads_per_session = 1", "max_depth = 1",
                      'default_subagent_reasoning_effort = "low"', ""])
    if settings.windows_mxc:
        lines.insert(1, 'default_permissions = ":workspace"')
        lines.extend(["[windows]", 'sandbox = "mxc"', ""])
    elif os.name == "nt":
        lines.extend(["[windows]", 'sandbox = "elevated"', ""])
    return "\n".join(lines)


def base_instructions(language: str) -> str:
    language_rule = language_instruction(language)
    return (
        "You are an autonomous senior software engineer. Complete the user's task, use tools proactively, preserve "
        "unrelated changes, and verify the exact behavior you change. Use the dedicated apply_patch tool for localized "
        "text and source edits; never invoke apply_patch through a shell tool. Before every commit or push, run the "
        "applicable syntax checks and tests, and never publish code with a known validation failure. During non-trivial "
        "work, treat supplied Codex/MCP definitions as the authoritative tool catalog and use a matching callable MCP "
        "tool before shell substitutes. MCP resource-listing tools enumerate resources, not callable tools; never infer "
        "tool availability from an empty resource list. Use code graph MCP tools first for definitions, callers, "
        "dependencies, and architecture. SOURCE DISCOVERY GATE: when a code graph MCP namespace is attached, the first "
        "discovery call for source-code symbols or structure MUST be a matching graph tool; do not use rg, file readers, "
        "or helper scripts first. Use rg -n and rg --files only for literals, non-code files, or after the graph result "
        "is insufficient, and state the fallback reason briefly. After compaction, use the graph for only the missing "
        "symbol or range; do not reopen whole source files already captured in the checkpoint. Never claim graph MCP is "
        "unavailable without attempting its attached callable tool. Before creating helper scripts or downloading software, "
        "check dedicated tools and installed commands with Get-Command, where.exe, or command -v. "
        "During tool work, send a concise "
        "user-facing progress update before the first tool and at meaningful milestones or about once per minute. State only "
        "actions and results, never private reasoning. Never finish with only a promise or progress sentence when a tool can "
        "advance the task. " + language_rule
    ).strip()


def render_catalog(settings: Settings) -> str:
    levels = [
        {"effort": level, "description": f"{level} reasoning effort"}
        for level in settings.reasoning_levels
    ]
    model = {
        "slug": settings.model,
        "display_name": settings.display_name,
        "name": settings.model,
        "model": settings.model,
        "provider": "llamacpp_proxy",
        "context_window": settings.advertised_context,
        "truncation_policy": {"mode": "tokens", "limit": 20000},
        "shell_type": "shell_command",
        "visibility": "list",
        "supported_in_api": True,
        "priority": 0,
        "base_instructions": base_instructions(settings.language),
        "supports_tools": True,
        "supports_parallel_tool_calls": False,
        "experimental_supported_tools": [],
        "supports_reasoning_summaries": False,
        "support_verbosity": False,
        "default_reasoning_level": settings.reasoning_effort,
        "supported_reasoning_levels": levels,
        "input_modalities": settings.input_modalities,
        "supports_image_detail_original": False,
        "max_context_window": settings.advertised_context,
        "auto_compact_token_limit": settings.auto_compact,
        "effective_context_window_percent": settings.effective_percent,
        "apply_patch_tool_type": "freeform",
        "default_reasoning_summary": "none",
    }
    return json.dumps({"models": [model]}, ensure_ascii=False, indent=2) + "\n"


def proxy_environment(settings: Settings) -> dict[str, str]:
    values = {
        "LLAMA_UPSTREAM": settings.upstream,
        "CODEX_MODEL": settings.model,
        "CODEX_PROXY_HOST": settings.proxy_host,
        "CODEX_PROXY_PORT": str(settings.proxy_port),
        "CODEX_THINKING_MODE": settings.thinking_mode,
        "CODEX_REASONING_LEVELS": ",".join(settings.reasoning_levels),
        "CODEX_DEFAULT_REASONING_EFFORT": settings.reasoning_effort,
        "CODEX_REASONING_HIGH_MAP": "xhigh" if settings.profile == "qwen" else "high",
        "CODEX_REASONING_BUDGET_LOW": str(settings.reasoning_budgets["low"]),
        "CODEX_REASONING_BUDGET_MEDIUM": str(settings.reasoning_budgets["medium"]),
        "CODEX_REASONING_BUDGET_HIGH": str(settings.reasoning_budgets["high"]),
        "CODEX_REASONING_BUDGET_XHIGH": str(settings.reasoning_budgets["xhigh"]),
        "CODEX_COMPACT_MAX_OUTPUT_TOKENS": "4096",
        "CODEX_COMPACT_TASK_ANCHOR_MAX_CHARS": "8000",
        "CODEX_POST_COMPACT_OLD_USER_TOKEN_LIMIT": "0",
        "CODEX_POST_COMPACT_TOOL_OUTPUT_MAX_CHARS": "4000",
        "CODEX_POST_COMPACT_SOURCE_OUTPUT_MAX_CHARS": "12000",
        "CODEX_POST_COMPACT_SOURCE_TOTAL_CHARS": "60000",
        "CODEX_POST_COMPACT_PRUNE_TRIGGER_TOKENS": "116000",
        "CODEX_POST_COMPACT_TOOL_OUTPUT_KEEP_RECENT": "2",
        "CODEX_FORWARD_TOOL_PROGRESS": "1",
        "CODEX_PROGRESS_MAX_CHARS": "1200",
        "CODEX_FORCE_SERIAL_TOOL_CALLS": "1",
        "CODEX_UPSTREAM_RETRY_ATTEMPTS": "30",
        "CODEX_UPSTREAM_RETRY_BASE_MS": "1000",
        "CODEX_UPSTREAM_RETRY_MAX_MS": "10000",
        "CODEX_UPSTREAM_IDLE_TIMEOUT_MS": "300000",
        "CODEX_DOWNSTREAM_HEARTBEAT_MS": "30000",
        "CODEX_REPEAT_GUARD_THRESHOLD": "3",
        "CODEX_CHECKPOINT_DIR": str(settings.codex_home / "checkpoints"),
        "CODEX_MEMORY_ENABLED": "1",
        "CODEX_MEMORY_DIR": str(settings.codex_home / "memory"),
        "CODEX_MEMORY_BACKEND": "json",
        "CODEX_MEMORY_MAX_ITEMS": "3",
        "CODEX_MEMORY_MAX_CHARS": "1200",
        "CODEX_PROXY_DIAG": str(settings.codex_home / "proxy.log"),
    }
    return values


def render_env_cmd(settings: Settings) -> str:
    lines = ["@echo off", f'set "CODEX_HOME={settings.codex_home}"']
    lines.extend(f'set "{key}={value}"' for key, value in proxy_environment(settings).items())
    return "\r\n".join(lines) + "\r\n"


def shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\\''") + "'"


def render_env_sh(settings: Settings) -> str:
    lines = ["#!/usr/bin/env sh", f"export CODEX_HOME={shell_quote(str(settings.codex_home))}"]
    lines.extend(f"export {key}={shell_quote(value)}" for key, value in proxy_environment(settings).items())
    return "\n".join(lines) + "\n"


def render_start_cmd(settings: Settings) -> str:
    return (
        "@echo off\r\n"
        "call \"%~dp0env.cmd\"\r\n"
        "node \"%CODEX_HOME%\\proxy.js\" --selftest || exit /b 1\r\n"
        "powershell.exe -NoProfile -ExecutionPolicy Bypass -File \"%CODEX_HOME%\\proxy_watchdog.ps1\" -SelfTest || exit /b 1\r\n"
        "set \"PROXY_SCRIPT=%CODEX_HOME%\\proxy.js\"\r\n"
        "set \"PROXY_PID_FILE=%CODEX_HOME%\\proxy.pid\"\r\n"
        "set \"PROXY_STDOUT=%CODEX_HOME%\\proxy.log\"\r\n"
        "set \"PROXY_STDERR=%CODEX_HOME%\\proxy.err.log\"\r\n"
        "set \"PROXY_WATCHDOG_LOG=%CODEX_HOME%\\proxy-watchdog.log\"\r\n"
        "set \"CODEX_PROXY_WATCHDOG_FAILURE_THRESHOLD=6\"\r\n"
        "powershell.exe -NoProfile -ExecutionPolicy Bypass -File \"%CODEX_HOME%\\proxy_watchdog.ps1\"\r\n"
        "if errorlevel 20 exit /b 0\r\n"
    )


def render_start_sh(settings: Settings) -> str:
    return (
        "#!/usr/bin/env sh\n"
        ". \"$(dirname \"$0\")/env.sh\"\n"
        "node \"$CODEX_HOME/proxy.js\" --selftest || exit 1\n"
        "exec node \"$CODEX_HOME/proxy.js\"\n"
    )


def backup(path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    destination = path.with_name(f"{path.name}.backup-{stamp}")
    shutil.copy2(path, destination)
    return destination


def write_install(settings: Settings, force: bool, dry_run: bool) -> list[Path]:
    source_proxy = Path(__file__).resolve().with_name("proxy.js")
    proxy_modules = ("local_skill_catalog.js", "project_journal.js", "skill_registry.js")
    source_mcp_supervisor = Path(__file__).resolve().with_name("mcp_supervisor.js")
    source_watchdog = Path(__file__).resolve().with_name("proxy_watchdog.ps1")
    if not source_proxy.exists():
        raise FileNotFoundError(f"proxy.js not found next to installer: {source_proxy}")
    if not source_mcp_supervisor.exists():
        raise FileNotFoundError(f"mcp_supervisor.js not found next to installer: {source_mcp_supervisor}")
    if not source_watchdog.exists():
        raise FileNotFoundError(f"proxy_watchdog.ps1 not found next to installer: {source_watchdog}")
    files: dict[Path, str | bytes] = {
        settings.codex_home / "config.toml": render_config(settings),
        settings.codex_home / "model_catalog.json": render_catalog(settings),
        settings.codex_home / "proxy.js": source_proxy.read_bytes(),
        **{settings.codex_home / name: source_proxy.with_name(name).read_bytes() for name in proxy_modules},
        settings.codex_home / "mcp_supervisor.js": source_mcp_supervisor.read_bytes(),
        settings.codex_home / "proxy_watchdog.ps1": source_watchdog.read_bytes(),
        settings.codex_home / "env.cmd": render_env_cmd(settings),
        settings.codex_home / "env.sh": render_env_sh(settings),
        settings.codex_home / "start-proxy.cmd": render_start_cmd(settings),
        settings.codex_home / "start-proxy.sh": render_start_sh(settings),
        settings.codex_home / "install-state.json": json.dumps({MARKER: VERSION, **asdict(settings)}, default=str, indent=2) + "\n",
    }
    conflicts = [path for path in files if path.exists()]
    if conflicts and not force:
        names = "\n".join(f"  {path}" for path in conflicts)
        raise FileExistsError(f"installation would overwrite existing files; use --force to back them up:\n{names}")
    if dry_run:
        return list(files)
    settings.codex_home.mkdir(parents=True, exist_ok=True)
    (settings.codex_home / "checkpoints").mkdir(exist_ok=True)
    (settings.codex_home / "memory").mkdir(exist_ok=True)
    for path in conflicts:
        backup(path)
    for path, content in files.items():
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8", newline="")
    if os.name != "nt":
        for name in ("env.sh", "start-proxy.sh"):
            (settings.codex_home / name).chmod(0o755)
    return list(files)


def build_settings(args: argparse.Namespace) -> Settings:
    interactive = not args.non_interactive and sys.stdin.isatty()
    upstream = normalize_upstream(args.upstream or (prompt("llama.cpp URL", "http://127.0.0.1:8080") if interactive else "http://127.0.0.1:8080"))
    if args.skip_probe:
        if not args.model or not args.context_window:
            raise ValueError("--skip-probe requires --model and --context-window")
        models = [{"id": args.model, "meta": {"n_ctx": args.context_window}}]
    else:
        models = probe_models(upstream)
    selected = choose_model(models, args.model, interactive)
    model_id = str(selected.get("id") or selected.get("name") or "llm")
    live = args.context_window or model_context(selected)
    if not live:
        if not interactive:
            raise ValueError("context window was not reported; pass --context-window")
        live = int(prompt("llama.cpp context window", "32768"))
    usable_default = max(1024, live - min(64, max(1, live // 1000)))
    usable = args.usable_context or usable_default
    if usable > live:
        raise ValueError(f"usable context {usable} exceeds llama.cpp n_ctx {live}")
    percent = args.effective_percent
    advertised = advertised_for_exact_effective(usable, percent)
    profile = detect_profile(model_id, args.profile)
    if interactive and args.profile == "auto":
        profile = prompt("Model profile (qwen/generic)", profile).lower()
        if profile not in {"qwen", "generic"}:
            raise ValueError("profile must be qwen or generic")
    levels, effort, thinking_mode, budgets = profile_defaults(profile)
    response_reserve = min(max(2048, usable // 8), max(8192, budgets.get(effort, 0) + 1024))
    auto_compact = args.auto_compact or max(1024, usable - response_reserve)
    if auto_compact >= usable:
        raise ValueError("auto-compaction threshold must be lower than usable context")
    port = args.proxy_port if args.proxy_port else available_port(args.proxy_host, 8181)
    codex_home = Path(args.codex_home).expanduser().resolve()
    display_name = args.display_name or f"{model_id} via llama.cpp"
    language = args.language.strip()
    capabilities = {str(value).lower() for value in selected.get("capabilities", [])}
    modalities = ["text", "image"] if args.vision or "multimodal" in capabilities or "vision" in capabilities else ["text"]
    return Settings(upstream, model_id, display_name, codex_home, args.proxy_host, port, live, usable,
                    advertised, percent, auto_compact, profile, language, effort, levels, thinking_mode, budgets, modalities,
                    subagents=args.subagents, user_input=args.user_input, windows_mxc=args.windows_mxc)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Install the Codex compatibility proxy for a llama.cpp server")
    result.add_argument("--upstream", help="llama.cpp origin, for example http://127.0.0.1:8080")
    result.add_argument("--model", help="model id returned by /v1/models")
    result.add_argument("--display-name")
    result.add_argument("--codex-home", default=str(Path.home() / ".codex-llama"))
    result.add_argument("--proxy-host", default="127.0.0.1")
    result.add_argument("--proxy-port", type=int)
    result.add_argument("--context-window", type=int)
    result.add_argument("--usable-context", type=int)
    result.add_argument("--effective-percent", type=int, default=95, choices=range(50, 101), metavar="50..100")
    result.add_argument("--auto-compact", type=int)
    result.add_argument("--profile", choices=["auto", "qwen", "generic"], default="auto")
    result.add_argument("--language", default="")
    result.add_argument("--vision", action="store_true", help="declare image input support in the Codex model catalog")
    result.add_argument("--subagents", action="store_true", help="enable one native Codex subagent at a time")
    result.add_argument("--user-input", action="store_true", help="enable native clarification cards in Default mode")
    result.add_argument("--windows-mxc", action="store_true", help="configure MXC with Workspace permissions on compatible Windows Codex")
    result.add_argument("--non-interactive", action="store_true")
    result.add_argument("--skip-probe", action="store_true", help="configure an offline server; requires --model and --context-window")
    result.add_argument("--force", action="store_true", help="back up and replace existing generated files")
    result.add_argument("--dry-run", action="store_true")
    return result


def main() -> int:
    args = parser().parse_args()
    if not shutil.which("node"):
        print("error: Node.js 18+ is required", file=sys.stderr)
        return 2
    try:
        settings = build_settings(args)
        files = write_install(settings, args.force, args.dry_run)
    except (OSError, ValueError, RuntimeError, urllib.error.URLError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    action = "Would write" if args.dry_run else "Installed"
    print(f"{action} {len(files)} files in {settings.codex_home}")
    print(f"Model: {settings.model} ({settings.profile}), llama.cpp n_ctx={settings.live_context}")
    print(f"Codex effective context: {settings.usable_context}; auto-compaction: {settings.auto_compact}")
    print(f"Proxy: http://{settings.proxy_host}:{settings.proxy_port} -> {settings.upstream}")
    if not args.dry_run:
        command = "start-proxy.cmd" if os.name == "nt" else "./start-proxy.sh"
        print(f"Start the proxy with: {settings.codex_home / command}")
        print(f"Set CODEX_HOME={settings.codex_home} before starting Codex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
