# Codex Local Agent

[![CI](https://github.com/madmax24-ubuntu/codex-local-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/madmax24-ubuntu/codex-local-agent/actions/workflows/ci.yml)

**Use your local model in Codex CLI or the Codex IDE extension, from the first bug report to a reviewed patch.** Codex Local Agent connects Codex to [llama.cpp](https://github.com/ggml-org/llama.cpp) and helps the model plan work, use tools, check results, and resume after interruptions.

[Quick start](#quick-start) · [Tested models](#tested-models-and-codex-versions) · [Русская документация](docs/README.ru.md)

## What the agent brings to a coding session

Suppose you ask the agent to fix a freeze, then add “keep the current UI and don't publish anything.” The harness helps it retain both instructions, compare the same workload before and after the change, and carry the last verified step through context compaction. You can inspect the diff in Codex and request an independent review.

| Capability | How it helps |
| --- | --- |
| **Task guidance** | Recognizes common English and Russian requests, follow-ups, and some typos. It preserves your text and adds short hints locally, with no extra model call. |
| **Planning and verification** | Tracks brief requirements (`R1..Rn`), domain quality evidence (visual, audio, motion, performance), required MCP tools, and test/build/commit proofs. Prevents premature completion when implementations or checks are missing. |
| **Technical lesson learning** | Classifies tool, patch, schema, build, and test failures (`technical_lessons.js`), injects pre-retry diagnostics (`[CHECK DIAGNOSTIC]`), and records verified fixes and relapses in `technical-lessons.json` with 90-day retention and 30-day decay. |
| **Feedback-driven adaptation** | Learns from user rejection and confirmation signals per workspace (`memory/feedback/`), demoting rejected solutions from memory/lessons and requiring extra before/after comparison on disputed areas. |
| **Clarifying questions** | Prioritizes a native question card when you ask to decide first or a consequential choice remains open. After your answer, execution can resume with the original constraints. |
| **Native edits** | Translates `apply_patch` into a structured function and restores the native Codex call, keeping edits visible in the IDE diff view. |
| **MCP tools** | Exposes namespaced tools as plain functions for llama.cpp and maps calls back to the right server. The optional supervisor restarts failed MCP processes and restores the tool catalog. |
| **Skills and utilities** | Helps the model locate installed skills and command-line tools. Remote skill discovery is opt-in. |
| **Independent review** | A Codex subagent can check a change against your requirements while the main agent retains responsibility for the result. Guides `wait_agent`/`close_agent` parameter usage and preserves reviewer audit notes across compaction. |
| **Long tasks** | Checkpoints preserve the goal, plan, constraints, recent evidence, and next step. `--checkpoint-search` traverses parent-linked checkpoints up to 32 hops with thread/task/workspace isolation, and fast hybrid/instant compaction avoids full KV-cache re-eval. |
| **Project memory** | Reuses relevant, verified work across sessions in the same workspace with 180-day TTL and 60-day half-life decay. Bounded retrieval, deduplication, rejection filtering, and redaction limit what goes into the next prompt. |
| **Recovery** | Detects repeated failing calls, suggests a different approach, and retries eligible connection failures. Malformed tool calls can be retried through the structured interface. |
| **Vision and prompt reuse** | Passes images to compatible models, folds large inline payloads, and keeps tool schemas stable to improve prompt cache reuse. |
| **Model controls** | Calculates usable context from the server limit, reserves response space, and adapts reasoning levels to advertised capabilities. Qwen and generic profiles are available. |

## How it works

The Node.js proxy runs between Codex and a local or remote llama.cpp server. It translates Responses API events, replays tool history, preserves `AGENTS.md` guidance, and handles streaming, cancellation, and usage reporting. Codex handles tool execution, approvals, and the interface. The model still decides how to solve the task.

- Install interactively or automate setup with Python. The core proxy and installer require no npm or pip packages.
- Use `--user-input` for questions in Default mode, or set `default_mode_request_user_input = true` under `[features]`. Use `--subagents` for one reviewer at a time with low reasoning effort and no nested delegation. Both agents share generation capacity on a single-slot server.
- Use `--windows-mxc` for Workspace permissions with MXC on compatible Windows builds. Codex manages the sandbox.
- Set `CODEX_REMOTE_SKILL_LOOKUP=1` to enable remote lookup or `CODEX_PROMPT_HINTS=0` to disable task hints. Hint selection is heuristic. Cache reuse depends on the shared prompt prefix and server resources.

## Requirement tracking

For multi-part implementation tasks in a tool-enabled Codex thread, the proxy keeps the original brief, follow-ups and evidence in `checkpoints/requirements/`. These local files can contain private text even when episodic memory is off. Keep them out of source control. The proxy reads pasted UTF-8 text files under `CODEX_HOME/attachments/<id>/` up to 1 MiB each (TXT, Markdown, JSON, CSV, RST and LOG). It does not interpret images or PDFs as text.

The plan can change order without deleting requirements. Use `Cancel R3` to remove that item explicitly. With `--subagents` and delegation allowed, the proxy requests a read-only check by ID before accepting completion. A failed or missing check keeps the item open. The proxy limits retries and reports unresolved items. Without a reviewer it requests local evidence instead. Grouping and review can miss details, so inspect the result for important tasks.

The reviewer receives a short chronological record of successful edits and selected checks. The proxy waits for its assigned reviewer, validates requirement IDs and limits repeated reviews of the same revision. If the assigned reviewer closes without a verdict, the proxy reports the missing review.

To return after a side task, send `Resume the main task`. The proxy looks for unfinished tracked work in the same thread and working directory. If several tasks match, send the listed command, such as `Resume task #abcd1234`. Missing or ambiguous records trigger a question before any tools run. A short addition can follow the command, for example `Resume the main task, also check CSV export`. Plain `Continue` stays with the current conversation. Set `CODEX_MAIN_TASK_RESTORE=0` before launch to disable explicit recovery.

For multi-part briefs the agent separates common Russian and English requests into numbered outcomes and keeps those IDs during compaction. Each outcome needs its own evidence. Broad replacements call for a before-and-after comparison and a functional check. The agent keeps numbered sections with their subitems. When a resource or provider changes, the reviewer can check what the application loads using tests, logs or direct observations. No specific JSON format is required. A failed runtime check keeps the item open until corrected. Verified progress renews the retry budget. Repeated patches alone do not. An intentional fallback for missing input is a separate case. The checks rely on the model’s tests and review. They can miss requirements or reject valid evidence, especially with ambiguous wording or custom runners.

## Tested models and Codex versions

| Tested configuration | Context window |
| --- | ---: |
| **Qwen4-35B-Swift-GSQ** on Strata | **262K** (262,144 tokens) |
| **Inkling-2 Mini Swift GSQ** | **120K** |
| **Qwen 3.8-27B** · `Q3_K - Large` on llama.cpp | 120,064 tokens |

These are context windows used in testing. They do not establish maximum model capacity, speed, or equal tool reliability across models.

**Tested on Windows** with Codex core `0.177.1` and portable IDE extension `openai.chatgpt-26.825.51511`. Compatibility with other Codex versions is not guaranteed.

## Requirements

- Node.js 18+ and Python 3.10+ for setup and diagnostics.
- Codex CLI or the Codex IDE extension with custom provider support.
- A recent llama.cpp server exposing `/v1/models` and `/v1/responses`.
- A model and chat template that support tool calling. Image input requires a vision-capable setup.


## Quick start

Start llama.cpp first. A typical command is:

```bash
llama-server -m /path/to/model.gguf --host 127.0.0.1 --port 8080 --ctx-size 32768
```

Clone and run the installer:

```bash
git clone https://github.com/madmax24-ubuntu/codex-local-agent.git
cd codex-local-agent
python install.py
```

The installer probes `/v1/models`, lets you select a model, reads `n_ctx`, finds a free local proxy port, and writes an isolated configuration to `~/.codex-llama` by default.

Start the proxy on Windows:

```powershell
& "$HOME\.codex-llama\start-proxy.cmd"
```

The Windows launcher supervises the proxy process. A single delayed health check does not restart it: recovery requires six consecutive failures plus a final ten-second probe. Actual process exits are restarted immediately.

Compaction deterministically separates the newest user intent from system, developer, `AGENTS.md`, environment, and interruption envelopes. Short confirmations remain attached to the preceding actionable request. Recent source and graph outputs are retained newest-first in a budget separate from ordinary tool output, while oversized individual results are shortened with an explicit no-reread marker. The proxy also reports a compact PATH capability baseline to the model and directs it to discover installed tools before creating replacement scripts or downloading software.

After compaction, newer user messages override the checkpoint baseline. A confirmation such as “continue” inherits the actionable task recorded in the checkpoint instead of replacing it.

In another PowerShell window, start Codex with the generated home:

```powershell
$env:CODEX_HOME = "$HOME\.codex-llama"
codex
```

On Linux or macOS:

```bash
~/.codex-llama/start-proxy.sh
```

Then in another shell:

```bash
export CODEX_HOME="$HOME/.codex-llama"
codex
```

For the IDE extension, set `CODEX_HOME` before launching the IDE from that terminal.

## Non-interactive installation

```bash
python install.py \
  --upstream http://127.0.0.1:8080 \
  --model qwen-model-id \
  --profile qwen \
  --language Russian \
  --codex-home ~/.codex-llama \
  --non-interactive
```

Configure a server that is currently offline:

```bash
python install.py \
  --upstream http://127.0.0.1:8080 \
  --model local-model \
  --context-window 32768 \
  --profile generic \
  --skip-probe \
  --non-interactive
```

Use `--dry-run` to inspect the calculated settings without writing files. Use `--force` to back up existing generated files before replacement.

## Context calculation

Codex applies `effective_context_window_percent` to the catalog context size. The installer reverse-calculates the advertised value so the effective value is an exact safe target at or below llama.cpp's live `n_ctx`.

For the 262K Strata setup, use `--usable-context 262144` with a server reporting at least 262,144 tokens per slot. The installer leaves a small margin by default if you omit this option.

```text
llama.cpp n_ctx:      262144
advertised to Codex:  284940
effective percent:        92
Codex effective:      262144
```

Auto-compaction defaults to 97% of usable context (254,279 tokens here). Codex 0.177.1 caps the threshold at 90% of the advertised window, so the installer uses 92% for the effective window. Use `--auto-compact` for a lower threshold if large tool results regularly exceed the remaining 3%. Overflow recovery may shorten tool output. A single oversized user request can still fail.

## Qwen profile

The Qwen profile uses per-response reasoning budgets of 1,024 tokens for Low, 2,048 for Medium, and 4,096 for Extra High. It sends `high` for Medium when llama.cpp advertises `high` but lacks `medium`, maps legacy Codex `high` to `xhigh`, disables thinking during compaction, and serializes tool calls for parser reliability. Existing launchers with explicit budget overrides retain those values.

The generic profile does not inject model-specific chat-template arguments or reasoning budgets.

## Authentication

For an authenticated llama.cpp endpoint, set the key only in the environment before starting the proxy:

```bash
export LLAMA_API_KEY="your-secret"
```

On PowerShell:

```powershell
$env:LLAMA_API_KEY = "your-secret"
```

The installer never writes the key to disk. The proxy forwards it as a Bearer token.
The installer and doctor also use `LLAMA_API_KEY` when probing the upstream.

Text input is declared by default. Pass `--vision` when the selected model and llama.cpp multimodal projector support image input; live probing also recognizes `multimodal` or `vision` capabilities reported by the server.

## Diagnostics

```bash
python doctor.py --codex-home ~/.codex-llama
```

Require the proxy itself to be running:

```bash
python doctor.py --codex-home ~/.codex-llama --require-proxy
```

Run repository tests:

```bash
node proxy.js --selftest
python -m unittest discover -s tests -v
```

## Generated files

The installer creates:

- `config.toml`
- `model_catalog.json`
- `mcp_supervisor.js`
- `proxy.js`
- `proxy_watchdog.ps1`
- `env.cmd` and `env.sh`
- `start-proxy.cmd` and `start-proxy.sh`
- `install-state.json`
- `checkpoints/`
- `memory/`

## Episodic memory

Automatic memory writes require evidence of a test and either an applied patch or a commit. Memories are isolated by workspace, deduplicated, and redacted before writing. The installer limits retrieval to three relevant entries and 1,200 characters by default. When you report that a previous solution failed, the proxy suppresses memory injection for that request.

By default data is stored atomically in readable `memory/memory.json`, with a second `memory-backup.json` export. Set `CODEX_MEMORY_BACKEND=sqlite` to use the built-in `node:sqlite` backend on a Node.js version that provides it.

Inspect saved entries or remove one by ID.

```bash
node proxy.js --memory-list
node proxy.js --memory-list /path/to/project
node proxy.js --memory-forget MEMORY_ID
```

## Resilient MCP servers

`mcp_supervisor.js` keeps the Codex stdio transport alive when an MCP child process exits, restarts the child with bounded exponential backoff, performs a fresh MCP handshake, and preserves future tool calls. Interrupted read-only calls are retried once when the server advertises `readOnlyHint`; pass `--retry-inflight` only for servers whose calls are safe to repeat.

```toml
[mcp_servers.example]
command = "node"
args = ["/path/to/mcp_supervisor.js", "--", "node", "/path/to/server.js"]

[mcp_servers.example.env]
MCP_SUPERVISOR_NAME = "example"
MCP_SUPERVISOR_LOG = "/path/to/mcp-example.log"
MCP_SUPERVISOR_REQUEST_TIMEOUT_MS = "300000"
```

For a read-only server, add `"--retry-inflight"` before `"--"`. Prefer launching the installed server entry point directly instead of keeping `npx` in the long-running process chain.

The supervisor aggregates paginated `tools/list` responses before returning the catalog to Codex and infers `readOnlyHint: true` for safe read-only tools when the upstream server omits annotations. This prevents non-interactive environments (`approval = "never"`) from silently hiding or blocking MCP tools. MCP resource listing is separate from callable tool discovery, so an empty resource list does not mean the server has no tools.

The generated Codex configuration disables deferred MCP discovery for local models and leaves `tool_mode` unset. This keeps callable MCP namespaces visible to non-OpenAI models on current Codex builds. Restart Codex after changing these settings; an already-running or resumed legacy thread can retain its old tool catalog.

## Automated Context & Vision Configuration

Use `set_context_size.js` to automatically calculate and synchronize all thresholds across `config.toml`, `model_catalog.json`, `prepare_config.js`, and `.bat`:

```bash
# Set context size to 120,064 tokens (auto-calculates compact & prune limits)
node set_context_size.js 120064

# Set context with shorthand notation
node set_context_size.js 128k
node set_context_size.js 64k

# Disable vision for non-multimodal text models (prevents 400 Bad Request on screenshots)
node set_context_size.js 64k --vision=off

# View current configuration and calculated thresholds
node set_context_size.js --status
```

## Environment variables

| Variable | Purpose | Default |
|---|---|---|
| `LLAMA_UPSTREAM` | llama.cpp origin | `http://127.0.0.1:8080` |
| `LLAMA_API_KEY` | Optional upstream Bearer token | empty |
| `CODEX_MODEL` | Upstream model id | `llm` |
| `CODEX_PROXY_HOST` | Proxy listen address | `127.0.0.1` |
| `CODEX_PROXY_PORT` | Proxy listen port | `8181` |
| `CODEX_THINKING_MODE` | `auto`, `qwen`, `generic`, `on`, or `off` | `auto` |
| `CODEX_VISION_ENABLED` | Enable multimodal vision bridge (`0` gracefully replaces images with text for text-only models) | `1` |
| `CODEX_REASONING_LEVELS` | Comma-separated supported levels | `low,medium,high` |
| `CODEX_FORCE_SERIAL_TOOL_CALLS` | Force serial tool calls | `1` |
| `CODEX_UPSTREAM_RETRY_ATTEMPTS` | Reconnect attempts before an uncommitted response fails | `30` |
| `CODEX_UPSTREAM_RETRY_BASE_MS` | Initial reconnect delay | `1000` |
| `CODEX_UPSTREAM_RETRY_MAX_MS` | Maximum reconnect delay | `10000` |
| `CODEX_UPSTREAM_IDLE_TIMEOUT_MS` | Reconnect when upstream sends no data for this interval | `300000` |
| `CODEX_DOWNSTREAM_HEARTBEAT_MS` | Emit Responses events while llama.cpp is still processing | `30000` |
| `CODEX_REPEAT_GUARD_THRESHOLD` | Force a new strategy after the same call returns the same result repeatedly within the active task | `3` |
| `CODEX_COMPACT_MAX_OUTPUT_TOKENS` | Compaction output cap | `4096` |
| `CODEX_COMPACT_TASK_ANCHOR_MAX_CHARS` | Maximum authoritative active-task text preserved in every checkpoint | `8000` |
| `CODEX_POST_COMPACT_OLD_USER_TOKEN_LIMIT` | Token budget for superseded user requests kept after compaction | `0` |
| `CODEX_POST_COMPACT_TOOL_OUTPUT_MAX_CHARS` | Maximum retained characters in each older tool output after compaction | `4000` |
| `CODEX_POST_COMPACT_SOURCE_OUTPUT_MAX_CHARS` | Maximum retained characters for source-code and graph outputs after compaction | `12000` |
| `CODEX_POST_COMPACT_SOURCE_TOTAL_CHARS` | Newest-first budget reserved separately for source-code and graph outputs after compaction | `60000` |
| `CODEX_POST_COMPACT_PRUNE_TRIGGER_TOKENS` | Estimated token threshold before emergency post-compaction history pruning activates (protects KV-cache) | `112000` |
| `CODEX_POST_COMPACT_TOOL_OUTPUT_KEEP_RECENT` | Recent tool outputs kept in full after compaction | `2` |
| `CODEX_FORWARD_TOOL_PROGRESS` | Forward concise assistant updates before tool calls | `1` |
| `CODEX_PROGRESS_MAX_CHARS` | Maximum length of a forwarded tool-progress update | `1200` |
| `CODEX_CHECKPOINT_DIR` | Cold-checkpoint directory | `./checkpoints` |
| `CODEX_MEMORY_ENABLED` | Enable persistent episodic memory | `1` |
| `CODEX_MEMORY_DIR` | Episodic-memory directory | `./memory` |
| `CODEX_MEMORY_BACKEND` | `json` or optional built-in `sqlite` storage | `json` |
| `CODEX_MEMORY_MAX_ITEMS` | Maximum retrieved entries per request | `3` |
| `CODEX_MEMORY_MAX_CHARS` | Maximum injected memory characters | `1200` |
| `CODEX_TECHNICAL_LEARNING` | Enable technical failure/fix lesson learning (`technical_lessons.js`) | `1` |
| `CODEX_FEEDBACK_LEARNING` | Enable workspace user feedback learning (`memory/feedback/`) | `1` |
| `CODEX_COMPACT_MODE` | Compaction mode: `hybrid` (compact extract), `instant` (0ms), or `full` | `hybrid` |
| `CODEX_COMPACT_KV_CACHE_PRESERVE` | Preserve prompt prefix and template kwargs during compaction | `1` |
| `CODEX_PROXY_DIAG` | Diagnostic log path | `./proxy.log` |

See the generated `env.cmd` or `env.sh` for the complete selected profile.

## What's new in v2.2.1

- The agent keeps subitems with their numbered sections. A short `Continue` recovers the active checklist even when the follow-up alone would not start one.
- When a reviewer finishes, the proxy uses the native `close_agent` tool to release it. It then directs the model to address unresolved findings. Follow-up review covers open items and checks affected by changes.
- Verified progress renews the retry budget. Repeated edits alone do not. A fresh check after a fix can unlock another review.
- Reviewers can use tests, logs or direct observations to verify a resource switch. An explicit runtime failure keeps the requirement open.

Tested on Windows with Codex core `0.177.1` and portable extension `openai.chatgpt-26.825.51511`. Compatibility with other versions is not guaranteed.

## What's new in v2.2.0

- Multi-part Russian and English briefs get a numbered checklist. The agent tracks pasted text attachments, amendments, cancellations and pending checks across compactions and restarts.
- Send `Resume the main task` after a side request. Recovery is scoped to the current thread and working directory. When multiple tasks match, the agent asks you to choose before running tools.
- With `--subagents` and delegation allowed, a read-only reviewer checks the original brief against the changes and test results. Missing, repeated or conflicting evidence can reopen a requirement.
- Broad replacements require a comparison and a functional check. For resource or provider switches, the agent asks for runtime evidence that the application actually used the intended source. A passing build alone cannot establish that.
- The proxy checks individual PowerShell test exit markers and can request a recheck after corrections. Review quality still depends on the tests and the model.

Tested on Windows with Codex core `0.177.1` and portable extension `openai.chatgpt-26.825.51511`. Compatibility with other versions is not guaranteed.

## What's new in v2.1.0

- If the model prints a tool call as text, the proxy discards it and requests a native call. A final streaming retry includes the next open plan step and missing checks.
- Recovery can wait for an existing reviewer or poll a single running test or build with empty input. If available, `get_goal` can refresh the current task once. Retries are bounded and the proxy never executes commands copied from malformed text.
- Streaming retries preserve the final event even without a trailing newline. Recovery markers survive compaction to avoid repeating the same lookup.
- `npm test` runs offline regression tests. Set `CODEX_TEST_CLI` to a Codex executable to include native CLI scenarios with a simulated model.

## What's new in v2.0.0

- **Technical Lesson Book (`technical_lessons.js`):** Automatically classifies failures across `apply_patch`, MCP schemas, dependencies, syntax, types, assertions, and builds (`python`, `node`, `cargo`, `dotnet`, `go`), injects `[CHECK DIAGNOSTIC]` hints before retries, and stores verified fixes and relapses in `technical-lessons.json` (90-day retention, 30-day half-life decay).
- **Outcome & Acceptance Audit (`DELIVERY AUDIT`):** Tracks multi-part brief requirements (`R1..Rn`), domain quality evidence (visual, sound, motion, performance), and required MCP tools across turns and compactions (`OUTCOME CHECKS`), blocking inspection-only or unverified completion claims.
- **User Feedback Learning (`projectFeedback`):** Persists workspace rejection/confirmation signals in `memory/feedback/<key>.json`, demoting rejected entries in `MemoryStore`, `ProjectJournal`, and `LessonBook` while enforcing extra comparison on disputed areas.
- **Time-Decayed Memory & Journal:** Adds 180-day TTL and 60-day half-life decay to `MemoryStore` and `ProjectJournal` (`verifiedAt`), with rejection filtering.
- **Parent-Linked Checkpoint Search & Strict Proof Tracking:** `--checkpoint-search` now traverses up to 32 parent checkpoints with thread/task/workspace isolation; `completionProof` tracks `check-id`, `unresolved-tests`/`unresolved-build`, `probeOnly` commands, and structured `toolStatus` JSON outputs, while preserving `REVIEW NOTE` across compaction.
- **Subagent Lifecycle & Installer:** Adds `agent_id` parameter guidance for `wait_agent`/`wait`/`close_agent`, milestone review triggers, and installs `technical_lessons.js` automatically via `install.py`.

## Security

The proxy binds to loopback by default. Do not expose it to an untrusted network without authentication and a TLS reverse proxy. Tool calls are executed by Codex under its configured sandbox and approval policy, not by this proxy.

## Compatibility

The project tracks current Codex Responses behavior and recent llama.cpp server builds. Both projects evolve quickly, so include the Codex version, llama.cpp build, model id, and `proxy.log` excerpts in bug reports.

## License

MIT
