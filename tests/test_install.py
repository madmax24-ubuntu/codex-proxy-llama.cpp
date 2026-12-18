import json
import subprocess
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import install


class InstallerTests(unittest.TestCase):
    def settings(self, root: Path, profile: str = "qwen") -> install.Settings:
        levels, effort, thinking, budgets = install.profile_defaults(profile)
        usable = 120000
        return install.Settings(
            "http://127.0.0.1:8080", "qwen-test", "Qwen Test", root, "127.0.0.1", 8181,
            120064, usable, install.advertised_for_exact_effective(usable, 95), 95, 113000,
            profile, "Russian", effort, levels, thinking, budgets, ["text"],
        )

    def test_release_versions_match(self):
        root = Path(install.__file__).parent
        version = json.loads((root / "package.json").read_text(encoding="utf-8"))["version"]
        self.assertEqual(install.VERSION, version)
        self.assertIn(f'const VERSION = "{version}";', (root / "proxy.js").read_text(encoding="utf-8"))

    def test_exact_effective_context(self):
        advertised = install.advertised_for_exact_effective(120000, 95)
        self.assertEqual(advertised, 126316)
        self.assertEqual(advertised * 95 // 100, 120000)

    def test_upstream_normalization(self):
        self.assertEqual(install.normalize_upstream("http://localhost:8080/v1/"), "http://localhost:8080")
        with self.assertRaises(ValueError):
            install.normalize_upstream("http://localhost:8080/custom/path")

    def test_catalog_has_native_apply_patch(self):
        with tempfile.TemporaryDirectory() as temp:
            catalog = json.loads(install.render_catalog(self.settings(Path(temp))))
        model = catalog["models"][0]
        self.assertEqual(model["apply_patch_tool_type"], "freeform")
        self.assertNotIn("tool_mode", model)
        self.assertEqual(model["effective_context_window_percent"], 95)
        self.assertEqual(model["supported_reasoning_levels"][-1]["effort"], "xhigh")
        self.assertIn("Before every commit or push", model["base_instructions"])
        self.assertIn("dedicated apply_patch tool", model["base_instructions"])

    def test_proxy_environment_has_stall_recovery(self):
        with tempfile.TemporaryDirectory() as temp:
            environment = install.proxy_environment(self.settings(Path(temp)))
        self.assertEqual(environment["CODEX_UPSTREAM_IDLE_TIMEOUT_MS"], "300000")
        self.assertEqual(environment["CODEX_DOWNSTREAM_HEARTBEAT_MS"], "30000")

    def test_install_and_backup(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "codex-home"
            settings = self.settings(root)
            files = install.write_install(settings, False, False)
            self.assertEqual(len(files), 16)
            self.assertTrue((root / "proxy.js").exists())
            for name in ("local_skill_catalog.js", "project_journal.js", "technical_lessons.js", "task_ledger.js", "skill_registry.js"):
                self.assertTrue((root / name).is_file())
            completed = subprocess.run(
                ["node", str(root / "proxy.js"), "--selftest"],
                cwd=root, capture_output=True, timeout=30, check=True,
            )
            self.assertIn(b"SELFTEST PASS", completed.stdout)
            self.assertTrue((root / "mcp_supervisor.js").exists())
            self.assertTrue((root / "proxy_watchdog.ps1").exists())
            start_cmd = (root / "start-proxy.cmd").read_text(encoding="utf-8")
            self.assertIn("CODEX_PROXY_WATCHDOG_FAILURE_THRESHOLD=6", start_cmd)
            config = (root / "config.toml").read_text(encoding="utf-8")
            self.assertIn("model_provider", config)
            self.assertIn("Interrupted. You are creating a CONTEXT CHECKPOINT SUMMARY", config)
            self.assertIn("## NEXT ACTION", config)
            self.assertIn("tool_search_always_defer_mcp_tools = false", config)
            install.write_install(settings, True, False)
            self.assertTrue(list(root.glob("config.toml.backup-*")))

    def test_compaction_threshold(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = install.parser().parse_args([
                "--skip-probe", "--non-interactive", "--codex-home", temp, "--model", "offline-model",
                "--context-window", "262144", "--usable-context", "262000", "--proxy-port", "18181",
            ])
            settings = install.build_settings(args)
            self.assertEqual(settings.auto_compact, 254140)
            install.write_install(settings, False, False)
            for size in (262000, 32768, 120064, 262144):
                if size != 262000:
                    subprocess.run(["node", str(root / "set_context_size.js"), str(size)], check=True, capture_output=True)
                model = json.loads((root / "model_catalog.json").read_text("utf8"))["models"][0]
                window = model["context_window"]
                limit = size * 97 // 100
                self.assertEqual(window * model["effective_context_window_percent"] // 100, size)
                self.assertEqual(model["auto_compact_token_limit"], limit)
                self.assertLessEqual(limit, window * 90 // 100)
                config = (root / "config.toml").read_text("utf8")
                self.assertIn(f"model_context_window = {window}", config)
                self.assertIn(f"model_auto_compact_token_limit = {limit}", config)

    def test_offline_settings(self):
        with tempfile.TemporaryDirectory() as temp:
            args = Namespace(
                upstream="http://127.0.0.1:8080", model="offline-model", display_name=None,
                codex_home=temp, proxy_host="127.0.0.1", proxy_port=18181, context_window=32768,
                usable_context=32000, effective_percent=95, auto_compact=24000, profile="generic",
                language="", non_interactive=True, skip_probe=True, force=False, dry_run=True,
                vision=False, subagents=True, user_input=True, windows_mxc=True,
            )
            settings = install.build_settings(args)
        self.assertEqual(settings.model, "offline-model")
        self.assertEqual(settings.usable_context, 32000)
        self.assertEqual(settings.input_modalities, ["text"])
        config = install.render_config(settings)
        self.assertIn("multi_agent = true", config)
        self.assertIn("max_concurrent_threads_per_session = 1", config)
        self.assertIn("max_depth = 1", config)
        self.assertIn('default_subagent_reasoning_effort = "low"', config)
        self.assertIn("default_mode_request_user_input = true", config)
        self.assertIn("message_user__request_user_input", config)
        self.assertIn("wait for the answer", config)
        self.assertIn('default_permissions = ":workspace"', config)
        self.assertIn('sandbox = "mxc"', config)


if __name__ == "__main__":
    unittest.main()
