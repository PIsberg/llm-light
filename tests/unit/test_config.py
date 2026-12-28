"""
Tests for llm_light.config — _resolve_api_key, _load_languages, and constants.
"""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

# Ensure project root is importable
os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-dummy-test-key")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from llm_light.config import _resolve_api_key, _WANTED_LANGS


class TestResolveApiKey(unittest.TestCase):
    """Tests for _resolve_api_key — env var and dotfile paths."""

    def test_returns_env_key(self):
        print("\n  ▶ TestResolveApiKey.test_returns_env_key")
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-from-env"}):
            api_key, auth_mode, source, auth_token = _resolve_api_key()
        self.assertEqual(api_key, "sk-ant-from-env")
        self.assertEqual(auth_mode, "API_KEY")
        self.assertEqual(source, "Environment")

    def test_returns_empty_string_when_no_key(self):
        print("\n  ▶ TestResolveApiKey.test_returns_empty_string_when_no_key")
        orig = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            import llm_light as cl
            with patch.object(cl, "is_test_mode", False):
                with patch("builtins.open", side_effect=OSError):
                    api_key, auth_mode, source, auth_token = _resolve_api_key()
            self.assertIsInstance(api_key, str)
        finally:
            if orig is not None:
                os.environ["ANTHROPIC_API_KEY"] = orig



class TestProjectEnvKeyAndLogin(unittest.TestCase):
    """A project's ./.env key does not override the subscription login (#277).

    Apps built on the API keep ANTHROPIC_API_KEY in .env; llm_light read it
    before the login and billed it per token in that one project."""

    def setUp(self):
        import tempfile
        self.tmpdir = tempfile.mkdtemp()
        self.home = tempfile.mkdtemp()
        self.orig = os.getcwd()
        os.chdir(self.tmpdir)
        Path(".env").write_text("ANTHROPIC_API_KEY=sk-ant-project-app\n", encoding="utf-8")
        import llm_light.config as config
        self.patches = [
            patch.dict(os.environ, {}, clear=False),
            patch.object(config, "is_test_mode", False),
            patch.object(config.Path, "home", return_value=Path(self.home)),
        ]
        for p in self.patches:
            p.start()
        os.environ.pop("ANTHROPIC_API_KEY", None)

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        os.chdir(self.orig)
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)
        shutil.rmtree(self.home, ignore_errors=True)

    def test_login_wins_over_project_env_key(self):
        print("\n  ▶ TestProjectEnvKeyAndLogin.test_login_wins_over_project_env_key")
        import llm_light.config as config
        with patch.object(config, "_get_pro_token", return_value="oauth-token"):
            api_key, mode, source, token = config._resolve_api_key()
        self.assertEqual((api_key, mode), ("", "OAUTH"))
        from llm_light.ui import access_label
        self.assertIn(".env is not used", access_label(source))  # the header says so

    def test_project_env_key_used_without_a_login(self):
        print("\n  ▶ TestProjectEnvKeyAndLogin.test_project_env_key_used_without_a_login")
        import llm_light.config as config
        with patch.object(config, "_get_pro_token", return_value=""):
            api_key, mode, source, _ = config._resolve_api_key()
        self.assertEqual((api_key, mode, source), ("sk-ant-project-app", "API_KEY", "Dotfile (.env)"))

    def test_home_dotfile_still_wins_over_login(self):
        print("\n  ▶ TestProjectEnvKeyAndLogin.test_home_dotfile_still_wins_over_login")
        import llm_light.config as config
        Path(self.home, ".anthropic").write_text("ANTHROPIC_API_KEY=sk-ant-mine\n", encoding="utf-8")
        with patch.object(config, "_get_pro_token", return_value="oauth-token"):
            api_key, mode, source, _ = config._resolve_api_key()
        self.assertEqual((api_key, mode, source), ("sk-ant-mine", "API_KEY", "Dotfile (.anthropic)"))


class TestLoadLanguages(unittest.TestCase):
    """Tests for language config and indexable extensions."""

    def test_lang_config_populated(self):
        print("\n  ▶ TestLoadLanguages.test_lang_config_populated")
        import llm_light as cl
        self.assertIn(".java", cl._LANG_CONFIG)
        self.assertIn(".py", cl._LANG_CONFIG)

    def test_indexable_extensions_not_empty(self):
        print("\n  ▶ TestLoadLanguages.test_indexable_extensions_not_empty")
        import llm_light as cl
        self.assertGreater(len(cl.INDEXABLE_EXTENSIONS), 0)

    def test_load_languages_no_treesitter(self):
        print("\n  ▶ TestLoadLanguages.test_load_languages_no_treesitter")
        from llm_light import _load_languages
        import llm_light as cl
        orig_config = dict(cl._LANG_CONFIG)
        orig_ext = set(cl.INDEXABLE_EXTENSIONS)
        try:
            cl._LANG_CONFIG.clear()
            cl.INDEXABLE_EXTENSIONS.clear()
            with patch.object(cl, "_TREESITTER_AVAILABLE", False):
                _load_languages()
            for ext in _WANTED_LANGS:
                self.assertIn(ext, cl._LANG_CONFIG)
                self.assertIsNone(cl._LANG_CONFIG[ext])
        finally:
            cl._LANG_CONFIG.clear()
            cl._LANG_CONFIG.update(orig_config)
            cl.INDEXABLE_EXTENSIONS.clear()
            cl.INDEXABLE_EXTENSIONS.update(orig_ext)


if __name__ == "__main__":
    unittest.main()


class TestGlobalStatsFile(unittest.TestCase):
    """The suite once wrote its fake token usage into the developer's real
    ~/.llm_light_stats.json, inflating the lifetime savings it reports."""

    def test_the_test_suite_does_not_use_the_real_stats_file(self):
        print("\n  ▶ TestGlobalStatsFile.test_the_test_suite_does_not_use_the_real_stats_file")
        from llm_light import config, state
        real = Path.home() / ".llm_light_stats.json"
        self.assertNotEqual(config.GLOBAL_STATS_FILE.resolve(), real.resolve())
        self.assertNotEqual(state.GLOBAL_STATS_FILE.resolve(), real.resolve())

    def test_env_var_moves_the_stats_file(self):
        print("\n  ▶ TestGlobalStatsFile.test_env_var_moves_the_stats_file")
        import subprocess
        import tempfile
        target = Path(tempfile.mkdtemp()) / "stats.json"
        env = dict(os.environ, LLM_LIGHT_STATS_FILE=str(target))
        out = subprocess.run(
            [sys.executable, "-c", "import llm_light.config as c; print(c.GLOBAL_STATS_FILE)"],
            env=env, capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[2]),
        )
        self.assertEqual(out.stdout.strip(), str(target), out.stderr)


class TestMeasuredRetrievalDefaults(unittest.TestCase):
    """The default comes from tests/benchmarks/benchmark_models.py runs recorded
    in TOKEN-SAVINGS.md: a working-tree boost of 1.5 or more lost answers when
    an unrelated file was the modified one. (Call-graph expansion, the other
    measured default, was removed in #86.)"""

    def test_defaults_without_env_overrides(self):
        print("\n  ▶ TestMeasuredRetrievalDefaults.test_defaults_without_env_overrides")
        import subprocess
        env = {k: v for k, v in os.environ.items() if k != "LLM_LIGHT_WORKTREE_BOOST"}
        out = subprocess.run(
            [sys.executable, "-c", "import llm_light.config as c; print(c.WORKTREE_BOOST)"],
            env=env, capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[2]),
        )
        self.assertEqual(out.stdout.strip(), "1.0", out.stderr)


class TestABadSettingInTheEnvironment(unittest.TestCase):

    def test_a_value_that_is_no_number_falls_back_to_the_default(self):
        # It was a traceback out of the import, so even --help did not run.
        print("\n  ▶ TestABadSettingInTheEnvironment.test_a_value_that_is_no_number_falls_back_to_the_default")
        import subprocess
        names = ("WORKTREE_BOOST", "LLMLINGUA_RATE", "LLMLINGUA_MIN_TOKENS")
        read = "import llm_light.config as c; print(c.WORKTREE_BOOST, c.LLMLINGUA_TARGET_RATE, c.LLMLINGUA_MIN_TOKENS)"
        for bad in ("half", "", "nan"):
            env = dict(os.environ, **{f"LLM_LIGHT_{n}": bad for n in names})
            out = subprocess.run([sys.executable, "-c", read], env=env, capture_output=True, text=True,
                                 cwd=str(Path(__file__).resolve().parents[2]))
            self.assertEqual(out.stdout.split(), ["1.0", "0.5", "800"], (bad, out.stderr[-300:]))


class TestRetrievalBudgets(unittest.TestCase):

    def test_max_effort_retrieves_no_more_than_high(self):
        # 9,000 sent 298 more tokens per held-out on-topic question than 6,000 and found no
        # further answer file (benchmark_models.py --budget-sweep, #345).
        from llm_light import config
        self.assertEqual(config._RETRIEVAL_BUDGET["max"], config._RETRIEVAL_BUDGET["high"])


class TestRouteOnceDefault(unittest.TestCase):
    """The first question's model is kept by default; LLM_LIGHT_ROUTE_ONCE=0
    restores per-turn model routing."""

    def _route_once(self, value=None):
        import subprocess
        env = {k: v for k, v in os.environ.items() if k != "LLM_LIGHT_ROUTE_ONCE"}
        if value is not None:
            env["LLM_LIGHT_ROUTE_ONCE"] = value
        out = subprocess.run(
            [sys.executable, "-c", "import llm_light.config as c; print(c.ROUTE_ONCE)"],
            env=env, capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[2]),
        )
        return out.stdout.strip() or out.stderr

    def test_on_without_env_override(self):
        self.assertEqual(self._route_once(), "True")

    def test_zero_turns_it_off(self):
        self.assertEqual(self._route_once("0"), "False")
