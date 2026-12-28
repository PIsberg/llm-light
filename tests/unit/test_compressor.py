"""Tests for llm_light/compressor.py (LLMLingua-2 integration)."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ["ANTHROPIC_API_KEY"] = "sk-ant-test-key"
project_root = str(Path(__file__).resolve().parent.parent.parent)
sys.path.insert(0, project_root)

from llm_light import compressor


def _reset_singleton():
    compressor._compressor = None
    compressor._load_error = None
    compressor._load_attempted = False
    compressor._load_thread = None
    compressor._load_done.clear()


def _mark_loaded():
    """Mark the background loader as complete for tests that exercise the
    post-load path without actually loading a model."""
    compressor._load_done.set()


class TestCompressContext(unittest.TestCase):
    def setUp(self):
        _reset_singleton()

    def test_empty_input_is_noop(self):
        out, info = compressor.compress_context("")
        self.assertEqual(out, "")
        self.assertTrue(info["skipped"])
        self.assertEqual(info["reason"], "empty")

    def test_disabled_by_config(self):
        text = "hello " * 1000
        with patch.object(compressor.config, "LLMLINGUA_ENABLED", False):
            out, info = compressor.compress_context(text)
        self.assertEqual(out, text)
        self.assertTrue(info["skipped"])
        self.assertEqual(info["reason"], "disabled")

    def test_short_input_below_min_tokens_is_skipped(self):
        # 100 chars ≈ 25 tokens, well below LLMLINGUA_MIN_TOKENS (800)
        with patch.object(compressor.config, "LLMLINGUA_ENABLED", True):
            out, info = compressor.compress_context("short text " * 10)
        self.assertTrue(info["skipped"])
        self.assertEqual(info["reason"], "below_min_tokens")

    def test_fallback_when_llmlingua_missing(self):
        # Directly inject the "not installed" state to avoid a race where a
        # background compressor thread (started by an earlier test) runs
        # concurrently and corrupts the singleton between _reset_singleton()
        # and get_compressor(), causing reason="load_failed" instead.
        long_text = "x" * 10_000  # ~2500 tokens estimated
        with patch.object(compressor.config, "LLMLINGUA_ENABLED", True):
            _reset_singleton()
            with compressor._load_lock:
                compressor._load_attempted = True
                compressor._load_error = ImportError("No module named 'llmlingua'")
                compressor._load_done.set()
            out, info = compressor.compress_context(long_text)
        self.assertEqual(out, long_text)
        self.assertTrue(info["skipped"])
        self.assertEqual(info["reason"], "llmlingua_not_installed")

    def test_skipped_when_loader_not_ready(self):
        # Enabled + long input + loader thread hasn't finished → should skip,
        # NOT block waiting for the model.
        long_text = "x" * 10_000
        with patch.object(compressor.config, "LLMLINGUA_ENABLED", True), \
             patch.object(compressor, "start_background_load") as mock_start:
            # Ensure _load_done is clear (default after reset).
            out, info = compressor.compress_context(long_text)
        self.assertEqual(out, long_text)
        self.assertTrue(info["skipped"])
        self.assertEqual(info["reason"], "still_loading")
        mock_start.assert_called_once()

    def test_mocked_compressor_path(self):
        long_text = "x" * 10_000
        fake_result = {
            "compressed_prompt": "xxx compressed xxx",
            "origin_tokens": 2500,
            "compressed_tokens": 1000,
        }
        fake_comp = MagicMock()
        fake_comp.compress_prompt.return_value = fake_result

        with patch.object(compressor.config, "LLMLINGUA_ENABLED", True), \
             patch.object(compressor, "get_compressor", return_value=fake_comp):
            _mark_loaded()
            out, info = compressor.compress_context(long_text, rate=0.4)

        fake_comp.compress_prompt.assert_called_once()
        self.assertEqual(out, "xxx compressed xxx")
        self.assertFalse(info["skipped"])
        self.assertEqual(info["tokens_before"], 2500)
        self.assertEqual(info["tokens_after"], 1000)
        self.assertAlmostEqual(info["ratio"], 0.4)
        self.assertGreaterEqual(info["elapsed_ms"], 0.0)

    def test_runtime_error_returns_original(self):
        long_text = "x" * 10_000
        fake_comp = MagicMock()
        fake_comp.compress_prompt.side_effect = RuntimeError("boom")

        with patch.object(compressor.config, "LLMLINGUA_ENABLED", True), \
             patch.object(compressor, "get_compressor", return_value=fake_comp):
            _mark_loaded()
            out, info = compressor.compress_context(long_text)

        self.assertEqual(out, long_text)
        self.assertTrue(info["skipped"])
        self.assertTrue(info["reason"].startswith("runtime_error:RuntimeError"))

    def test_no_gain_returns_original(self):
        long_text = "x" * 10_000
        # LLMLingua returned same-or-longer output → treat as no-op.
        fake_result = {
            "compressed_prompt": long_text + "!",
            "origin_tokens": 2500,
            "compressed_tokens": 2500,
        }
        fake_comp = MagicMock()
        fake_comp.compress_prompt.return_value = fake_result

        with patch.object(compressor.config, "LLMLINGUA_ENABLED", True), \
             patch.object(compressor, "get_compressor", return_value=fake_comp):
            _mark_loaded()
            out, info = compressor.compress_context(long_text)

        self.assertEqual(out, long_text)
        self.assertTrue(info["skipped"])
        self.assertEqual(info["reason"], "no_gain")


class TestAccumulateCompressionStats(unittest.TestCase):
    """Sanity-check the stats accumulator wired into llm.py."""

    def test_skipped_info_is_noop(self):
        from llm_light import llm, state
        before = dict(state.global_stats)
        llm._accumulate_compression_stats({"skipped": True, "reason": "disabled"})
        self.assertEqual(state.global_stats, before)

    def test_accumulates_delta_and_dollars(self):
        from llm_light import llm, state
        from llm_light.config import PRICE_WRITE
        with state.lock:
            pre_before  = state.global_stats["total_tokens_pre_compress"]
            post_before = state.global_stats["total_tokens_post_compress"]
            d_before    = state.global_stats["total_dollars_saved_llmlingua"]

        info = {"skipped": False, "tokens_before": 3000, "tokens_after": 1200}
        llm._accumulate_compression_stats(info)

        with state.lock:
            self.assertEqual(state.global_stats["total_tokens_pre_compress"],  pre_before  + 3000)
            self.assertEqual(state.global_stats["total_tokens_post_compress"], post_before + 1200)
            expected_d = d_before + (1800 / 1_000_000.0) * PRICE_WRITE
            self.assertAlmostEqual(state.global_stats["total_dollars_saved_llmlingua"], expected_d)


class TestLoaderDevice(unittest.TestCase):
    """Without CUDA the loader must ask llmlingua for the CPU. Its default is
    device_map="cuda", so on a CPU-only torch build (this machine) the model
    failed to load and every compression was silently skipped."""

    def setUp(self):
        _reset_singleton()

    def tearDown(self):
        _reset_singleton()

    def _load_with(self, cuda_available):
        fake_llmlingua = MagicMock()
        fake_torch = MagicMock()
        fake_torch.cuda.is_available.return_value = cuda_available
        with patch.dict(sys.modules, {"llmlingua": fake_llmlingua, "torch": fake_torch}):
            compressor.get_compressor()
        return fake_llmlingua.PromptCompressor.call_args.kwargs

    def test_uses_cpu_when_cuda_is_unavailable(self):
        kwargs = self._load_with(cuda_available=False)
        self.assertEqual(kwargs["device_map"], "cpu")

    def test_uses_cuda_when_available(self):
        kwargs = self._load_with(cuda_available=True)
        self.assertEqual(kwargs["device_map"], "cuda")


class TestLoaderReadsTheDiskFirst(unittest.TestCase):
    """A model on disk was still looked up on huggingface.co at each start, so where that
    site does not answer it was still loading after 200 s, and nothing was compressed."""

    def setUp(self):
        _reset_singleton()

    def tearDown(self):
        _reset_singleton()

    def _load(self, cached, factory):
        fake_llmlingua = MagicMock()
        fake_llmlingua.PromptCompressor.side_effect = factory
        with patch.dict(sys.modules, {"llmlingua": fake_llmlingua}), \
             patch("llm_light.compressor._device", return_value="cpu"), \
             patch("llm_light.executor._check_model_cached", return_value=cached):
            loaded = compressor.get_compressor()
        return loaded, [dict(c.kwargs.get("model_config") or {})
                        for c in fake_llmlingua.PromptCompressor.call_args_list]

    def test_a_cached_model_is_read_from_the_disk_alone(self):
        loaded, configs = self._load(True, lambda **kw: "model")
        self.assertEqual((loaded, configs), ("model", [{"local_files_only": True}]))

    def test_a_model_not_on_disk_is_downloaded(self):
        loaded, configs = self._load(False, lambda **kw: "model")
        self.assertEqual((loaded, configs), ("model", [{}]))

    def test_a_half_downloaded_model_is_fetched_again(self):
        def factory(**kw):
            if kw.get("model_config"):
                raise OSError("no file named model.safetensors")
            return "model"
        loaded, configs = self._load(True, factory)
        self.assertEqual((loaded, configs), ("model", [{"local_files_only": True}, {}]))


class TestLoaderDrawsNoProgressBar(unittest.TestCase):
    """transformers draws a "Loading weights" bar, and this load runs in the background,
    so it landed over the prompt."""

    def test_the_bar_is_off_before_the_model_loads(self):
        _reset_singleton()
        self.addCleanup(_reset_singleton)
        order = []
        fake_llmlingua, fake_logging = MagicMock(), MagicMock()
        fake_llmlingua.PromptCompressor.side_effect = lambda **kw: order.append("load") or "model"
        fake_logging.disable_progress_bar.side_effect = lambda: order.append("bar off")
        utils = MagicMock(logging=fake_logging)
        with patch.dict(sys.modules, {"llmlingua": fake_llmlingua, "transformers": MagicMock(utils=utils),
                                      "transformers.utils": utils, "transformers.utils.logging": fake_logging}), \
             patch("llm_light.compressor._device", return_value="cpu"), \
             patch("llm_light.executor._check_model_cached", return_value=False):
            compressor.get_compressor()
        self.assertEqual(order, ["bar off", "load"])


class TestMinTokensSetting(unittest.TestCase):
    """The skip threshold is configurable, like the other LLMLingua settings."""

    def test_min_tokens_is_read_from_environment(self):
        import subprocess
        env = dict(os.environ, LLM_LIGHT_LLMLINGUA_MIN_TOKENS="400",
                   ANTHROPIC_API_KEY="sk-ant-test-key")
        out = subprocess.run(
            [sys.executable, "-c", "from llm_light import config; print(config.LLMLINGUA_MIN_TOKENS)"],
            cwd=project_root, env=env, capture_output=True, text=True, check=True,
        ).stdout.strip()
        self.assertEqual(out, "400")


if __name__ == "__main__":
    unittest.main()
