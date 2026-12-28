"""
Tests for the hybrid index (#61): a static model indexes first so retrieval
works within seconds, a dense model fills in afterwards, and retrieval fuses
the two.

The models are faked with a deterministic bag-of-words embedder, so the tests
need no download and similarity still means something.
"""

import os
import re
import sys
import tempfile
import threading
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import llm_light.state as state
from llm_light import config, indexer, retrieval


class _BagOfWords:
    """Stands in for a SentenceTransformer: hashed word counts, normalised."""

    def __init__(self, name, dims=256):
        self.name = name
        self.dims = dims
        self.calls = 0

    def encode(self, texts, normalize_embeddings=True, **_kw):
        single = isinstance(texts, str)
        rows = []
        for text in [texts] if single else texts:
            self.calls += 1
            v = np.zeros(self.dims, dtype=np.float32)
            for word in re.findall(r"[a-z_]+", text.lower()):
                v[zlib.crc32(f"{self.name}:{word}".encode()) % self.dims] += 1.0
            n = np.linalg.norm(v)
            rows.append(v / n if n else v)
        return rows[0] if single else np.array(rows)


FILES = {
    "billing.py": "def calculate_invoice_total(items, tax):\n    return sum(items) * (1 + tax)\n",
    "auth.py": "def login_user(name, password):\n    return check_password(name, password)\n",
    "report.py": "def render_sales_report(rows):\n    return '\\n'.join(rows)\n",
}


class _HybridProject(unittest.TestCase):
    """A temp project with the hybrid index switched on and fake models."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.orig_cwd = os.getcwd()
        os.chdir(self.tmp)
        for name, text in FILES.items():
            Path(name).write_text(text, encoding="utf-8")
        self.models = {}
        # index_files rebinds the hash dicts; later tests hold the originals.
        self._saved = {k: getattr(state, k) for k in (
            "fast_embedder", "embedder", "EMBED_MODEL", "TOP_K", "last_retrieval_mode",
            "_file_hashes", "_file_stats", "_source_files", "hybrid_index")}
        self._store = dict(state.chunk_store)
        state.chunk_store.clear()
        state.fast_embedder = state.embedder = None
        state.embedder_ready.clear()
        state.dense_ready.clear()
        state.fast_ready.clear()
        state.hybrid_index = False
        for p in (patch.object(config, "HYBRID_RETRIEVAL", True),
                  patch.object(indexer, "_load_embedding_model", side_effect=self._load),
                  patch("llm_light.executor._load_embedding_model", side_effect=self._load)):
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        os.chdir(self.orig_cwd)
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)
        for k, v in self._saved.items():
            setattr(state, k, v)
        state.chunk_store.clear()
        state.chunk_store.update(self._store)
        state.embedder_ready.clear()
        state.dense_ready.clear()

    def _load(self, name, quiet=False):
        self.models.setdefault(name, _BagOfWords(name))
        return self.models[name]

    def _files_retrieved(self, question):
        _ctx, hits = retrieval.retrieve(question, token_budget=3000, effort="medium")
        return [h[0].split("::")[0] for h in hits]


class TestHybridScores(unittest.TestCase):

    def test_fuses_z_scores_so_neither_scale_dominates(self):
        print("\n  ▶ TestHybridScores.test_fuses_z_scores_so_neither_scale_dominates")
        fast = np.array([0.30, 0.10, 0.10, 0.10])     # static: chunk 0
        dense = np.array([0.10, 0.90, 0.10, 0.10])    # dense: chunk 1, bigger raw scale
        fused = retrieval.hybrid_scores(fast, dense, fast_min=0.2, dense_min=0.2)
        self.assertAlmostEqual(fused[0], fused[1])
        self.assertGreater(fused[1], fused[2])

    def test_nothing_related_returns_none(self):
        print("\n  ▶ TestHybridScores.test_nothing_related_returns_none")
        weak = np.array([0.05, 0.10, 0.12])
        self.assertIsNone(retrieval.hybrid_scores(weak, weak, fast_min=0.22, dense_min=0.21))
        self.assertIsNotNone(retrieval.hybrid_scores(weak, weak + 0.2, fast_min=0.22, dense_min=0.21))

    def test_static_alone_until_dense_scores_exist(self):
        print("\n  ▶ TestHybridScores.test_static_alone_until_dense_scores_exist")
        fast = np.array([0.5, 0.1, 0.3])
        fused = retrieval.hybrid_scores(fast, None, fast_min=0.2)
        self.assertEqual(int(np.argmax(fused)), 0)


    def test_a_chunk_that_cannot_be_sent_does_not_make_a_question_related(self):
        # "hello there" cleared the floor on a test file's chunk, which retrieval then
        # excluded, and the question got unrelated code instead (#315).
        fast = np.array([0.10, 0.60])
        dense = np.array([0.10, 0.60])
        sendable = np.array([True, False])
        self.assertIsNone(retrieval.hybrid_scores(fast, dense, sendable=sendable))
        self.assertIsNotNone(retrieval.hybrid_scores(fast, dense))

    def test_static_alone_still_counts_every_chunk(self):
        # Without the dense scores the test files' chunks are what keeps 2 of 37 on-topic
        # questions above the static floor (#315).
        self.assertIsNotNone(retrieval.hybrid_scores(np.array([0.10, 0.60]), None,
                                                     sendable=np.array([True, False])))

    def test_the_dense_floor_stops_the_off_topic_scores_measured(self):
        # Best sendable chunk: 0.226 for the weather in Paris, 0.256 for the weakest
        # on-topic question (#315).
        with patch.object(state, "EMBED_MODEL", config.DENSE_EMBED_MODEL):
            low = np.array([0.10, 0.05])
            self.assertIsNone(retrieval.hybrid_scores(low, np.array([0.226, 0.1])))
            self.assertIsNotNone(retrieval.hybrid_scores(low, np.array([0.256, 0.1])))


class TestHybridIndex(_HybridProject):

    def test_static_index_answers_before_the_dense_vectors_exist(self):
        print("\n  ▶ TestHybridIndex.test_static_index_answers_before_the_dense_vectors_exist")
        indexer.index_files(quiet=True, dense="skip")
        self.assertTrue(state.chunk_store)
        self.assertTrue(all("emb_fast" in e and "emb" not in e for e in state.chunk_store.values()))
        self.assertNotIn(config.DENSE_EMBED_MODEL, self.models)  # never loaded
        self.assertEqual(self._files_retrieved("calculate invoice total with tax")[0], "billing.py")
        self.assertIn("static", state.last_retrieval_mode)

    def test_dense_pass_fills_every_chunk_and_retrieval_fuses(self):
        print("\n  ▶ TestHybridIndex.test_dense_pass_fills_every_chunk_and_retrieval_fuses")
        indexer.index_files(quiet=True, dense="sync")
        self.assertTrue(all("emb" in e for e in state.chunk_store.values()))
        self.assertTrue(state.dense_ready.is_set())
        self.assertEqual(self._files_retrieved("login user password check")[0], "auth.py")
        self.assertIn("hybrid", state.last_retrieval_mode)

    def test_background_pass_does_not_block_index_files(self):
        print("\n  ▶ TestHybridIndex.test_background_pass_does_not_block_index_files")
        gate = threading.Event()
        dense = _BagOfWords(config.DENSE_EMBED_MODEL)
        real_encode = dense.encode
        dense.encode = lambda *a, **k: (gate.wait(5), real_encode(*a, **k))[1]
        self.models[config.DENSE_EMBED_MODEL] = dense
        indexer.index_files(quiet=True, dense="background")
        self.assertFalse(state.dense_ready.is_set())   # still embedding
        self.assertTrue(self._files_retrieved("render sales report rows"))
        gate.set()
        self.assertTrue(state.dense_ready.wait(5))

    def _dense_in_the_cache(self):
        return sum("emb" in e for e in indexer._decode_index(config.CACHE_INDEX.read_bytes()).values())

    def _many_files(self, n):
        for i in range(n):
            Path(f"m{i}.py").write_text(f"def f{i}():\n    return {i}\n", encoding="utf-8")

    def test_quitting_keeps_the_dense_vectors_made_so_far(self):
        # 380 s for 1,400 chunks: every session shorter than that threw its work away, and
        # the next one started from nothing.
        self._many_files(150)
        dense = _BagOfWords(config.DENSE_EMBED_MODEL)
        real_encode, batches = dense.encode, []

        def encode(texts, **kw):
            batches.append(len(texts))
            if len(batches) == 2:
                state.stop_event.set()  # the user quits during the second batch
            return real_encode(texts, **kw)

        dense.encode = encode
        self.models[config.DENSE_EMBED_MODEL] = dense
        self.addCleanup(state.stop_event.clear)
        state.stop_event.clear()
        indexer.index_files(quiet=True, dense="sync")
        self.assertEqual(len(batches), 2)
        self.assertFalse(state.dense_ready.is_set())
        self.assertEqual(self._dense_in_the_cache(), sum(batches))

    def test_the_dense_pass_saves_as_it_goes(self):
        # Quitting ends the process without waiting for the batch in flight, so what the
        # stop finds is not enough.
        self._many_files(150)
        dense = _BagOfWords(config.DENSE_EMBED_MODEL)
        real_encode, seen = dense.encode, []

        def encode(texts, **kw):
            seen.append(self._dense_in_the_cache())
            return real_encode(texts, **kw)

        dense.encode = encode
        self.models[config.DENSE_EMBED_MODEL] = dense
        with patch.object(indexer, "DENSE_SAVE_SECS", 0):
            indexer.index_files(quiet=True, dense="sync")
        self.assertEqual(seen, [0, indexer._DENSE_BATCH, 2 * indexer._DENSE_BATCH])

    def test_unrelated_question_retrieves_nothing(self):
        print("\n  ▶ TestHybridIndex.test_unrelated_question_retrieves_nothing")
        indexer.index_files(quiet=True, dense="sync")
        self.assertEqual(self._files_retrieved("bake sourdough bread"), [])

    def test_a_question_only_the_tests_match_retrieves_nothing(self):
        Path("tests").mkdir()
        Path("tests/test_oven.py").write_text("def bake(sourdough, bread):\n    return sourdough, bread\n", encoding="utf-8")
        indexer.index_files(quiet=True, dense="sync")
        self.assertTrue(any("test_oven" in cid for cid in state.chunk_store))
        self.assertEqual(self._files_retrieved("bake sourdough bread"), [])
        # Asked about the tests, the same chunk may be sent.
        self.assertTrue(any("test_oven" in f for f in self._files_retrieved("test bake sourdough bread")))

    def test_a_project_of_tests_only_still_gets_its_chunks(self):
        for name in FILES:
            Path(name).unlink()
        Path("tests").mkdir()
        Path("tests/oven.py").write_text("def bake(sourdough, bread):\n    return sourdough, bread\n", encoding="utf-8")
        indexer.index_files(quiet=True, dense="sync")
        self.assertTrue(self._files_retrieved("bake sourdough bread"))

    def test_cache_reuses_vectors_and_drops_only_a_changed_model(self):
        print("\n  ▶ TestHybridIndex.test_cache_reuses_vectors_and_drops_only_a_changed_model")
        indexer.index_files(quiet=True, dense="sync")
        state.chunk_store.clear()
        state.fast_embedder = state.embedder = None
        self.models.clear()
        indexer.index_files(quiet=True, dense="skip")
        self.assertEqual(self.models[config.FAST_EMBED_MODEL].calls, 0)  # all from the cache
        self.assertTrue(all("emb" in e for e in state.chunk_store.values()))

        state.chunk_store.clear()
        state.fast_embedder = state.embedder = None
        with patch.object(config, "DENSE_EMBED_MODEL", "some-other-dense-model"):
            indexer.index_files(quiet=True, dense="skip")
        entries = list(state.chunk_store.values())
        self.assertTrue(all("emb_fast" in e for e in entries))
        self.assertFalse(any("emb" in e for e in entries))  # re-embedded later, not reused

    def test_warm_start_does_not_wait_for_the_model(self):
        print("\n  ▶ TestHybridIndex.test_warm_start_does_not_wait_for_the_model")
        # Live, a warm start took 16 s: the static model was loaded before
        # index_files returned although every vector came from the cache.
        indexer.index_files(quiet=True, dense="sync")
        state.chunk_store.clear()
        state.fast_embedder = state.embedder = None
        state.fast_ready.clear()
        gate = threading.Event()
        loaded = self._load

        def slow_load(name, quiet=False):
            if name == config.FAST_EMBED_MODEL:
                gate.wait(5)
            return loaded(name, quiet)

        with patch.object(indexer, "_load_embedding_model", side_effect=slow_load):
            indexer.index_files(quiet=True, dense="skip")
            self.assertTrue(state.chunk_store)            # the index is usable...
            self.assertFalse(state.fast_ready.is_set())   # ...before the model is loaded
            gate.set()
            self.assertEqual(self._files_retrieved("login user password")[0], "auth.py")

    def test_the_dense_model_is_loaded_once(self):
        # A file saved while a warm start still loads it began a second load of 420 MB, and
        # /clear loaded it again.
        indexer.index_files(quiet=True, dense="sync")
        state.chunk_store.clear()
        state.fast_embedder = state.embedder = None
        state.embedder_ready.clear()
        gate, loads, loaded = threading.Event(), [], self._load

        def slow_load(name, quiet=False):
            if name == config.DENSE_EMBED_MODEL:
                loads.append(name)
                gate.wait(5)
            return loaded(name, quiet)

        with patch.object(indexer, "_load_embedding_model", side_effect=slow_load), \
             patch("llm_light.executor._load_embedding_model", side_effect=slow_load), \
             patch.object(indexer, "_start_applier"):
            indexer.index_files(quiet=True, dense="background")
            Path("billing.py").write_text("def refund_order(order_id):\n    return order_id\n", encoding="utf-8")
            indexer._note_change("billing.py", False)
            indexer.apply_changes()
            threading.Timer(0.2, gate.set).start()
            self.assertTrue(state.dense_ready.wait(5))
            indexer.index_files(quiet=True, dense="sync")  # /clear
        self.assertEqual(len(loads), 1)

    def test_first_query_after_a_warm_start_waits_for_the_dense_model(self):
        print("\n  ▶ TestHybridIndex.test_first_query_after_a_warm_start_waits_for_the_dense_model")
        # Live, the first query after a warm start used the static model
        # alone although every dense vector was cached: mpnet was loading.
        indexer.index_files(quiet=True, dense="sync")
        state.chunk_store.clear()
        state.fast_embedder = state.embedder = None
        state.embedder_ready.clear()
        gate = threading.Event()
        loaded = self._load

        def slow_load(name, quiet=False):
            if name == config.DENSE_EMBED_MODEL:
                gate.wait(5)
            return loaded(name, quiet)

        with patch("llm_light.executor._load_embedding_model", side_effect=slow_load):
            indexer.index_files(quiet=True, dense="background")
            threading.Timer(0.2, gate.set).start()
            self._files_retrieved("login user password")
        self.assertIn("hybrid", state.last_retrieval_mode)

    def test_saved_file_gets_both_vectors(self):
        print("\n  ▶ TestHybridIndex.test_saved_file_gets_both_vectors")
        indexer.index_files(quiet=True, dense="sync")
        Path("billing.py").write_text("def refund_order(order_id):\n    return order_id\n", encoding="utf-8")
        with patch.object(indexer, "_start_applier"):
            indexer._note_change("billing.py", False)
            indexer.apply_changes()
        self.assertTrue(state.dense_ready.wait(5))  # on a thread of its own
        ids = [cid for cid in state.chunk_store if cid.startswith("billing.py")]
        self.assertTrue(ids)
        self.assertTrue(all("emb" in state.chunk_store[c] and "emb_fast" in state.chunk_store[c] for c in ids))
        self.assertEqual(self._files_retrieved("where is refund_order with order_id")[0], "billing.py")


if __name__ == "__main__":
    unittest.main()
