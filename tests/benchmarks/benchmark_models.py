#!/usr/bin/env python3
"""
Embedding-model benchmark on this repository (issue #61).

For every question in tests/fixtures/repo_questions.json (a question about this
repo and the file that answers it, or an unrelated question that should get no
context), this runs llm_light's real retrieval selection and reports:

  * file-level MRR: rank of the answering file by its best chunk
  * selected: did the answering file reach the context the model would see
    (medium effort budget), and how many files were sent
  * unrelated: how many off-topic questions got no context, as they should

for the single dense models and for the hybrid static + dense fusion.

    python tests/benchmarks/benchmark_models.py                  # default set
    python tests/benchmarks/benchmark_models.py --cache-dir .bench_cache
    python tests/benchmarks/benchmark_models.py --sweep          # tune floors

Embeddings are cached per model in --cache-dir, so re-runs and threshold sweeps
take seconds. Embedding the repo with all-mpnet-base-v2 takes ~6 minutes on CPU.
Run from the repository root. Not collected by pytest.
"""
import argparse
import json
import re
import sys
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import llm_light.state as state  # noqa: E402
from llm_light import config, retrieval  # noqa: E402
from llm_light.config import INDEXABLE_EXTENSIONS, _DOC_PREFIX, _QUERY_PREFIX  # noqa: E402
from llm_light.indexer import _is_skipped  # noqa: E402
from llm_light.parsing import chunk_file, embed_text  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "repo_questions.json"
FAST = config.FAST_EMBED_MODEL
DENSE_MODELS = ["all-MiniLM-L6-v2", "all-mpnet-base-v2"]
BUDGET = config._RETRIEVAL_BUDGET["medium"]
BUDGET_SWEEP = (500, 750, 1_000, 1_500, 2_000, 3_000, 4_500, 6_000, 9_000)
TEST_POLICY = {"policy": "exclude", "penalty": 0.0}
_TEST_WORDS = re.compile(r"\btests?\b|\btesting\b|\bspec\b|\bpytest\b", re.IGNORECASE)


def apply_test_policy(fused, is_test, question):
    """Adjust fused scores for chunks under tests/, unless the question is about tests."""
    policy = TEST_POLICY["policy"]
    if policy == "keep" or _TEST_WORDS.search(question):
        return fused
    if policy == "exclude":
        return np.where(is_test, -np.inf, fused)
    return fused - TEST_POLICY["penalty"] * is_test


def collect_chunks():
    chunks = []
    for p in sorted(Path(".").rglob("*")):
        if p.is_file() and p.suffix.lower() in INDEXABLE_EXTENSIONS and not _is_skipped(p):
            chunks.extend(chunk_file(str(p), p.read_text(encoding="utf-8", errors="ignore")))
    return chunks


def file_of(chunk_id):
    return chunk_id.split("::")[0].replace("\\", "/")


def _digest(texts):
    import hashlib
    return hashlib.sha256("\0".join(texts).encode("utf-8")).hexdigest()


def embed(model_name, chunks, questions, cache_dir):
    """(chunk matrix, question matrix) for a model, cached on disk.

    Chunks and questions are cached apart, so switching --fixture embeds only the new
    questions, not the repository (minutes with a dense model). Each is keyed on the
    embedded texts, not just the ids: an edited function keeps its id, and its stale
    vector would be reused silently. What llm_light embeds: the dense models get path
    and body (#264), the static model the full chunk text.
    """
    key = model_name.replace("/", "__")
    texts = [c["text"] if model_name == FAST else embed_text(c["text"]) for c in chunks]
    asked = [q["question"] for q in questions]
    model = None

    def cached(name, inputs, prefix, **kw):
        nonlocal model
        digest_path, vec_path = cache_dir / f"{key}.{name}.digest", cache_dir / f"{key}.{name}.npy"
        digest = _digest(inputs)
        if digest_path.exists() and vec_path.exists() and digest_path.read_text() == digest:
            return np.load(vec_path)
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(model_name, device="cpu")
        if name == "chunks":
            print(f"  embedding {len(chunks)} chunks with {model_name}...", flush=True)
        V = model.encode([prefix + t for t in inputs], normalize_embeddings=True, **kw)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(vec_path, V)
        digest_path.write_text(digest)
        return V

    E = cached("chunks", texts, _DOC_PREFIX.get(model_name, ""), batch_size=64)
    Q = cached(f"questions-{_digest(asked)[:16]}", asked, _QUERY_PREFIX.get(model_name, ""))
    return E, Q


def evaluate(name, ids, files, questions, select, budget=BUDGET, effort=None):
    """select(i, k) -> list of (chunk_id, score) for question i, or [] for none. With an
    `effort`, tokens are counted as retrieve() renders the picks at it; without, every pick
    in full."""
    k = max(2, round(state.TOP_K * budget / config.TARGET_RETRIEVED_TOKENS))
    out = {"name": name, "identifier": [0, 0], "paraphrase": [0, 0], "unrelated": [0, 0],
           "files_sent": [], "tokens_sent": []}
    for i, q in enumerate(questions):
        picked = select(i, k)
        sent = {file_of(c) for c, _ in picked}
        bucket = out[q["kind"]]
        bucket[1] += 1
        if q["kind"] == "unrelated":
            bucket[0] += not picked
        else:
            bucket[0] += q["file"] in sent
            out["files_sent"].append(len(sent))
        # What the model is sent: each file's header once, comments stripped (#288), and
        # past the first picks a summary line for each (#345).
        text = "" if not picked else (retrieval._render_retrieved_context(picked, effort) if effort
                                      else retrieval._dedup_retrieved_context(picked))
        out["tokens_sent"].append(retrieval._estimate_tokens(text) if text else 0)
    return out


def report(r):
    i, p, u = r["identifier"], r["paraphrase"], r["unrelated"]
    print(f"{r['name']:34} right file sent: identifier {i[0]:2}/{i[1]}  paraphrase {p[0]:2}/{p[1]}"
          f"  | unrelated got nothing {u[0]}/{u[1]}  | files sent median {np.median(r['files_sent']):.0f}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", type=Path, default=ROOT / ".llm_light_cache" / "bench")
    ap.add_argument("--fixture", type=Path, default=FIXTURE,
                    help="question set; tests/fixtures/repo_questions_heldout.json checks a floor "
                         "or gap chosen on the default set against questions it was not tuned on")
    ap.add_argument("--sweep", action="store_true", help="also sweep HYBRID_SCORE_GAP and the floors")
    ap.add_argument("--budgets", action="store_true", help="also report recall and tokens per effort budget")
    ap.add_argument("--budget-sweep", action="store_true",
                    help="--budgets, with each effort at every budget in BUDGET_SWEEP (#345)")
    ap.add_argument("--worktree", action="store_true",
                    help="also report the working-tree boost with the right file, or an unrelated "
                         "file, marked as modified")
    ap.add_argument("--test-policy", choices=["keep", "exclude", "penalty"], default="exclude",
                    help="for chunks under tests/: keep them, drop them, or subtract --test-penalty "
                         "from their fused score. Not applied when the question mentions tests.")
    ap.add_argument("--test-penalty", type=float, default=1.0, help="fused z-score units (penalty policy)")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    TEST_POLICY["policy"], TEST_POLICY["penalty"] = args.test_policy, args.test_penalty

    questions = json.loads(args.fixture.read_text(encoding="utf-8"))["questions"]
    chunks = collect_chunks()
    ids = [c["id"] for c in chunks]
    files = [file_of(c) for c in ids]
    is_test = np.array([f.startswith("tests/") for f in files])
    state.chunk_store.clear()
    state.chunk_store.update({c["id"]: {"text": c["text"]} for c in chunks})
    avg_tokens = max(1, sum(len(c["text"]) for c in chunks) // len(chunks) // 4)
    state.TOP_K = max(2, min(15, round(config.TARGET_RETRIEVED_TOKENS / avg_tokens)))
    print(f"{len(chunks)} chunks, {len(set(files))} files, {len(questions)} questions, "
          f"TOP_K {state.TOP_K}, medium budget {BUDGET} tokens\n")

    Ef, Qf = embed(FAST, chunks, questions, args.cache_dir)
    dense = {m: embed(m, chunks, questions, args.cache_dir) for m in DENSE_MODELS}

    def dense_only(model):
        E, Q = dense[model]
        return lambda i, k: retrieval._adaptive_select_pairs(ids, E @ Q[i], BUDGET, k)

    def hybrid(model, gap=None, fast_min=None, dense_min=None, budget=BUDGET, worktree=False, effort=None):
        detail = retrieval._detail_count(effort) if effort else None   # as _retrieve_hybrid charges

        def select(i, k):
            s_fast = Ef @ Qf[i]
            s_dense = None
            if model:
                E, Q = dense[model]
                s_dense = E @ Q[i]
            sendable = (retrieval._sendable_chunks(ids, questions[i]["question"])
                        if TEST_POLICY["policy"] == "exclude" else None)
            fused = retrieval.hybrid_scores(s_fast, s_dense, fast_min=fast_min, sendable=sendable,
                                            dense_min=dense_min if dense_min is not None
                                            else config.HYBRID_MIN_SCORE.get(model, config.MIN_SCORE))
            if fused is not None:
                fused = apply_test_policy(fused, is_test, questions[i]["question"])
                if worktree:
                    fused = retrieval._boost_modified_chunks(fused, ids)
            return [] if fused is None else retrieval._hybrid_select_pairs(ids, fused, budget, k, gap=gap,
                                                                                   detail=detail)
        return select

    print("Dense only (before #61: MIN_SCORE / RELATIVE_SCORE_FLOOR):")
    for m in DENSE_MODELS:
        report(evaluate(m, ids, files, questions, dense_only(m)))
    print("\nHybrid (as configured):")
    report(evaluate("static only (dense pass running)", ids, files, questions, hybrid(None)))
    for m in DENSE_MODELS:
        report(evaluate(f"static + {m}", ids, files, questions, hybrid(m)))

    if args.budgets or args.budget_sweep:
        m = config.DENSE_EMBED_MODEL
        print(f"\nPer-effort budget, static + {m} (tokens = rendered context, estimated):")
        for effort, shipped in config._RETRIEVAL_BUDGET.items():
            tried = BUDGET_SWEEP if args.budget_sweep else (shipped,)
            for budget in sorted({shipped, *tried}):
                r = evaluate(f"{effort} budget {budget}" + (" (shipped)" if args.budget_sweep and budget == shipped
                                                            else ""), ids, files, questions,
                             hybrid(m, budget=budget, effort=effort), budget=budget, effort=effort)
                report(r)
                print(f"{'':34} tokens sent median {np.median(r['tokens_sent']):.0f}"
                      f"  mean {np.mean(r['tokens_sent']):.0f}")

    if args.worktree:
        m = config.DENSE_EMBED_MODEL
        sources = sorted({f for f in files if not f.startswith("tests/")})
        boosted = hybrid(m, worktree=True)
        print(f"\nWorking-tree boost, static + {m}. 'right file' marks the answer's file as "
              "modified, 'other file' an unrelated source file:")
        for scenario in ("right file", "other file"):
            for boost in (0.0, 0.5, 0.75, 1.0, 1.5, 2.0):

                def select(i, k, scenario=scenario, boost=boost):
                    gold = questions[i].get("file")
                    if scenario == "right file":
                        modified = [gold] if gold else []
                    else:
                        others = [f for f in sources if f != gold]
                        modified = [others[i % len(others)]]
                    with mock.patch.object(retrieval, "_modified_paths", lambda: modified), \
                            mock.patch.object(config, "WORKTREE_BOOST", boost):
                        return boosted(i, k)

                r = evaluate(f"{scenario}, boost {boost}", ids, files, questions, select)
                report(r)
                print(f"{'':34} tokens sent median {np.median(r['tokens_sent']):.0f}"
                      f"  mean {np.mean(r['tokens_sent']):.0f}")

    if args.sweep:
        m = config.DENSE_EMBED_MODEL
        print(f"\nSweep, static + {m}:")
        for gap in (0.75, 1.0, 1.5, 2.0, 3.0):
            report(evaluate(f"gap {gap}", ids, files, questions, hybrid(m, gap=gap)))
        for fmin in (0.18, 0.20, 0.22, 0.24):
            for dmin in (0.17, 0.19, 0.21, 0.23, 0.25):
                report(evaluate(f"fast_min {fmin} dense_min {dmin}", ids, files, questions,
                                hybrid(m, fast_min=fmin, dense_min=dmin)))


if __name__ == "__main__":
    main()
