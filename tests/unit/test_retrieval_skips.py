"""Retrieval does not send what the request already holds (#324).

* A file attached with @path goes with the question in full; its chunks took
  retrieval slots (often the first, since an attached file is usually the one being
  edited and gets the working-tree boost) and sent the same code twice.
* A greeting or meta request ("hi", "help", "compact") routes to Haiku at low
  effort with no scoring, yet retrieval still ran and attached whatever "help"
  matched, such as _print_help.
"""

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import llm_light as cl
import llm_light.state as state
from llm_light import config, llm


@pytest.fixture
def store():
    saved = (dict(cl.chunk_store), cl.TOP_K, cl.EMBED_MODEL, cl.embedder, cl.MIN_SCORE,
             cl.RELATIVE_SCORE_FLOOR)
    cl.chunk_store.clear()
    cl.chunk_store.update({
        "src/A.py::func_a": {"text": "def func_a(): pass", "emb": np.array([1.0, 0.0, 0.0]),
                             "emb_fast": np.array([1.0, 0.0, 0.0])},
        "src/A.py::func_a2": {"text": "def func_a2(): pass", "emb": np.array([0.9, 0.1, 0.0]),
                              "emb_fast": np.array([0.9, 0.1, 0.0])},
        "src\\B.py::func_b": {"text": "def func_b(): pass", "emb": np.array([0.7, 0.7, 0.0]),
                               "emb_fast": np.array([0.7, 0.7, 0.0])},
        "src/C.py::func_c": {"text": "def func_c(): pass", "emb": np.array([0.6, 0.0, 0.8]),
                             "emb_fast": np.array([0.6, 0.0, 0.8])},
    })
    cl.TOP_K = 5
    cl.EMBED_MODEL = "all-MiniLM-L6-v2"
    cl.MIN_SCORE = 0.0
    cl.RELATIVE_SCORE_FLOOR = 0.0
    embedder = MagicMock()
    embedder.encode.return_value = np.array([1.0, 0.0, 0.0])
    cl.embedder = embedder
    state.embedder_ready.set()
    yield embedder
    cl.chunk_store.clear()
    cl.chunk_store.update(saved[0])
    (_, cl.TOP_K, cl.EMBED_MODEL, cl.embedder, cl.MIN_SCORE, cl.RELATIVE_SCORE_FLOOR) = saved
    state.embedder_ready.clear()


def _files(hits):
    return {cid.split("::")[0].replace("\\", "/") for cid, _ in hits}


def test_without_an_attachment_the_attached_file_would_lead(store):
    _, hits = cl.retrieve("func a", token_budget=6_000)
    assert "src/A.py" in _files(hits)


def test_an_attached_files_chunks_are_not_retrieved(store):
    _, everything = cl.retrieve("func a", token_budget=6_000)
    _, hits = cl.retrieve("func a", token_budget=6_000, exclude_files={"src/A.py"})
    assert "src/A.py" not in _files(hits)
    # The copies are dropped; nothing new is pulled in to take their place.
    assert hits == [h for h in everything if not h[0].startswith("src/A.py")]


def test_the_match_ignores_the_path_separator(store):
    # On Windows the index keys files with a backslash; @ paths use a forward slash.
    _, hits = cl.retrieve("func a", token_budget=6_000, exclude_files={"src/B.py"})
    assert "src/B.py" not in _files(hits)


def test_excluding_every_file_retrieves_nothing(store):
    assert cl.retrieve("func a", exclude_files={"src/A.py", "src/B.py", "src/C.py"}) == ("", [])


def test_the_hybrid_path_excludes_them_too(store, monkeypatch):
    fast = MagicMock()
    fast.encode.return_value = np.array([1.0, 0.0, 0.0])
    monkeypatch.setattr(config, "HYBRID_RETRIEVAL", True)
    monkeypatch.setattr(state, "hybrid_index", True)
    monkeypatch.setattr(state, "fast_embedder", fast)
    state.fast_ready.set()
    for entry in cl.chunk_store.values():   # static vectors only: no dense model needed
        entry.pop("emb", None)
    _, hits = cl.retrieve("func a", token_budget=6_000)
    assert "src/A.py" in _files(hits)
    _, everything = cl.retrieve("func a", token_budget=6_000)
    _, hits = cl.retrieve("func a", token_budget=6_000, exclude_files={"src/A.py"})
    assert "src/A.py" not in _files(hits)
    assert hits == [h for h in everything if not h[0].startswith("src/A.py")]


# --- what chat() and one-shot turns ask retrieval for -----------------------------------

def _usage():
    u = MagicMock()
    u.input_tokens, u.output_tokens = 10, 5
    u.cache_creation_input_tokens = u.cache_read_input_tokens = 0
    return u


@pytest.fixture
def turn():
    saved = (list(state.conversation_history), state.turn_count)
    state.conversation_history.clear()
    retrieve = MagicMock(return_value=("", []))
    with patch("llm_light.providers.claude._make_streaming_api_call",
               side_effect=lambda **kw: ("answer", _usage(), False)), \
         patch.object(llm, "retrieve", retrieve), \
         patch.object(llm, "parse_edit_blocks", return_value=[]), \
         patch.object(llm, "_maybe_compress_history"), \
         patch.object(llm, "_print_reply"), patch.object(llm, "print_stats"), \
         patch("llm_light.config.LLMLINGUA_ENABLED", False):
        yield retrieve
    state.conversation_history[:] = saved[0]
    state.turn_count = saved[1]


ATTACHED = 'Files the user attached:\n\n<file path="src/A.py">\ndef func_a(): pass\n</file>'


def test_chat_excludes_the_files_it_attached(turn):
    llm.chat("fix @src/A.py", context=ATTACHED)
    assert turn.call_args.kwargs["exclude_files"] == {"src/A.py"}


def test_chat_without_attachments_excludes_nothing(turn):
    llm.chat("where is the retry loop?")
    assert not turn.call_args.kwargs.get("exclude_files")


@pytest.mark.parametrize("message", [
    "thanks", "Thank you!", "thanks, that's all for now", "great, thanks a lot!", "hello there",
    "good morning", "ok, bye", "Hey!"])
def test_a_message_of_pleasantries_only_is_meta(message):
    # "thanks, that's all for now" got 657 tokens of code (#374).
    assert llm._is_meta(message)


@pytest.mark.parametrize("message", [
    "thanks, now fix the login bug", "hi, what does main do", "ok", "great", "yes",
    "where is the goodbye message printed?", "thanks but why?", "good", "there"])
def test_a_message_that_asks_or_answers_something_is_not(message):
    assert not llm._is_meta(message)


def test_no_benchmark_question_about_the_code_counts_as_meta():
    from pathlib import Path
    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    for name in ("repo_questions", "repo_questions_heldout", "doc_questions", "doc_questions_heldout"):
        for q in json.loads((fixtures / f"{name}.json").read_text(encoding="utf-8"))["questions"]:
            if q["kind"] != "unrelated":
                assert not llm._is_meta(q["question"]), q["question"]


@pytest.fixture
def review(turn, monkeypatch):
    """A /review turn through the functions the prompt calls; returns the request sent."""
    from llm_light import main
    from llm_light.providers import claude
    sent = []
    monkeypatch.setattr(claude, "_make_streaming_api_call",
                        lambda **kw: sent.append(kw) or ("answer", _usage(), False))
    monkeypatch.setattr(main, "chat", llm.chat)
    monkeypatch.setattr(main, "_index_ready_for_query", lambda: True)
    monkeypatch.setattr(main.session, "save", lambda: None)
    main._review_turn("Review the changes against HEAD attached below.", "Diff against HEAD:\n+x = 1", False)
    return sent[0]


def test_a_review_retrieves_nothing(turn, review):
    # Its question is fixed, so retrieval returned the same chunks whatever the diff (#340).
    assert not turn.called
    assert "+x = 1" in json.dumps(review["messages"][-1]["content"])


def test_why_names_the_review(turn, review):
    from llm_light.retrieval import explain_last_retrieval
    assert "Retrieval skipped: /review sends the diff" in explain_last_retrieval()


def test_a_typed_question_still_retrieves(turn, monkeypatch):
    from llm_light import main
    monkeypatch.setattr(main, "chat", llm.chat)
    monkeypatch.setattr(main, "_index_ready_for_query", lambda: True)
    monkeypatch.setattr(main.session, "save", lambda: None)
    main._ask("review the retry loop in src/A.py")
    assert turn.called


@pytest.mark.parametrize("greeting", ["hi", "Hello!", "help", "compact", "who are you?"])
def test_a_greeting_retrieves_nothing(turn, greeting):
    llm.chat(greeting)
    turn.assert_not_called()


def test_a_question_that_starts_with_help_still_retrieves(turn):
    llm.chat("help me find the retry loop")
    turn.assert_called_once()


def test_a_one_shot_turn_excludes_attached_files_and_skips_greetings(turn):
    # The turn itself: one_shot() first indexes the working directory.
    llm._one_shot_turn("fix @src/A.py", False, True, context=ATTACHED)
    assert turn.call_args.kwargs["exclude_files"] == {"src/A.py"}
    turn.reset_mock()
    llm._one_shot_turn("hi", False, True)
    turn.assert_not_called()
