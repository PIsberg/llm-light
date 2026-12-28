"""The skeleton a conversation sends stays as it was; changes go with the question (#364).

The skeleton comes before the messages in the prompt, so one new file used to rewrite
its 1-hour cache entry and the whole history's. And through main.chat the change never
arrived at all: llm_light._sync_bindings() copied the package's older skeleton over the
one the file watcher had just built. Everything here runs the real watcher handler, the
real skeleton code and the chat() a session calls.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-dummy-test-key")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import llm_light
import llm_light.state as state
from llm_light import config, doctor, indexer, llm, main
from llm_light.providers import claude

HEADER = "Project changes since"


def _usage():
    return MagicMock(input_tokens=1, output_tokens=1,
                     cache_creation_input_tokens=0, cache_read_input_tokens=0)


class Session:
    """A project on disk, its watcher, and the requests its turns send."""

    def __init__(self, root):
        self.root = root
        self.requests = []

    def complete(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs, default=str)))
        return "answer", _usage(), False

    def ask(self, question="what does it do"):
        llm_light.chat(question, use_index=False)
        return self.requests[-1]

    def event(self, kind, name):
        event = MagicMock(is_directory=False, src_path=str(self.root / name))
        getattr(indexer.SourceHandler(), kind)(event)
        indexer.apply_changes()

    def create(self, name, text="x = 1\n"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        self.event("on_created", name)

    def delete(self, name):
        (self.root / name).unlink()
        self.event("on_deleted", name)

    def edit(self, name, text):
        (self.root / name).write_text(text, encoding="utf-8")
        self.event("on_modified", name)


def _skeleton(request):
    return request["system"][1]["text"]


def _question(request):
    content = request["messages"][-1]["content"]
    return content if isinstance(content, str) else content[-1]["text"]


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for i in range(12):
        (tmp_path / f"module_number_{i}.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "CLAUDE.md").write_text(
        "# Rules\n\n" + "\n".join(f"- rule number {i} stays as it is" for i in range(40))
        + "\n- use tabs\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", "."], check=True)
    subprocess.run(["git", "add", "-A"], check=True)
    made = Session(tmp_path)
    monkeypatch.setattr(claude, "_make_streaming_api_call", made.complete)
    monkeypatch.setattr(llm, "AUTH_MODE", "API_KEY")
    monkeypatch.setattr(llm, "route_query", lambda q: (llm.MODEL_SONNET, "medium", 4_096))
    monkeypatch.setattr(llm, "print_stats", lambda *a, **k: None)
    monkeypatch.setattr(llm, "_print_reply", lambda *a, **k: None)
    monkeypatch.setattr(llm, "notify", lambda *a, **k: None)
    monkeypatch.setattr(indexer, "reindex_file", lambda *a, **k: None)
    monkeypatch.setattr(indexer, "_remove_file_from_index", lambda *a, **k: None)
    monkeypatch.setattr(indexer, "_start_applier", lambda: None)  # Session.event applies them
    monkeypatch.setattr(state, "frozen_skeleton", None, raising=False)
    state.conversation_history[:] = []
    llm_light._update_skeleton()
    return made


def test_a_new_file_reaches_the_model_through_the_chat_a_session_calls(session):
    # main.chat is the package's wrapper, which is where the watcher's update was lost.
    llm_light._sync_bindings()
    main.chat("one", use_index=False)
    session.create("brand_new.py")
    main.chat("two", use_index=False)
    assert "brand_new" in json.dumps(session.requests[-1])


def test_a_new_file_leaves_the_cached_skeleton_alone(session):
    first = session.ask("one")
    session.create("brand_new.py")
    second = session.ask("two")
    assert _skeleton(second) == _skeleton(first)
    assert HEADER in _question(second) and "brand_new.py" in _question(second)


def test_a_deleted_file_is_named(session):
    first = session.ask("one")
    session.delete("a.py")
    second = session.ask("two")
    assert _skeleton(second) == _skeleton(first)
    assert "a.py" in _question(second)


def test_an_edited_instruction_file_goes_as_its_changed_lines(session):
    first = session.ask("one")
    path = session.root / "CLAUDE.md"
    session.edit("CLAUDE.md", path.read_text(encoding="utf-8").replace("use tabs", "use spaces"))
    second = session.ask("two")
    assert _skeleton(second) == _skeleton(first)
    assert "+- use spaces" in _question(second) and "--- use tabs" not in _question(second)
    assert "-- use tabs" in _question(second)
    assert "rule number 3 " not in _question(second), "unchanged lines are in the skeleton already"


def test_every_later_turn_carries_the_changes_since_the_history_does_not(session):
    session.ask("one")
    session.create("brand_new.py")
    session.ask("two")
    third = session.ask("three")
    assert "brand_new.py" in _question(third)
    assert HEADER not in json.dumps(state.conversation_history)


def test_a_turn_with_no_change_sends_the_question_as_before(session):
    session.ask("one")
    assert _question(session.ask("two")) == "Question:\ntwo"


def test_a_change_taken_back_leaves_no_note(session):
    first = session.ask("one")
    session.create("brand_new.py")
    session.delete("brand_new.py")
    second = session.ask("two")
    assert _skeleton(second) == _skeleton(first)
    assert HEADER not in _question(second)


def test_the_first_turn_sends_the_skeleton_as_it_is_now(session):
    session.create("brand_new.py")
    first = session.ask("one")
    assert "brand_new" in _skeleton(first) and HEADER not in _question(first)


def test_a_new_conversation_starts_from_the_current_skeleton(session):
    session.ask("one")
    session.create("brand_new.py")
    state.conversation_history.clear()   # what /clear does
    after = session.ask("two")
    assert "brand_new" in _skeleton(after) and HEADER not in _question(after)


def test_an_expired_entry_is_written_with_the_current_skeleton(session, monkeypatch):
    # Nothing is left to protect, so the note would only add to the cost.
    session.ask("one")
    session.create("brand_new.py")
    later = time.time() + config.CACHE_LIFETIME_SECS + 1
    monkeypatch.setattr(llm.time, "time", lambda: later)
    after = session.ask("two")
    assert "brand_new" in _skeleton(after) and HEADER not in _question(after)


def test_a_change_too_large_for_a_note_rewrites_the_skeleton(session):
    session.ask("one")
    for i in range(60):
        (session.root / f"generated_file_with_a_long_name_{i}.py").write_text("x = 1\n", encoding="utf-8")
    session.create("last_one.py")
    second = session.ask("two")
    assert "last_one" in _skeleton(second) and HEADER not in _question(second)
    third = session.ask("three")   # and that one is kept from here
    assert _skeleton(third) == _skeleton(second) and HEADER not in _question(third)


def test_a_provider_without_a_prompt_cache_gets_the_current_skeleton(session, monkeypatch):
    real = claude.ClaudeProvider.capabilities
    monkeypatch.setattr(claude.ClaudeProvider, "capabilities", real - {llm.CACHING})
    session.ask("one")
    session.create("brand_new.py")
    second = session.ask("two")
    assert "brand_new" in _skeleton(second) and HEADER not in _question(second)


def test_the_warm_reads_the_entry_the_turns_use(session, monkeypatch):
    first = session.ask("one")
    session.create("brand_new.py")
    warmed = []
    client = MagicMock()
    client.messages.create = lambda **kw: warmed.append(kw) or MagicMock(usage=_usage())
    monkeypatch.setattr(claude, "client", client)
    monkeypatch.setattr(state, "session_model", llm.MODEL_SONNET)
    claude.PROVIDER.warm(quiet=True)
    assert warmed[0]["system"][1]["text"] == _skeleton(first)


def test_the_watcher_does_not_postpone_the_warm(session, monkeypatch):
    # The entry from before the change is still the one in use, so its hour runs on.
    session.ask("one")
    monkeypatch.setattr(state, "last_interaction", 123.0)
    session.create("brand_new.py")
    assert state.last_interaction == 123.0


def test_context_shows_what_the_next_turn_sends(session):
    session.ask("one")
    before = dict(doctor.context_rows())
    session.create("brand_new.py")
    after = dict(doctor.context_rows())
    assert after["Skeleton"] == before["Skeleton"]
    assert after["Project changes"] > 0 and "Project changes" not in before
