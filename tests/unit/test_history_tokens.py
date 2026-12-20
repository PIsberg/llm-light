"""History is compressed by size too, when that costs no cached prefix (#365).

Six turns of long replies can hold 25,000 tokens, resent on every turn, and only the
number of turns triggered compression. Where the history is cached, though, reading it
costs 0.05x to 0.1x input and compressing it rewrites what is left at 1.25x, so size
counts only when the next turn pays for the history in full anyway.
"""

import os
import sys
import time
from pathlib import Path

import pytest

os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-dummy-test-key")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import llm_light.state as state
from llm_light import config, llm
from llm_light.providers import claude
from llm_light.providers.base import CACHING

LONG = 3_000 * 4    # characters in a 3,000-token reply


def _turns(*reply_chars):
    out = []
    for i, size in enumerate(reply_chars):
        out += [{"role": "user", "content": f"question {i}"},
                {"role": "assistant", "content": f"reply {i} " + "x" * size}]
    return out


@pytest.fixture
def summaries(monkeypatch):
    """The messages each summary call was given."""
    calls = []
    monkeypatch.setattr(llm, "_summarize_turns", lambda messages: calls.append(list(messages)) or ("short", None))
    monkeypatch.setattr(llm, "AUTH_MODE", "API_KEY")
    monkeypatch.setattr(state, "conversation_history", [])
    monkeypatch.setattr(state, "last_interaction", time.time())
    return calls


@pytest.fixture
def no_cache(monkeypatch):
    """A provider like Gemini or Codex: the history goes as text on every turn."""
    monkeypatch.setattr(claude.ClaudeProvider, "capabilities",
                        claude.ClaudeProvider.capabilities - {CACHING})


def test_a_long_history_is_compressed_before_the_turn_cap(summaries, no_cache):
    state.conversation_history = _turns(LONG, LONG, LONG, LONG)
    llm._maybe_compress_history()
    assert len(summaries) == 1
    assert len(summaries[0]) == config.SUMMARIZE_BATCH * 2
    assert state.conversation_history[0]["content"].startswith("[Summary of earlier conversation]")
    assert state.conversation_history[-1]["content"].startswith("reply 3")


def test_a_short_history_is_left_alone(summaries, no_cache):
    state.conversation_history = _turns(400, 400, 400, 400)
    before = list(state.conversation_history)
    llm._maybe_compress_history()
    assert not summaries and state.conversation_history == before


def test_a_cached_history_is_left_alone(summaries):
    # The last turn was seconds ago: reading it is cheap, rewriting the rest is not.
    state.conversation_history = _turns(LONG, LONG, LONG, LONG)
    llm._maybe_compress_history()
    assert not summaries


def test_a_history_whose_cache_entry_expired_is_compressed(summaries):
    state.conversation_history = _turns(LONG, LONG, LONG, LONG)
    state.last_interaction = time.time() - config.HISTORY_CACHE_SECS - 1
    llm._maybe_compress_history()
    assert len(summaries) == 1


def test_a_resumed_cli_session_is_not_ended_for_size(summaries, monkeypatch):
    # It holds the files the agent read; ending it makes the agent read them again.
    monkeypatch.setattr(llm, "AUTH_MODE", "OAUTH")
    session = {"id": "s", "model": "m", "at": time.time(), "cost": 0.0}
    state.cli_session = session
    state.conversation_history = _turns(LONG, LONG, LONG, LONG)
    state.last_interaction = time.time() - config.HISTORY_CACHE_SECS - 1
    llm._maybe_compress_history()
    assert not summaries and state.cli_session is session


def test_a_subscription_turn_without_a_session_is_compressed(summaries, monkeypatch):
    # The flattened history is written again on every turn.
    monkeypatch.setattr(llm, "AUTH_MODE", "OAUTH")
    state.cli_session = None
    state.conversation_history = _turns(LONG, LONG, LONG, LONG)
    llm._maybe_compress_history()
    assert len(summaries) == 1


def test_the_newest_turn_is_never_summarised(summaries, no_cache):
    state.conversation_history = _turns(LONG * 2, LONG * 2)
    llm._maybe_compress_history()
    assert [m["content"][:10] for m in summaries[0]] == ["question 0", "reply 0 xx"]
    assert state.conversation_history[-1]["content"].startswith("reply 1")


def test_one_long_turn_is_left_alone(summaries, no_cache):
    state.conversation_history = _turns(LONG * 10)
    llm._maybe_compress_history()
    assert not summaries


def test_a_summary_is_not_summarised_again_for_a_long_newest_turn(summaries, no_cache):
    # Compressing the oldest turns would save nothing here, on every turn from now on.
    state.conversation_history = _turns(800, LONG * 10)
    llm._maybe_compress_history()
    assert not summaries


def test_zero_turns_the_limit_off(summaries, no_cache, monkeypatch):
    monkeypatch.setattr(config, "MAX_HISTORY_TOKENS", 0, raising=False)
    state.conversation_history = _turns(LONG, LONG, LONG, LONG)
    llm._maybe_compress_history()
    assert not summaries


def test_the_turn_cap_still_applies_to_a_cached_history(summaries):
    state.conversation_history = _turns(*[40] * (config.MAX_HISTORY_TURNS + 1))
    llm._maybe_compress_history()
    assert len(summaries) == 1


def test_a_failed_summary_keeps_the_history_and_the_rewind_points(summaries, no_cache, monkeypatch, capsys):
    def fail(messages):
        raise RuntimeError("no network")

    monkeypatch.setattr(llm, "_summarize_turns", fail)
    state.conversation_history = _turns(LONG, LONG, LONG, LONG)
    state.checkpoints.append({"question": "q", "history_len": 0, "head": None, "turn": 0})
    before = list(state.conversation_history)
    llm._maybe_compress_history()
    assert state.conversation_history == before and len(state.checkpoints) == 1
    assert "keeping it in full" in capsys.readouterr().out
