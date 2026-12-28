"""A one-shot run caches the skeleton for 5 minutes, not an hour (#367).

A 1-hour cache write costs 2x input and a 5-minute one 1.25x. A -p run is one turn:
its tool rounds and lint retries follow within seconds, so the longer lifetime is
paid for and not used. An interactive session keeps the hour, and so does the warm
that shares its entry.
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-dummy-test-key")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import llm_light.state as state
from llm_light import llm
from llm_light.providers import claude


def _usage():
    return MagicMock(input_tokens=100, output_tokens=50,
                     cache_creation_input_tokens=0, cache_read_input_tokens=0)


@pytest.fixture
def sent(monkeypatch):
    """The requests a turn sends, as plain data, on the API-key path."""
    requests = []

    def fake_call(**kwargs):
        requests.append(json.loads(json.dumps(kwargs, default=str)))
        return "answer", _usage(), False

    monkeypatch.setattr(claude, "_make_streaming_api_call", fake_call)
    monkeypatch.setattr(llm, "AUTH_MODE", "API_KEY")
    monkeypatch.setattr(llm, "route_query", lambda q: (llm.MODEL_SONNET, "medium", 4_096))
    monkeypatch.setattr(llm, "retrieve", lambda *a, **k: ("", []))
    monkeypatch.setattr(llm, "print_stats", lambda *a, **k: None)
    monkeypatch.setattr(llm, "_print_reply", lambda *a, **k: None)
    monkeypatch.setattr(state, "skeleton_context", "SKELETON")
    monkeypatch.setattr(state, "conversation_history", [])
    monkeypatch.setattr(state, "turn_count", 0)
    return requests


def _cache_controls(request):
    blocks = list(request["system"])
    for message in request["messages"]:
        if isinstance(message["content"], list):
            blocks += message["content"]
    return [b["cache_control"] for b in blocks if "cache_control" in b]


def test_a_one_shot_turn_writes_no_one_hour_entry(sent):
    llm._one_shot_turn("what does it do", auto_apply=False, use_index=False)
    controls = _cache_controls(sent[0])
    assert controls, "the skeleton must still be cached: tool rounds and retries read it"
    assert all(c == {"type": "ephemeral"} for c in controls)


def test_a_one_shot_turn_still_caches_the_skeleton_block(sent):
    llm._one_shot_turn("what does it do", auto_apply=False, use_index=False)
    assert sent[0]["system"][1] == {"type": "text", "text": "SKELETON",
                                    "cache_control": {"type": "ephemeral"}}


def test_an_interactive_turn_keeps_the_one_hour_entry(sent):
    llm.chat("what does it do", use_index=False)
    assert sent[0]["system"][1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_the_text_is_the_same_so_only_the_lifetime_differs():
    one_shot = llm._build_system_blocks("SKELETON", ttl=None)
    session = llm._build_system_blocks("SKELETON")
    assert [b["text"] for b in one_shot] == [b["text"] for b in session]
