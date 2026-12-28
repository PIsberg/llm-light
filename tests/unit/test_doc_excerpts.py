"""Gemini and Codex get the excerpts of the docs a question is about, not of every doc (#180).

Off by default (DOC_EXCERPTS = 0): whether answers hold up needs a live run.
"""
import json
from pathlib import Path

import pytest

from llm_light import config, llm, providers, skeleton, state

DOCS = {
    "CLAUDE.md": "claude-body",
    "README.md": "readme-body",
    "docs/RELEASE.md": "Sign a release tag with the maintainer key. release-body",
    "docs/CACHE.md": "The cache keeps the skeleton for an hour. cache-body",
    "docs/ROUTER.md": "The router scores a question and picks an effort. router-body",
    "docs/STYLE.md": "Wrap lines at one hundred columns. style-body",
}


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name, body in DOCS.items():
        Path(name).parent.mkdir(exist_ok=True)
        Path(name).write_text(f"# Heading\n{body}", encoding="utf-8")
    for name in ("_skeleton_md_parts", "_skeleton_md_hashes", "_skeleton_md_stats"):
        monkeypatch.setattr(state, name, {})
    monkeypatch.setattr(state, "provider", providers.get("codex"))
    monkeypatch.setattr(config, "DOC_EXCERPTS", 1)
    skeleton._invalidate_path_cache()
    yield tmp_path
    skeleton._invalidate_path_cache()


def _bodies(text):
    return {body.split()[-1] for body in DOCS.values() if body.split()[-1] in text}


def test_the_skeleton_keeps_only_the_instructions_and_the_root_readme(project):
    built = skeleton.build_skeleton()
    assert _bodies(built) == {"claude-body", "readme-body"}
    assert "ROUTER" in built   # the tree still lists every doc


def test_the_question_brings_the_closest_docs(project, monkeypatch):
    skeleton.build_skeleton()
    assert _bodies(skeleton.doc_excerpts("How is a release signed?")) == {"release-body"}
    monkeypatch.setattr(config, "DOC_EXCERPTS", 2)
    assert _bodies(skeleton.doc_excerpts("Does the router look at the cache?")) == {"cache-body", "router-body"}


def test_an_excerpt_is_what_the_skeleton_would_have_held(project):
    skeleton.build_skeleton()
    path = str(Path("docs/RELEASE.md"))
    assert skeleton.doc_excerpts("How is a release signed?") == state._skeleton_md_parts[path]


def test_a_question_no_doc_shares_a_word_with_gets_them_all(project):
    # For example one in another language: nothing says which docs it needs.
    skeleton.build_skeleton()
    assert _bodies(skeleton.doc_excerpts("Wie funktioniert das?")) == {
        "release-body", "cache-body", "router-body", "style-body"}


def test_an_edited_doc_is_ranked_by_its_new_text(project):
    skeleton.build_skeleton()
    assert _bodies(skeleton.doc_excerpts("What about zebras?")) != {"style-body"}
    Path("docs/STYLE.md").write_text("# Heading\nAll about zebras. style-body", encoding="utf-8")
    skeleton._refresh_single_md(str(Path("docs/STYLE.md")), skeleton._tracked_md())
    assert _bodies(skeleton.doc_excerpts("What about zebras?")) == {"style-body"}


@pytest.mark.parametrize("limit", [0, 4, 9])
def test_off_or_with_few_docs_every_excerpt_stays_in_the_skeleton(project, monkeypatch, limit):
    monkeypatch.setattr(config, "DOC_EXCERPTS", limit)
    assert len(_bodies(skeleton.build_skeleton())) == len(DOCS)
    assert skeleton.doc_excerpts("How is a release signed?") == ""


def test_an_agent_that_can_open_docs_gets_none(project, monkeypatch):
    monkeypatch.setattr(state, "provider", providers.get("claude"))
    assert _bodies(skeleton.build_skeleton()) == {"claude-body", "readme-body"}
    assert skeleton.doc_excerpts("How is a release signed?") == ""


def test_it_is_off_by_default():
    import os
    import subprocess
    import sys
    env = {k: v for k, v in os.environ.items() if k != "LLM_LIGHT_DOC_EXCERPTS"}
    out = subprocess.run([sys.executable, "-c", "import llm_light.config as c; print(c.DOC_EXCERPTS)"],
                         env=env, capture_output=True, text=True, cwd=str(Path(__file__).resolve().parents[2]))
    assert out.stdout.strip() == "0", out.stderr


# --- through the turns ----------------------------------------------------------------

@pytest.fixture
def sent(project, monkeypatch):
    requests = []
    monkeypatch.setattr(type(state.provider), "complete",
                        lambda self, request: requests.append(request) or ("answer", None, False))
    monkeypatch.setattr(llm, "retrieve", lambda *a, **kw: ("", []))
    monkeypatch.setattr(state, "conversation_history", [])
    llm._apply_skeleton(skeleton.build_skeleton())
    return requests


def _last_question(request):
    content = request["messages"][-1]["content"]
    return content if isinstance(content, str) else "\n".join(b.get("text", "") for b in content)


def test_a_turn_sends_them_with_the_question(sent):
    assert llm.chat("How is a release signed?")
    assert _bodies(json.dumps(sent[0]["system"])) == {"claude-body", "readme-body"}
    assert _bodies(_last_question(sent[0])) == {"release-body"}
    # The next turn does not resend them from the history.
    assert "release-body" not in json.dumps(state.conversation_history)


def test_a_clarification_gets_the_docs_of_the_question_before_it(sent):
    llm.chat("How is a release signed?")
    llm.chat("why?")
    assert _bodies(_last_question(sent[1])) == {"release-body"}


def test_a_greeting_gets_none(sent):
    llm.chat("hello")
    assert _bodies(_last_question(sent[0])) == set()


def test_a_one_shot_question_sends_them(sent):
    assert llm._one_shot_turn("How is a release signed?", auto_apply=False, use_index=True)
    assert _bodies(_last_question(sent[0])) == {"release-body"}
