"""A tool does not repeat text the question already holds (#366).

Every round of an API-key turn resends the turn's messages, so a read_file of a file the
user attached with @path, or a fetch_chunk of a chunk retrieval sent in full, was paid for
twice on every later round. The tool compares the text itself, so a file edited since, an
attachment that was cut, or a chunk whose comments retrieval removed still comes in full.
"""

from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import pytest

import llm_light  # noqa: F401
import llm_light.state as state
from llm_light import commands, retrieval, tools
from llm_light.providers import claude

SOURCE = "\n".join(f"def function_number_{i}(x):\n    return x + {i}\n" for i in range(30))
USAGE = NS(input_tokens=1, output_tokens=1, cache_read_input_tokens=0, cache_creation_input_tokens=0)
IN_PROMPT = "already in this question"


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a.py").write_text(SOURCE, encoding="utf-8")
    return tmp_path


def _turn(prompt, calls, between=None):
    """Run the real tool loop and the real tools on a question `prompt`; return the
    content of each call's result."""
    replies = [("", {"message": NS(stop_reason="tool_use", usage=USAGE,
                                   content=[NS(type="tool_use", id=f"t{i}", name=n, input=inp)])})
               for i, (n, inp) in enumerate(calls)]
    replies.append(("done", {"message": NS(stop_reason="end_turn", content=[], usage=USAGE)}))
    sent = []

    def stream(client, view=None, **kwargs):
        sent.append(list(kwargs["messages"]))
        if between and len(sent) == 2:
            between()
        return replies[len(sent) - 1]

    with patch.object(claude, "stream_chat_response", side_effect=stream), \
         patch.object(claude, "ResponseView", MagicMock()):
        claude._api_tool_loop({"model": "m", "messages": prompt if isinstance(prompt, list) else [
            {"role": "user", "content": [{"type": "text", "text": prompt}]}]})
    return [b["content"] for m in sent[-1] if m["role"] == "user" and isinstance(m["content"], list)
            for b in m["content"] if b.get("type") == "tool_result"]


def _attached(*paths):
    context, attached, problems = commands.expand_mentions(" ".join(f"@{p}" for p in paths))
    assert not problems and len(attached) == len(paths)
    return f"Question:\nexplain\n\n{context}"


def test_reading_an_attached_file_returns_a_pointer(project):
    (result,) = _turn(_attached("a.py"), [("read_file", {"path": "a.py"})])
    assert IN_PROMPT in result and "a.py" in result
    assert "function_number_3" not in result


def test_a_range_of_an_attached_file_returns_a_pointer(project):
    (result,) = _turn(_attached("a.py"), [("read_file", {"path": "a.py", "start_line": 10, "end_line": 60})])
    assert IN_PROMPT in result and "10" in result and "60" in result


def test_windows_line_endings_do_not_matter(project):
    (project / "a.py").write_bytes(SOURCE.replace("\n", "\r\n").encode())
    (result,) = _turn(_attached("a.py"), [("read_file", {"path": "a.py"})])
    assert IN_PROMPT in result


def test_a_file_not_attached_is_read(project):
    (project / "b.py").write_text(SOURCE, encoding="utf-8")   # the same text under another name
    (result,) = _turn(_attached("a.py"), [("read_file", {"path": "b.py"})])
    assert "function_number_3" in result


def test_a_file_changed_since_it_was_attached_is_read(project):
    prompt = _attached("a.py")
    (project / "a.py").write_text(SOURCE.replace("x + 3", "x - 3"), encoding="utf-8")
    (result,) = _turn(prompt, [("read_file", {"path": "a.py"})])
    assert "x - 3" in result


def test_a_file_changed_during_the_turn_is_read(project):
    change = lambda: (project / "a.py").write_text(SOURCE.replace("x + 3", "x - 3"), encoding="utf-8")  # noqa: E731
    _, second = _turn(_attached("a.py"), [("grep", {"pattern": "nothing_here"}),
                                          ("read_file", {"path": "a.py"})], between=change)
    assert "x - 3" in second


def test_a_cut_attachment_is_read_beyond_the_cut(project, monkeypatch):
    monkeypatch.setattr(commands, "MENTION_MAX_CHARS", 300)
    (result,) = _turn(_attached("a.py"), [("read_file", {"path": "a.py"})])
    assert "function_number_29" in result


def test_a_short_read_is_returned_as_it_is(project):
    # The pointer would be as long as the text.
    (result,) = _turn(_attached("a.py"), [("read_file", {"path": "a.py", "start_line": 1, "end_line": 1})])
    assert "function_number_0" in result


def test_a_lint_retry_still_sees_the_attachment(project):
    messages = [{"role": "user", "content": [{"type": "text", "text": _attached("a.py")}]},
                {"role": "assistant", "content": "an edit"},
                {"role": "user", "content": [{"type": "text", "text": "[Error] fix it"}]}]
    (result,) = _turn(messages, [("read_file", {"path": "a.py"})])
    assert IN_PROMPT in result


def test_nothing_is_remembered_after_the_turn(project):
    _turn(_attached("a.py"), [("read_file", {"path": "a.py"})])
    output, _ = tools.run_tool("read_file", {"path": "a.py"})
    assert "function_number_3" in output


BODY = "def total(items):\n    result = 0\n" + "".join(
    f"    result += items[{i}] * {i}\n" for i in range(20)) + "    return result"


@pytest.fixture
def chunks(monkeypatch):
    sep = "\n    // ...\n"
    store = {"shop.py::total": {"text": f"// shop.py{sep}{BODY}"},
             "shop.py::noted": {"text": f"// shop.py{sep}# a comment retrieval removes\n"
                                        + BODY.replace("total", "noted")},
             "shop.py::main": {"text": f"// shop.py{sep}def main():\n    return total([1])"}}
    monkeypatch.setattr(state, "chunk_store", store)
    return store


def _retrieved(*ids):
    text = retrieval._render_retrieved_context([(i, 1.0) for i in ids], "high")
    return f"Retrieved Codebase Context:\n{text}\n\nQuestion:\nwhy"


def test_fetching_a_chunk_sent_in_full_returns_its_links_only(chunks):
    (result,) = _turn(_retrieved("shop.py::total"), [("fetch_chunk", {"ids": ["total"]})])
    assert IN_PROMPT in result and "result +=" not in result
    assert "## shop.py::total" in result and "Called by: shop.py::main" in result


def test_fetching_a_chunk_whose_comments_were_removed_returns_it(chunks):
    # An edit must quote the file's own text, comments included (#290).
    (result,) = _turn(_retrieved("shop.py::noted"), [("fetch_chunk", {"ids": ["noted"]})])
    assert "# a comment retrieval removes" in result


def test_fetching_a_chunk_the_question_only_lists_returns_it(chunks):
    (result,) = _turn("Retrieved Codebase Context:\nshop.py: total, main\n\nQuestion:\nwhy",
                      [("fetch_chunk", {"ids": ["total"]})])
    assert "result +=" in result
