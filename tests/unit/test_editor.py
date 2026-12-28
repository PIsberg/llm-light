"""
Tests for llm_light.editor — parse_edit_blocks, _resolve_new_content, apply_edits.
Also tests for llm_light.ui — show_diff, _colorize_diff.
"""

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-dummy-test-key")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from llm_light.editor import parse_edit_blocks, apply_edits, _resolve_new_content
from llm_light.ui import show_diff, _colorize_diff


# ---------------------------------------------------------------------------
# parse_edit_blocks
# ---------------------------------------------------------------------------

class TestParseEditBlocks(unittest.TestCase):

    def test_search_replace_block(self):
        print("\n  ▶ TestParseEditBlocks.test_search_replace_block")
        text = '''Here is the change:
```python:src/main.py
<<<<<<< SEARCH
old text
=======
new text
>>>>>>> REPLACE
```
'''
        edits = parse_edit_blocks(text)
        self.assertEqual(len(edits), 1)
        self.assertEqual(edits[0]["type"], "edit")
        self.assertEqual(edits[0]["path"], "src/main.py")
        self.assertEqual(edits[0]["search"].strip(), "old text")
        self.assertEqual(edits[0]["replace"].strip(), "new text")

    def test_new_file_block(self):
        print("\n  ▶ TestParseEditBlocks.test_new_file_block")
        text = '''Here is the new file:
```python:src/utils.py
def util():
    pass
```
'''
        edits = parse_edit_blocks(text)
        self.assertEqual(len(edits), 1)
        self.assertEqual(edits[0]["type"], "new")
        self.assertEqual(edits[0]["path"], "src/utils.py")
        self.assertEqual(edits[0]["content"].strip(), "def util():\n    pass")

    def test_missing_tag_comment_path_not_treated_as_new_file(self):
        print("\n  ▶ TestParseEditBlocks.test_missing_tag_comment_path_not_treated_as_new_file")
        # A fenced block with no "path:" marker and no SEARCH/REPLACE is an
        # illustrative code example, not an edit — even if the first line
        # looks like a filename. New files require the explicit
        # "```lang:path" form.
        text = '''Here is the new file:
```python
# src/feature.py
def feature(): pass
```'''
        edits = parse_edit_blocks(text)
        self.assertEqual(len(edits), 0)

    def test_conversational_block_ignored(self):
        print("\n  ▶ TestParseEditBlocks.test_conversational_block_ignored")
        text = '''You can just call it like this:
```python
feature()
```'''
        edits = parse_edit_blocks(text)
        self.assertEqual(len(edits), 0)

    def test_absolute_path_normalized(self):
        print("\n  ▶ TestParseEditBlocks.test_absolute_path_normalized")
        text = '```python:/home/user/workspace/src/test.py\ndef feature(): pass\n```'
        edits = parse_edit_blocks(text)
        self.assertEqual(edits[0]["path"], "home/user/workspace/src/test.py")

    def test_multiple_edits_in_one_response(self):
        print("\n  ▶ TestParseEditBlocks.test_multiple_edits_in_one_response")
        text = '''
```python:a.py
<<<<<<< SEARCH
old_a
=======
new_a
>>>>>>> REPLACE
```

```python:b.py
<<<<<<< SEARCH
old_b
=======
new_b
>>>>>>> REPLACE
```
'''
        edits = parse_edit_blocks(text)
        self.assertEqual(len(edits), 2)
        paths = [e["path"] for e in edits]
        self.assertIn("a.py", paths)
        self.assertIn("b.py", paths)

    def test_relative_path_stripped(self):
        print("\n  ▶ TestParseEditBlocks.test_relative_path_stripped")
        text = '```python:./src/foo.py\ndef foo(): pass\n```'
        edits = parse_edit_blocks(text)
        self.assertEqual(edits[0]["path"], "src/foo.py")

    def test_c_style_comment_in_code_example_ignored(self):
        print("\n  ▶ TestParseEditBlocks.test_c_style_comment_in_code_example_ignored")
        # Quoted JS snippet — no "path:" marker, no SEARCH/REPLACE — is just an
        # example, not an edit.
        text = '```javascript\n// src/util.js\nfunction util() {}\n```'
        edits = parse_edit_blocks(text)
        self.assertEqual(len(edits), 0)

    def test_html_comment_in_code_example_ignored(self):
        print("\n  ▶ TestParseEditBlocks.test_html_comment_in_code_example_ignored")
        text = '```html\n<!-- index.html -->\n<h1>Hello</h1>\n```'
        edits = parse_edit_blocks(text)
        self.assertEqual(len(edits), 0)

    def test_book_style_example_response_ignored(self):
        print("\n  ▶ TestParseEditBlocks.test_book_style_example_response_ignored")
        # Regression: an answer that quotes code examples (like a Q&A over a
        # book of MCP examples) must not be parsed as file-creation edits.
        text = '''The book explains MCP. A typical server looks like:
```python
# server.py
from mcp import Server
server = Server()
```
And a client like:
```typescript
// client.ts
import { Client } from "mcp";
```
Both demonstrate the protocol.'''
        edits = parse_edit_blocks(text)
        self.assertEqual(edits, [])

    def test_go_new_file(self):
        print("\n  ▶ TestParseEditBlocks.test_go_new_file")
        text = '```go:cmd/main.go\npackage main\n\nfunc main() {}\n```'
        edits = parse_edit_blocks(text)
        self.assertEqual(len(edits), 1)
        self.assertEqual(edits[0]["type"], "new")
        self.assertEqual(edits[0]["path"], "cmd/main.go")

    def test_no_path_snippet_ignored(self):
        print("\n  ▶ TestParseEditBlocks.test_no_path_snippet_ignored")
        text = '```\nsome random snippet\n```'
        edits = parse_edit_blocks(text)
        self.assertEqual(len(edits), 0)


# ---------------------------------------------------------------------------
# _resolve_new_content
# ---------------------------------------------------------------------------

class TestResolveNewContent(unittest.TestCase):

    def setUp(self):
        self.original_code = "def foo():\n    try:\n        a = 1\n        b = 2\n    except:\n        pass\n"
        Path("dummy.py").write_text(self.original_code, encoding="utf-8")

    def tearDown(self):
        Path("dummy.py").unlink(missing_ok=True)

    def test_resolve_exact(self):
        print("\n  ▶ TestResolveNewContent.test_resolve_exact")
        search = "        a = 1\n        b = 2"
        replace = "        a = 3\n        b = 4"
        _, result = _resolve_new_content({"path": "dummy.py", "type": "edit", "search": search, "replace": replace})
        self.assertIn("a = 3", result)

    def test_resolve_fuzzy_indentation(self):
        print("\n  ▶ TestResolveNewContent.test_resolve_fuzzy_indentation")
        search = "a = 1\nb = 2\n"
        replace = "a = 5\nb = 5\n"
        _, result = _resolve_new_content({"path": "dummy.py", "type": "edit", "search": search, "replace": replace})
        self.assertIn("        a = 5", result)
        self.assertIn("        b = 5", result)

    def test_resolve_typo_in_search_is_an_error(self):
        print("\n  ▶ TestResolveNewContent.test_resolve_typo_in_search_is_an_error")
        # A SEARCH that is not in the file is not guessed at (#261); the error
        # quotes the nearest lines for the retry.
        search = "    try:\n        a = 1, b = 2"
        replace = "    try:\n        a = 9\n        b = 9"
        with self.assertRaises(ValueError) as ctx:
            _resolve_new_content({"path": "dummy.py", "type": "edit", "search": search, "replace": replace})
        self.assertIn("        a = 1", str(ctx.exception))
        self.assertEqual(Path("dummy.py").read_text(encoding="utf-8"), self.original_code)

    def test_new_file_no_existing(self):
        print("\n  ▶ TestResolveNewContent.test_new_file_no_existing")
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.getcwd()
            os.chdir(tmpdir)
            try:
                edit = {"type": "new", "path": "brand_new.py", "content": "x = 1\n"}
                old, new = _resolve_new_content(edit)
                self.assertEqual(old, "")
                self.assertEqual(new, "x = 1\n")
            finally:
                os.chdir(orig)

    def test_new_file_overwrites_existing(self):
        print("\n  ▶ TestResolveNewContent.test_new_file_overwrites_existing")
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.getcwd()
            os.chdir(tmpdir)
            try:
                Path("existing.py").write_bytes(b"old content\n")
                edit = {"type": "new", "path": "existing.py", "content": "new content\n"}
                old, new = _resolve_new_content(edit)
                self.assertEqual(old, "old content\n")
                self.assertEqual(new, "new content\n")
            finally:
                os.chdir(orig)

    def test_edit_missing_file_raises(self):
        print("\n  ▶ TestResolveNewContent.test_edit_missing_file_raises")
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.getcwd()
            os.chdir(tmpdir)
            try:
                edit = {"type": "edit", "path": "ghost.py", "search": "x", "replace": "y"}
                with self.assertRaises(FileNotFoundError):
                    _resolve_new_content(edit)
            finally:
                os.chdir(orig)

    def test_edit_search_not_found_raises(self):
        print("\n  ▶ TestResolveNewContent.test_edit_search_not_found_raises")
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.getcwd()
            os.chdir(tmpdir)
            try:
                Path("real.py").write_text("def foo(): pass\n", encoding="utf-8")
                edit = {"type": "edit", "path": "real.py", "search": "DEFINITELY_NOT_IN_FILE", "replace": "y"}
                with self.assertRaises(ValueError):
                    _resolve_new_content(edit)
            finally:
                os.chdir(orig)

    def test_windows_line_endings(self):
        print("\n  ▶ TestResolveNewContent.test_windows_line_endings")
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.getcwd()
            os.chdir(tmpdir)
            try:
                Path("win.py").write_bytes(b"def foo():\r\n    x = 1\r\n    return x\r\n")
                edit = {"type": "edit", "path": "win.py", "search": "x = 1\n    return x", "replace": "x = 99\n    return x"}
                old, new = _resolve_new_content(edit)
                self.assertIn("99", new)
            finally:
                os.chdir(orig)

    def test_traversal_escape_rejected(self):
        print("\n  ▶ TestResolveNewContent.test_traversal_escape_rejected")
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.getcwd()
            # Nest a subdir so '..' has room to escape the project root.
            root = Path(tmpdir) / "project"
            root.mkdir()
            os.chdir(root)
            try:
                edit = {"type": "new", "path": "../escape.txt", "content": "pwned"}
                with self.assertRaises(ValueError):
                    _resolve_new_content(edit)
                self.assertFalse((Path(tmpdir) / "escape.txt").exists())
            finally:
                os.chdir(orig)

    def test_absolute_path_rejected(self):
        print("\n  ▶ TestResolveNewContent.test_absolute_path_rejected")
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.getcwd()
            os.chdir(tmpdir)
            try:
                # An absolute path outside cwd must be refused regardless of OS.
                outside = Path(tempfile.gettempdir()).resolve() / "cl_abs_escape.txt"
                edit = {"type": "new", "path": str(outside), "content": "pwned"}
                with self.assertRaises(ValueError):
                    _resolve_new_content(edit)
            finally:
                os.chdir(orig)

    def test_nested_relative_path_allowed(self):
        print("\n  ▶ TestResolveNewContent.test_nested_relative_path_allowed")
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.getcwd()
            os.chdir(tmpdir)
            try:
                edit = {"type": "new", "path": "pkg/sub/mod.py", "content": "ok"}
                old, new = _resolve_new_content(edit)
                self.assertEqual(new, "ok")
            finally:
                os.chdir(orig)


# ---------------------------------------------------------------------------
# apply_edits (check_only mode)
# ---------------------------------------------------------------------------

class TestApplyEditsCheckOnly(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.orig = os.getcwd()
        os.chdir(self.tmpdir)

    def tearDown(self):
        os.chdir(self.orig)
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_empty_edits_returns_empty_list(self):
        print("\n  ▶ TestApplyEditsCheckOnly.test_empty_edits_returns_empty_list")
        result = apply_edits([], check_only=True)
        self.assertEqual(result, [])

    def test_valid_python_no_errors(self):
        print("\n  ▶ TestApplyEditsCheckOnly.test_valid_python_no_errors")
        Path("foo.py").write_text("x = 1\n", encoding="utf-8")
        edits = [{"type": "edit", "path": "foo.py", "search": "x = 1", "replace": "x = 2"}]
        errs = apply_edits(edits, check_only=True)
        self.assertEqual(errs, [])

    def test_invalid_python_returns_error(self):
        print("\n  ▶ TestApplyEditsCheckOnly.test_invalid_python_returns_error")
        Path("bar.py").write_text("y = 1\n", encoding="utf-8")
        edits = [{"type": "edit", "path": "bar.py", "search": "y = 1", "replace": "y = (unclosed"}]
        errs = apply_edits(edits, check_only=True)
        self.assertEqual(len(errs), 1)
        self.assertIn("SyntaxError", errs[0])

    def test_new_file_type_no_error(self):
        print("\n  ▶ TestApplyEditsCheckOnly.test_new_file_type_no_error")
        edits = [{"type": "new", "path": "new_file.py", "content": "z = 42\n"}]
        errs = apply_edits(edits, check_only=True)
        self.assertEqual(errs, [])

    def test_missing_file_returns_error(self):
        print("\n  ▶ TestApplyEditsCheckOnly.test_missing_file_returns_error")
        edits = [{"type": "edit", "path": "missing.py", "search": "x", "replace": "y"}]
        errs = apply_edits(edits, check_only=True)
        self.assertEqual(len(errs), 1)
        self.assertIn("missing.py", errs[0])

    def test_syntax_error_check_only(self):
        print("\n  ▶ TestApplyEditsCheckOnly.test_syntax_error_check_only")
        Path("dummy.py").write_text("def foo():\n    try:\n        a = 1\n        b = 2\n    except:\n        pass\n", encoding="utf-8")
        search = "        a = 1\n        b = 2"
        replace = "        a = 3\n        print('missing parenthesis"
        errs = apply_edits([{"path": "dummy.py", "type": "edit", "search": search, "replace": replace}], check_only=True)
        self.assertEqual(len(errs), 1)
        self.assertIn("SyntaxError", errs[0])
        self.assertIn("dummy.py", errs[0])


# ---------------------------------------------------------------------------
# apply_edits (write mode)
# ---------------------------------------------------------------------------

class TestApplyEditsWrite(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.orig = os.getcwd()
        os.chdir(self.tmpdir)

    def tearDown(self):
        os.chdir(self.orig)
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _patch_stdout(self):
        buf = io.StringIO()
        return patch("sys.stdout", buf), buf

    def test_writes_new_file_in_noninteractive(self):
        print("\n  ▶ TestApplyEditsWrite.test_writes_new_file_in_noninteractive")
        edits = [{"type": "new", "path": "output.py", "content": "x = 99\n"}]
        p_stdout, buf = self._patch_stdout()
        with patch("sys.stdin") as mock_stdin, p_stdout:
            mock_stdin.isatty.return_value = False
            apply_edits(edits, check_only=False)
        self.assertTrue(Path("output.py").exists())
        self.assertIn("99", Path("output.py").read_text(encoding="utf-8"))

    def test_user_declines_edit(self):
        print("\n  ▶ TestApplyEditsWrite.test_user_declines_edit")
        Path("existing.py").write_text("x = 1\n", encoding="utf-8")
        edits = [{"type": "edit", "path": "existing.py", "search": "x = 1", "replace": "x = 2"}]
        p_stdout, buf = self._patch_stdout()
        with patch("sys.stdin") as mock_stdin, \
             patch("builtins.input", return_value="n"), p_stdout:
            mock_stdin.isatty.return_value = True
            apply_edits(edits, check_only=False)
        content = Path("existing.py").read_text(encoding="utf-8")
        self.assertIn("x = 1", content)

    def test_user_accepts_edit(self):
        print("\n  ▶ TestApplyEditsWrite.test_user_accepts_edit")
        Path("mod.py").write_text("x = 1\n", encoding="utf-8")
        edits = [{"type": "edit", "path": "mod.py", "search": "x = 1", "replace": "x = 99"}]
        p_stdout, buf = self._patch_stdout()
        with patch("sys.stdin") as mock_stdin, \
             patch("builtins.input", return_value="y"), p_stdout:
            mock_stdin.isatty.return_value = True
            apply_edits(edits, check_only=False)
        content = Path("mod.py").read_text(encoding="utf-8")
        self.assertIn("99", content)

    def test_empty_edits_prints_message(self):
        print("\n  ▶ TestApplyEditsWrite.test_empty_edits_prints_message")
        captured = io.StringIO()
        with patch("sys.stdout", captured):
            apply_edits([], check_only=False)
        self.assertIn("No file blocks found", captured.getvalue())

    def test_dont_ask_again_holds_for_the_session(self):
        print("\n  ▶ TestApplyEditsWrite.test_dont_ask_again_holds_for_the_session")
        import llm_light.state as st
        st.auto_approve_edits = False
        try:
            Path("a.py").write_text("x = 1\n", encoding="utf-8")
            Path("b.py").write_text("y = 1\n", encoding="utf-8")
            with patch("sys.stdin") as mock_stdin, \
                 patch("llm_light.editor.choose", return_value="always") as ask, \
                 patch("sys.stdout", io.StringIO()):
                mock_stdin.isatty.return_value = True
                apply_edits([{"type": "edit", "path": "a.py", "search": "x = 1", "replace": "x = 2"}],
                            check_only=False)
                apply_edits([{"type": "edit", "path": "b.py", "search": "y = 1", "replace": "y = 2"}],
                            check_only=False)
            self.assertEqual(ask.call_count, 1)
            self.assertIn("x = 2", Path("a.py").read_text(encoding="utf-8"))
            self.assertIn("y = 2", Path("b.py").read_text(encoding="utf-8"))
        finally:
            st.auto_approve_edits = False

    def test_cancelled_menu_applies_nothing(self):
        print("\n  ▶ TestApplyEditsWrite.test_cancelled_menu_applies_nothing")
        Path("c.py").write_text("x = 1\n", encoding="utf-8")
        with patch("sys.stdin") as mock_stdin, \
             patch("llm_light.editor.choose", return_value=None), \
             patch("sys.stdout", io.StringIO()):
            mock_stdin.isatty.return_value = True
            apply_edits([{"type": "edit", "path": "c.py", "search": "x = 1", "replace": "x = 2"}],
                        check_only=False)
        self.assertIn("x = 1", Path("c.py").read_text(encoding="utf-8"))

    def test_file_saved_while_the_question_was_open_is_not_overwritten(self):
        print("\n  ▶ TestApplyEditsWrite.test_file_saved_while_the_question_was_open_is_not_overwritten")
        Path("d.py").write_bytes(b"x = 1\n")

        def answer(*_args, **_kwargs):
            Path("d.py").write_bytes(b"x = 1\nmine = True\n")   # saved in the editor meanwhile
            return "yes"

        out = io.StringIO()
        with patch("sys.stdin") as mock_stdin, patch("llm_light.editor.choose", side_effect=answer), \
             patch("sys.stdout", out):
            mock_stdin.isatty.return_value = True
            apply_edits([{"type": "edit", "path": "d.py", "search": "x = 1", "replace": "x = 2"}],
                        check_only=False)
        self.assertEqual(Path("d.py").read_bytes(), b"x = 1\nmine = True\n")
        self.assertIn("changed on disk", out.getvalue())

    def test_keyboard_interrupt_cancels(self):
        print("\n  ▶ TestApplyEditsWrite.test_keyboard_interrupt_cancels")
        Path("foo.py").write_text("x = 1\n", encoding="utf-8")
        edits = [{"type": "edit", "path": "foo.py", "search": "x = 1", "replace": "x = 2"}]
        with patch("sys.stdin") as mock_stdin, \
             patch("builtins.input", side_effect=KeyboardInterrupt), \
             patch("sys.stdout", io.StringIO()):
            mock_stdin.isatty.return_value = True
            apply_edits(edits, check_only=False)
        content = Path("foo.py").read_text(encoding="utf-8")
        self.assertIn("x = 1", content)


# ---------------------------------------------------------------------------
# apply_edits: several SEARCH/REPLACE blocks for one file (#260)
# ---------------------------------------------------------------------------

class TestSeveralBlocksOneFile(unittest.TestCase):
    """The system prompt asks for one block per change, even within a file.

    Each block must apply to the result of the block before it, and the file
    is shown, checked, written and committed once.
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.orig = os.getcwd()
        os.chdir(self.tmpdir)
        Path("a.py").write_text("def one():\n    return 1\n\n\ndef two():\n    return 2\n",
                                encoding="utf-8")

    def tearDown(self):
        os.chdir(self.orig)
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _two_blocks(self):
        fence = "```"
        reply = (f"{fence}python:a.py\n<<<<<<< SEARCH\n    return 1\n=======\n    return 100\n"
                 f">>>>>>> REPLACE\n{fence}\n\n"
                 f"{fence}python:a.py\n<<<<<<< SEARCH\n    return 2\n=======\n    return 200\n"
                 f">>>>>>> REPLACE\n{fence}\n\nChanged both.\n")
        return parse_edit_blocks(reply)

    def test_both_blocks_land_and_commit_once(self):
        print("\n  ▶ TestSeveralBlocksOneFile.test_both_blocks_land_and_commit_once")
        edits = self._two_blocks()
        self.assertEqual(len(edits), 2)
        with patch("sys.stdout", io.StringIO()), \
             patch("llm_light.editor.git_manager.is_git_repo", return_value=True), \
             patch("llm_light.editor.git_manager.auto_commit", return_value=False) as commit:
            apply_edits(edits, explanation="Changed both.", auto_apply=True)
        self.assertEqual(Path("a.py").read_text(encoding="utf-8"),
                         "def one():\n    return 100\n\n\ndef two():\n    return 200\n")
        commit.assert_called_once()
        self.assertEqual(commit.call_args.args[0], ["a.py"])

    def test_one_diff_per_file(self):
        print("\n  ▶ TestSeveralBlocksOneFile.test_one_diff_per_file")
        with patch("sys.stdout", io.StringIO()), \
             patch("llm_light.editor.show_diff") as diff, \
             patch("llm_light.editor.git_manager.is_git_repo", return_value=False):
            apply_edits(self._two_blocks(), auto_apply=True)
        diff.assert_called_once()
        self.assertIn("return 100", diff.call_args.args[1])
        self.assertIn("return 200", diff.call_args.args[1])

    def test_syntax_check_sees_the_combined_result(self):
        print("\n  ▶ TestSeveralBlocksOneFile.test_syntax_check_sees_the_combined_result")
        # Each block alone leaves a bracket open or closes one that is not
        # open; together they are valid Python.
        Path("c.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
        edits = [
            {"type": "edit", "path": "c.py", "search": "x = 1\n", "replace": "x = (1\n"},
            {"type": "edit", "path": "c.py", "search": "y = 2\n", "replace": "    + 2)\n"},
        ]
        errs = apply_edits(edits, check_only=True)
        self.assertEqual(errs, [], errs)

    def test_later_block_searches_the_earlier_result(self):
        print("\n  ▶ TestSeveralBlocksOneFile.test_later_block_searches_the_earlier_result")
        # The second block edits a line only the first block wrote.
        edits = [
            {"type": "edit", "path": "a.py", "search": "    return 1\n",
             "replace": "    value = compute_the_first_value()\n    return value\n"},
            {"type": "edit", "path": "a.py", "search": "    value = compute_the_first_value()\n",
             "replace": "    value = 41 + 1\n"},
        ]
        self.assertEqual(apply_edits(edits, check_only=True), [])
        with patch("sys.stdout", io.StringIO()), \
             patch("llm_light.editor.git_manager.is_git_repo", return_value=False):
            apply_edits(edits, auto_apply=True)
        text = Path("a.py").read_text(encoding="utf-8")
        self.assertIn("    value = 41 + 1\n    return value\n", text)
        self.assertIn("    return 2\n", text)

    def test_new_file_then_edit_of_it(self):
        print("\n  ▶ TestSeveralBlocksOneFile.test_new_file_then_edit_of_it")
        edits = [
            {"type": "new", "path": "b.py", "content": "x = 1\ny = 2\n"},
            {"type": "edit", "path": "b.py", "search": "y = 2\n", "replace": "y = 3\n"},
        ]
        self.assertEqual(apply_edits(edits, check_only=True), [])
        with patch("sys.stdout", io.StringIO()), \
             patch("llm_light.editor.git_manager.is_git_repo", return_value=False):
            apply_edits(edits, auto_apply=True)
        self.assertEqual(Path("b.py").read_text(encoding="utf-8"), "x = 1\ny = 3\n")


# ---------------------------------------------------------------------------
# _resolve_new_content: a SEARCH that matches nothing is an error (#261)
# ---------------------------------------------------------------------------

class TestSearchThatMatchesNothing(unittest.TestCase):
    """A SEARCH must match exactly, or line by line up to indentation and comments.

    Anything looser guessed: it replaced a different function, or pasted the
    whole REPLACE over a shorter window. Now it fails, and the error names the
    nearest text so the retry can quote it.
    """

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.orig = os.getcwd()
        os.chdir(self.tmpdir)

    def tearDown(self):
        os.chdir(self.orig)
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_search_for_missing_function_does_not_replace_another(self):
        print("\n  ▶ TestSearchThatMatchesNothing.test_search_for_missing_function_does_not_replace_another")
        Path("svc.py").write_text(
            "def get_user(id):\n    return db.users.get(id)\n\n\n"
            "def get_order(id):\n    return db.orders.get(id)\n", encoding="utf-8")
        edit = {"type": "edit", "path": "svc.py",
                "search": "def get_item(id):\n    return db.items.get(id)\n",
                "replace": "def get_item(id):\n    return cache.items.get(id)\n"}
        with self.assertRaises(ValueError) as ctx:
            _resolve_new_content(edit)
        msg = str(ctx.exception)
        self.assertIn("svc.py", msg)
        self.assertIn("lines 1-2", msg)
        self.assertIn("def get_user(id):", msg)

    def test_comments_the_search_left_out_are_kept(self):
        print("\n  ▶ TestSearchThatMatchesNothing.test_comments_the_search_left_out_are_kept")
        # The whole REPLACE used to go over a window that held the comments, and
        # then this was an error; now the change lands and the comments stay (#290).
        Path("calc.py").write_text(
            "def total(items):\n"
            "    # Skip refunded items: finance counts them separately (TICKET-812)\n"
            "    kept = [i for i in items if not i.refunded]\n"
            "    return sum(i.price for i in kept)  # cents, not dollars\n", encoding="utf-8")
        edit = {"type": "edit", "path": "calc.py",
                "search": "def total(items):\n    kept = [i for i in items if not i.refunded]\n"
                          "    return sum(i.price for i in kept)\n",
                "replace": "def total(items):\n    kept = [i for i in items if not i.refunded]\n"
                           "    return sum(i.price * i.qty for i in kept)\n"}
        self.assertEqual(
            _resolve_new_content(edit)[1].replace("\r\n", "\n"),
            "def total(items):\n"
            "    # Skip refunded items: finance counts them separately (TICKET-812)\n"
            "    kept = [i for i in items if not i.refunded]\n"
            "    return sum(i.price * i.qty for i in kept)  # cents, not dollars\n")

    def test_check_only_reports_it_for_the_retry(self):
        print("\n  ▶ TestSearchThatMatchesNothing.test_check_only_reports_it_for_the_retry")
        Path("svc.py").write_text("def get_user(id):\n    return db.users.get(id)\n", encoding="utf-8")
        errs = apply_edits([{"type": "edit", "path": "svc.py",
                             "search": "def get_item(id):\n    return db.items.get(id)\n",
                             "replace": "def get_item(id):\n    return 1\n"}], check_only=True)
        self.assertEqual(len(errs), 1)
        self.assertIn("get_user", errs[0])

    def test_hidden_file_gets_no_excerpt(self):
        print("\n  ▶ TestSearchThatMatchesNothing.test_hidden_file_gets_no_excerpt")
        # The excerpt goes to the model. A file the index skips (a dotfile,
        # anything under a hidden directory) is not quoted, or a SEARCH aimed
        # at .env would read it.
        Path(".env").write_text("API_KEY=sk-live-0123456789\nDEBUG=1\n", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            _resolve_new_content({"type": "edit", "path": ".env",
                                  "search": "API_KEY = sk-live\n", "replace": "API_KEY=x\n"})
        self.assertNotIn("0123456789", str(ctx.exception))
        self.assertIn(".env", str(ctx.exception))

    def test_indentation_only_difference_still_matches(self):
        print("\n  ▶ TestSearchThatMatchesNothing.test_indentation_only_difference_still_matches")
        Path("m.py").write_bytes(b"class A:\n    def f(self):\n        return 1\n")
        _, new = _resolve_new_content({"type": "edit", "path": "m.py",
                                       "search": "def f(self):\n    return 1\n",
                                       "replace": "def f(self):\n    return 2\n"})
        self.assertEqual(new, "class A:\n    def f(self):\n        return 2\n")


# ---------------------------------------------------------------------------
# apply_edits: bytes the edit did not name stay as they were (#265)
# ---------------------------------------------------------------------------

class TestEditKeepsOtherBytes(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.orig = os.getcwd()
        os.chdir(self.tmpdir)

    def tearDown(self):
        os.chdir(self.orig)
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _apply(self, path, search, replace):
        edits = [{"type": "edit", "path": path, "search": search, "replace": replace}]
        self.assertEqual(apply_edits(edits, check_only=True), [])
        with patch("sys.stdout", io.StringIO()), \
             patch("llm_light.editor.git_manager.is_git_repo", return_value=False):
            apply_edits(edits, auto_apply=True)
        return Path(path).read_bytes()

    def test_lf_file_stays_lf(self):
        print("\n  ▶ TestEditKeepsOtherBytes.test_lf_file_stays_lf")
        Path("a.py").write_bytes(b"a = 1\nb = 2\nc = 3\n")
        self.assertEqual(self._apply("a.py", "a = 1\n", "a = 9\n"), b"a = 9\nb = 2\nc = 3\n")

    def test_crlf_file_stays_crlf(self):
        print("\n  ▶ TestEditKeepsOtherBytes.test_crlf_file_stays_crlf")
        Path("a.py").write_bytes(b"a = 1\r\nb = 2\r\nc = 3\r\n")
        # The model writes LF; the file keeps its CRLF.
        self.assertEqual(self._apply("a.py", "a = 1\nb = 2\n", "a = 9\nb = 2\n"),
                         b"a = 9\r\nb = 2\r\nc = 3\r\n")

    def test_byte_that_is_not_utf8_survives(self):
        print("\n  ▶ TestEditKeepsOtherBytes.test_byte_that_is_not_utf8_survives")
        Path("a.py").write_bytes(b"# caf\xe9 owner\nx = 1\n")
        self.assertEqual(self._apply("a.py", "x = 1\n", "x = 2\n"), b"# caf\xe9 owner\nx = 2\n")


# ---------------------------------------------------------------------------
# parse_edit_blocks: where a block ends, and what it holds
# ---------------------------------------------------------------------------

F3, F4 = "```", "````"


def _sr(path, search, replace, fence=F3, lang="python"):
    return f"{fence}{lang}:{path}\n<<<<<<< SEARCH\n{search}=======\n{replace}>>>>>>> REPLACE\n{fence}\n"


class TestBlockBoundaries(unittest.TestCase):
    """A block used to end at the first triple backtick inside it, so an edit of
    a README with a code example became a new file of a few bytes, and was
    committed over the README."""

    def test_search_replace_with_a_code_fence_inside(self):
        print("\n  ▶ TestBlockBoundaries.test_search_replace_with_a_code_fence_inside")
        search = f"# Install\n\n{F3}bash\npip install foo\n{F3}\n"
        replace = f"# Install\n\n{F3}bash\npipx install foo\n{F3}\n"
        edits = parse_edit_blocks("Here:\n" + _sr("README.md", search, replace, lang="markdown") + "\nDone.\n")
        self.assertEqual(edits, [{"type": "edit", "path": "README.md",
                                  "search": search, "replace": replace}])

    def test_new_file_with_a_tagged_code_fence_inside(self):
        print("\n  ▶ TestBlockBoundaries.test_new_file_with_a_tagged_code_fence_inside")
        body = f"# Guide\n\n{F3}bash\nmake\n{F3}\n\nThen read on.\n"
        edits = parse_edit_blocks(f"{F3}markdown:docs/guide.md\n{body}{F3}\n\nAdded a guide.\n")
        self.assertEqual(edits, [{"type": "new", "path": "docs/guide.md", "content": body}])

    def test_new_file_in_a_longer_fence_holds_any_code_block(self):
        print("\n  ▶ TestBlockBoundaries.test_new_file_in_a_longer_fence_holds_any_code_block")
        body = f"# Guide\n\n{F3}\nmake\n{F3}\n\nThen read on.\n"
        edits = parse_edit_blocks(f"{F4}markdown:docs/guide.md\n{body}{F4}\n\nAdded a guide.\n")
        self.assertEqual(edits, [{"type": "new", "path": "docs/guide.md", "content": body}])

    def test_new_markdown_file_with_an_unclear_end_is_an_error(self):
        print("\n  ▶ TestBlockBoundaries.test_new_markdown_file_with_an_unclear_end_is_an_error")
        # The first bare fence may close the file or open a code block in it.
        # Guessing the first cuts the file off; the retry can say which.
        edits = parse_edit_blocks(f"{F3}markdown:docs/guide.md\n# Guide\n\n{F3}\nmake\n{F3}\n\nMore.\n{F3}\n")
        self.assertEqual([e["type"] for e in edits], ["malformed"])
        self.assertIn("four backticks", edits[0]["error"])

    def test_indented_fences_in_a_docstring_do_not_end_a_python_file(self):
        print("\n  ▶ TestBlockBoundaries.test_indented_fences_in_a_docstring_do_not_end_a_python_file")
        body = f'def f():\n    """Call it:\n\n    {F3}\n    f()\n    {F3}\n    """\n    return 1\n'
        edits = parse_edit_blocks(f"{F3}python:a.py\n{body}{F3}\n")
        self.assertEqual(edits, [{"type": "new", "path": "a.py", "content": body}])

    def test_a_quoted_edit_in_a_longer_fence_is_not_an_edit(self):
        print("\n  ▶ TestBlockBoundaries.test_a_quoted_edit_in_a_longer_fence_is_not_an_edit")
        self.assertEqual(parse_edit_blocks(f"The format:\n{F4}\n{_sr('a.py', 'x\n', 'y\n')}{F4}\n"), [])

    def test_an_edit_after_a_code_example_is_found(self):
        print("\n  ▶ TestBlockBoundaries.test_an_edit_after_a_code_example_is_found")
        text = (f"{F3}markdown\n# T\n{F3}bash\nmake\n{F3}\n{F3}\n\n"
                + _sr("a.py", "x = 1\n", "x = 2\n") + f"\n{F3}\nunclosed example\n")
        self.assertEqual([e["path"] for e in parse_edit_blocks(text)], ["a.py"])

    def test_divider_like_line_in_search(self):
        print("\n  ▶ TestBlockBoundaries.test_divider_like_line_in_search")
        search = "# ==========\n# Section\n# ==========\nx = 1\n"
        replace = search.replace("x = 1", "x = 2")
        edits = parse_edit_blocks(_sr("a.toml", search, replace, lang="toml"))
        self.assertEqual((edits[0]["search"], edits[0]["replace"]), (search, replace))

    def test_several_changes_in_one_fence(self):
        print("\n  ▶ TestBlockBoundaries.test_several_changes_in_one_fence")
        text = (f"{F3}python:a.py\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n\n"
                f"<<<<<<< SEARCH\ny = 1\n=======\ny = 2\n>>>>>>> REPLACE\n{F3}\n")
        self.assertEqual([(e["search"], e["replace"]) for e in parse_edit_blocks(text)],
                         [("x = 1\n", "x = 2\n"), ("y = 1\n", "y = 2\n")])

    def test_block_inside_a_list_item_is_dedented(self):
        print("\n  ▶ TestBlockBoundaries.test_block_inside_a_list_item_is_dedented")
        text = "1. Change it:\n\n" + "".join(
            "   " + line + "\n" for line in _sr("a.py", "def f():\n    return 1\n", "def f():\n    return 2\n").splitlines())
        edits = parse_edit_blocks(text)
        self.assertEqual((edits[0]["search"], edits[0]["replace"]),
                         ("def f():\n    return 1\n", "def f():\n    return 2\n"))

    def test_csharp_tag_is_an_edit(self):
        print("\n  ▶ TestBlockBoundaries.test_csharp_tag_is_an_edit")
        edits = parse_edit_blocks(f"{F3}c#:src/A.cs\nclass A {{}}\n{F3}\n")
        self.assertEqual([e["path"] for e in edits], ["src/A.cs"])

    def test_crlf_reply(self):
        print("\n  ▶ TestBlockBoundaries.test_crlf_reply")
        edits = parse_edit_blocks(_sr("a.py", "x = 1\n", "x = 2\n").replace("\n", "\r\n"))
        self.assertEqual([(e["search"], e["replace"]) for e in edits], [("x = 1\n", "x = 2\n")])


class TestMalformedBlocks(unittest.TestCase):
    """A block with SEARCH/REPLACE markers that cannot be read is an error for the
    retry. It used to count as the full content of a new file."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.orig = os.getcwd()
        os.chdir(self.tmpdir)
        Path("a.md").write_text("# Title\n\nText.\n", encoding="utf-8")

    def tearDown(self):
        os.chdir(self.orig)
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _errors(self, reply):
        edits = parse_edit_blocks(reply)
        self.assertEqual(len(edits), 1, edits)
        return apply_edits(edits, check_only=True)

    def test_no_replace_marker(self):
        print("\n  ▶ TestMalformedBlocks.test_no_replace_marker")
        errs = self._errors(f"{F3}markdown:a.md\n<<<<<<< SEARCH\nText.\n=======\nNew.\n{F3}\n")
        self.assertEqual(len(errs), 1)
        self.assertIn(">>>>>>> REPLACE", errs[0])

    def test_no_divider(self):
        print("\n  ▶ TestMalformedBlocks.test_no_divider")
        errs = self._errors(f"{F3}markdown:a.md\n<<<<<<< SEARCH\nText.\n>>>>>>> REPLACE\n{F3}\n")
        self.assertEqual(len(errs), 1)
        self.assertIn("=======", errs[0])

    def test_text_before_the_search_marker(self):
        print("\n  ▶ TestMalformedBlocks.test_text_before_the_search_marker")
        errs = self._errors(f"{F3}markdown:a.md\nThe text:\n<<<<<<< SEARCH\nText.\n=======\nNew.\n>>>>>>> REPLACE\n{F3}\n")
        self.assertEqual(len(errs), 1)

    def test_nothing_is_written_when_it_is_applied_anyway(self):
        print("\n  ▶ TestMalformedBlocks.test_nothing_is_written_when_it_is_applied_anyway")
        edits = parse_edit_blocks(f"{F3}markdown:a.md\n<<<<<<< SEARCH\nText.\n{F3}\n")
        with patch("sys.stdout", io.StringIO()):
            apply_edits(edits, auto_apply=True)
        self.assertEqual(Path("a.md").read_text(encoding="utf-8"), "# Title\n\nText.\n")

    def test_empty_block_does_not_empty_a_file(self):
        print("\n  ▶ TestMalformedBlocks.test_empty_block_does_not_empty_a_file")
        self.assertEqual(len(self._errors(f"{F3}markdown:a.md\n{F3}\n")), 1)
        # A new empty file is a normal thing to ask for (__init__.py).
        self.assertEqual(self._errors(f"{F3}python:pkg/__init__.py\n{F3}\n"), [])

    def test_empty_search_creates_a_file_but_does_not_edit_one(self):
        print("\n  ▶ TestMalformedBlocks.test_empty_search_creates_a_file_but_does_not_edit_one")
        self.assertEqual(self._errors(_sr("new.py", "", "x = 1\n")), [])
        self.assertEqual(len(self._errors(_sr("a.md", "", "x\n"))), 1)


# ---------------------------------------------------------------------------
# SEARCH matches whole lines, in one place
# ---------------------------------------------------------------------------

class TestWhereSearchMatches(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.orig = os.getcwd()
        os.chdir(self.tmpdir)

    def tearDown(self):
        os.chdir(self.orig)
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _new(self, path, content, search, replace):
        Path(path).write_bytes(content.encode("utf-8"))
        return _resolve_new_content({"type": "edit", "path": path, "search": search, "replace": replace})[1]

    def test_part_of_a_line_is_not_a_match(self):
        print("\n  ▶ TestWhereSearchMatches.test_part_of_a_line_is_not_a_match")
        # "timeout = 3" is in "timeout = 30", and "count = 0" in "account = 0".
        for content, search, replace in (("timeout = 30\n", "timeout = 3\n", "timeout = 5\n"),
                                         ("account = 0\n", "count = 0\n", "count = 1\n")):
            with self.assertRaises(ValueError):
                self._new("a.py", content, search, replace)

    def test_the_whole_line_wins_over_part_of_an_earlier_one(self):
        print("\n  ▶ TestWhereSearchMatches.test_the_whole_line_wins_over_part_of_an_earlier_one")
        self.assertEqual(self._new("a.py", "timeout = 30\ntimeout = 3\n", "timeout = 3\n", "timeout = 5\n"),
                         "timeout = 30\ntimeout = 5\n")

    def test_two_places_is_an_error_naming_the_lines(self):
        print("\n  ▶ TestWhereSearchMatches.test_two_places_is_an_error_naming_the_lines")
        content = "def a():\n    return None\n\n\ndef b():\n    return None\n"
        with self.assertRaises(ValueError) as ctx:
            self._new("a.py", content, "    return None\n", "    return 1\n")
        self.assertIn("lines 2, 6", str(ctx.exception))
        self.assertEqual(self._new("a.py", content, "def b():\n    return None\n", "def b():\n    return 1\n"),
                         "def a():\n    return None\n\n\ndef b():\n    return 1\n")

    def test_exact_indentation_picks_one_of_two(self):
        print("\n  ▶ TestWhereSearchMatches.test_exact_indentation_picks_one_of_two")
        content = "if a:\n    x = 1\nx = 1\n"
        self.assertEqual(self._new("a.py", content, "x = 1\n", "x = 2\n"), "if a:\n    x = 1\nx = 2\n")

    def test_underline_of_seven_in_search(self):
        print("\n  ▶ TestWhereSearchMatches.test_underline_of_seven_in_search")
        # "Install" underlined in reStructuredText is the divider itself.
        content = "Intro\n\nInstall\n=======\n\npip install foo\n"
        Path("README.rst").write_bytes(content.encode())
        search = "Install\n=======\n\npip install foo\n"
        edits = parse_edit_blocks(_sr("README.rst", search, search.replace("pip ", "pipx "), lang="rst"))
        self.assertEqual(_resolve_new_content(edits[0])[1], content.replace("pip ", "pipx "))

    def test_deleting_lines(self):
        print("\n  ▶ TestWhereSearchMatches.test_deleting_lines")
        self.assertEqual(self._new("a.py", "a = 1\nb = 2\nc = 3\n", "b = 2\n", ""), "a = 1\nc = 3\n")

    def test_no_newline_at_the_end_of_the_file(self):
        print("\n  ▶ TestWhereSearchMatches.test_no_newline_at_the_end_of_the_file")
        self.assertEqual(self._new("a.py", "a = 1\nb = 2", "b = 2\n", "b = 3\n"), "a = 1\nb = 3")

    def test_mixed_line_endings_stay_on_the_other_lines(self):
        print("\n  ▶ TestWhereSearchMatches.test_mixed_line_endings_stay_on_the_other_lines")
        self.assertEqual(self._new("a.txt", "a\r\nb\nc\r\nd\r\n", "c\n", "x\n"), "a\r\nb\nx\r\nd\r\n")


class TestIndentationIsTheFiles(unittest.TestCase):

    setUp = TestWhereSearchMatches.setUp
    tearDown = TestWhereSearchMatches.tearDown
    _new = TestWhereSearchMatches._new

    def test_tabs_stay_tabs(self):
        print("\n  ▶ TestIndentationIsTheFiles.test_tabs_stay_tabs")
        content = "func main() {\n\tif ok {\n\t\trun()\n\t}\n}\n"
        new = self._new("m.go", content, "    if ok {\n        run()\n    }\n",
                        "    if ok {\n        for i := range n {\n            run(i)\n        }\n    }\n")
        self.assertEqual(new, "func main() {\n\tif ok {\n\t\tfor i := range n {\n\t\t\trun(i)\n\t\t}\n\t}\n}\n")

    def test_makefile_recipe_keeps_its_tab(self):
        print("\n  ▶ TestIndentationIsTheFiles.test_makefile_recipe_keeps_its_tab")
        self.assertEqual(self._new("Makefile", "\nall:\n\techo hi\n", "all:\n    echo hi\n", "all:\n    echo hello\n"),
                         "\nall:\n\techo hello\n")

    def test_method_as_retrieval_shows_it(self):
        print("\n  ▶ TestIndentationIsTheFiles.test_method_as_retrieval_shows_it")
        # A retrieved method starts at "def", without the indentation in front,
        # while its other lines keep theirs.
        content = "class A:\n    def f(self):\n        a = 1\n        return a\n"
        self.assertEqual(self._new("a.py", content, "def f(self):\n        a = 1\n",
                                   "def f(self):\n        a = 1\n        b = 2\n"),
                         "class A:\n    def f(self):\n        a = 1\n        b = 2\n        return a\n")

    def test_wrapping_a_line_indents_it(self):
        print("\n  ▶ TestIndentationIsTheFiles.test_wrapping_a_line_indents_it")
        self.assertEqual(self._new("a.py", "def f():\n    go()\n", "go()\n", "if ready:\n    go()\n"),
                         "def f():\n    if ready:\n        go()\n")


# ---------------------------------------------------------------------------
# SEARCH copied from retrieved code, which has no comments (#290)
# ---------------------------------------------------------------------------

class TestSearchWithoutTheComments(unittest.TestCase):
    """Retrieval removes comments from the code it sends, so a SEARCH copied from
    it differs from the file by exactly those. It matches, and the file keeps
    its comments."""

    setUp = TestWhereSearchMatches.setUp
    tearDown = TestWhereSearchMatches.tearDown
    _new = TestWhereSearchMatches._new

    CALC = ("def total(items):\n"
            "    # Skip refunded items: finance counts them separately (TICKET-812)\n"
            "    kept = [i for i in items if not i.refunded]\n"
            "    return sum(i.price for i in kept)  # cents, not dollars\n")

    def _as_sent(self, text, ext=".py"):
        from llm_light.parsing import _strip_comments
        return _strip_comments(text, ext)

    def test_comments_stay_where_they_were(self):
        print("\n  ▶ TestSearchWithoutTheComments.test_comments_stay_where_they_were")
        search = self._as_sent(self.CALC)
        self.assertNotIn("TICKET", search)
        self.assertEqual(self._new("calc.py", self.CALC, search, search.replace("i.price", "i.price * i.qty")),
                         self.CALC.replace("i.price", "i.price * i.qty"))

    def test_blank_line_left_by_a_comment_may_be_missing(self):
        print("\n  ▶ TestSearchWithoutTheComments.test_blank_line_left_by_a_comment_may_be_missing")
        search = "def total(items):\n    kept = [i for i in items if not i.refunded]\n"
        self.assertEqual(self._new("calc.py", self.CALC, search, search + "    log(kept)\n"),
                         self.CALC.replace("refunded]\n", "refunded]\n    log(kept)\n"))

    def test_c_style_comments(self):
        print("\n  ▶ TestSearchWithoutTheComments.test_c_style_comments")
        content = ("class A {\n  // entry point\n  run(url) { /* sync */\n    const u = \"https://x\"; // default\n"
                   "    return go(u);\n  }\n}\n")
        search = self._as_sent(content, ".js").split("\n", 2)[2]
        self.assertEqual(self._new("a.js", content, search, search.replace("go(u)", "go(u, url)")),
                         content.replace("go(u)", "go(u, url)"))

    def test_a_marker_inside_a_string_is_not_a_comment(self):
        print("\n  ▶ TestSearchWithoutTheComments.test_a_marker_inside_a_string_is_not_a_comment")
        with self.assertRaises(ValueError):
            self._new("a.py", "url = 'a' '# not a comment'\n", "url = 'a'\n", "url = 'b'\n")

    def test_code_that_differs_is_still_an_error(self):
        print("\n  ▶ TestSearchWithoutTheComments.test_code_that_differs_is_still_an_error")
        with self.assertRaises(ValueError):
            self._new("calc.py", self.CALC, "def total(items):\n    return sum(i.price for i in items)\n",
                      "def total(items):\n    return 0\n")

    def test_removing_commented_code_asks_first(self):
        print("\n  ▶ TestSearchWithoutTheComments.test_removing_commented_code_asks_first")
        # The model has not seen the comment it would delete: the error shows it.
        search = self._as_sent(self.CALC)
        with self.assertRaises(ValueError) as ctx:
            self._new("calc.py", self.CALC, search, "def total(items):\n    return 0\n")
        self.assertIn("TICKET-812", str(ctx.exception))
        self.assertIn("cents, not dollars", str(ctx.exception))


# ---------------------------------------------------------------------------
# show_diff
# ---------------------------------------------------------------------------

class TestShowDiff(unittest.TestCase):

    def test_shows_new_file(self):
        print("\n  ▶ TestShowDiff.test_shows_new_file")
        captured = io.StringIO()
        with patch("sys.stdout", captured):
            show_diff("some/path.py", "def foo(): pass\n", old_content="")
        self.assertIn("NEW FILE", captured.getvalue())

    def test_shows_diff_for_change(self):
        print("\n  ▶ TestShowDiff.test_shows_diff_for_change")
        captured = io.StringIO()
        with patch("sys.stdout", captured):
            show_diff("some/path.py", "def bar(): pass\n", old_content="def foo(): pass\n")
        self.assertIn("bar", captured.getvalue())

    def test_no_change_message(self):
        print("\n  ▶ TestShowDiff.test_no_change_message")
        captured = io.StringIO()
        with patch("sys.stdout", captured):
            show_diff("some/path.py", "same content", old_content="same content")
        self.assertIn("no changes detected", captured.getvalue())

    def test_reads_existing_file(self):
        print("\n  ▶ TestShowDiff.test_reads_existing_file")
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.getcwd()
            os.chdir(tmpdir)
            try:
                Path("existing.py").write_text("old content\n", encoding="utf-8")
                captured = io.StringIO()
                with patch("sys.stdout", captured):
                    show_diff("existing.py", "new content\n")
                self.assertIn("new", captured.getvalue())
            finally:
                os.chdir(orig)


# ---------------------------------------------------------------------------
# _colorize_diff
# ---------------------------------------------------------------------------

class TestColorizeDiff(unittest.TestCase):

    def test_plus_lines_green(self):
        print("\n  ▶ TestColorizeDiff.test_plus_lines_green")
        lines = ["+added line"]
        result = _colorize_diff(lines)
        self.assertIn("\033[32m", result[0])

    def test_minus_lines_red(self):
        print("\n  ▶ TestColorizeDiff.test_minus_lines_red")
        lines = ["-removed line"]
        result = _colorize_diff(lines)
        self.assertIn("\033[31m", result[0])

    def test_context_lines_unchanged(self):
        print("\n  ▶ TestColorizeDiff.test_context_lines_unchanged")
        lines = [" context line"]
        result = _colorize_diff(lines)
        self.assertEqual(result[0], " context line")

    def test_hunk_header_cyan(self):
        print("\n  ▶ TestColorizeDiff.test_hunk_header_cyan")
        lines = ["@@ -1,3 +1,4 @@"]
        result = _colorize_diff(lines)
        self.assertIn("\033[36m", result[0])

    def test_plus_plus_not_colored_green(self):
        print("\n  ▶ TestColorizeDiff.test_plus_plus_not_colored_green")
        lines = ["--- a/file.py", "+++ b/file.py"]
        result = _colorize_diff(lines)
        self.assertNotIn("\033[32m", result[1])


if __name__ == "__main__":
    unittest.main()
