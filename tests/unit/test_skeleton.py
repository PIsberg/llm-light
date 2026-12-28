"""
Tests for llm_light.skeleton — build_skeleton, _assemble_skeleton, _render_md_file,
_refresh_single_md, _refresh_tree_only, and related helpers.
Also tests for llm_light.indexer — _file_hash.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-dummy-test-key")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from llm_light.skeleton import (
    build_skeleton, _assemble_skeleton, _render_md_file,
    _refresh_single_md, _refresh_tree_only, _is_skipped, _tracked_md,
)
from llm_light.indexer import _file_hash


# ---------------------------------------------------------------------------
# _is_skipped
# ---------------------------------------------------------------------------

class TestIsSkipped(unittest.TestCase):

    def test_skips_git(self):
        print("\n  ▶ TestIsSkipped.test_skips_git")
        self.assertTrue(_is_skipped(Path(".git/config")))

    def test_skips_node_modules(self):
        print("\n  ▶ TestIsSkipped.test_skips_node_modules")
        self.assertTrue(_is_skipped(Path("src/node_modules/foo/bar.js")))

    def test_skips_dotted_dirs(self):
        print("\n  ▶ TestIsSkipped.test_skips_dotted_dirs")
        self.assertTrue(_is_skipped(Path(".hidden/file.py")))

    def test_does_not_skip_normal(self):
        print("\n  ▶ TestIsSkipped.test_does_not_skip_normal")
        self.assertFalse(_is_skipped(Path("src/main/java/Foo.java")))

    def test_does_not_skip_root_file(self):
        print("\n  ▶ TestIsSkipped.test_does_not_skip_root_file")
        self.assertFalse(_is_skipped(Path("README.md")))

    def test_skips_pycache(self):
        print("\n  ▶ TestIsSkipped.test_skips_pycache")
        self.assertTrue(_is_skipped(Path("src/__pycache__/foo.pyc")))

    def test_skips_build_dir(self):
        print("\n  ▶ TestIsSkipped.test_skips_build_dir")
        self.assertTrue(_is_skipped(Path("build/classes/Foo.class")))


# ---------------------------------------------------------------------------
# _file_hash
# ---------------------------------------------------------------------------

class TestFileHash(unittest.TestCase):

    def test_produces_md5(self):
        print("\n  ▶ TestFileHash.test_produces_md5")
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "test.txt"
            p.write_text("hello", encoding="utf-8")
            h = _file_hash(p)
            self.assertIsInstance(h, str)
            self.assertEqual(len(h), 32)

    def test_different_content_different_hash(self):
        print("\n  ▶ TestFileHash.test_different_content_different_hash")
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = Path(tmpdir) / "a.txt"
            p2 = Path(tmpdir) / "b.txt"
            p1.write_text("hello", encoding="utf-8")
            p2.write_text("world", encoding="utf-8")
            self.assertNotEqual(_file_hash(p1), _file_hash(p2))

    def test_same_content_same_hash(self):
        print("\n  ▶ TestFileHash.test_same_content_same_hash")
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = Path(tmpdir) / "a.txt"
            p2 = Path(tmpdir) / "b.txt"
            p1.write_text("same content", encoding="utf-8")
            p2.write_text("same content", encoding="utf-8")
            self.assertEqual(_file_hash(p1), _file_hash(p2))


# ---------------------------------------------------------------------------
# build_skeleton
# ---------------------------------------------------------------------------

@patch("llm_light.skeleton._agent_can_open_docs", new=lambda: False)  # every excerpt, as Gemini and Codex get
class TestBuildSkeleton(unittest.TestCase):

    def test_returns_directory_structure_header(self):
        print("\n  ▶ TestBuildSkeleton.test_returns_directory_structure_header")
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.getcwd()
            os.chdir(tmpdir)
            try:
                Path("README.md").write_text("# test", encoding="utf-8")
                result = build_skeleton()
                self.assertIn("Directory structure:", result)
            finally:
                os.chdir(orig)

    def test_includes_md_content(self):
        print("\n  ▶ TestBuildSkeleton.test_includes_md_content")
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.getcwd()
            os.chdir(tmpdir)
            try:
                Path("NOTES.md").write_text("# My Notes\nSome content here", encoding="utf-8")
                result = build_skeleton()
                self.assertIn("My Notes", result)
            finally:
                os.chdir(orig)

    def test_skips_dotted_dirs(self):
        print("\n  ▶ TestBuildSkeleton.test_skips_dotted_dirs")
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.getcwd()
            os.chdir(tmpdir)
            try:
                hidden = Path(".hidden")
                hidden.mkdir()
                (hidden / "secret.py").write_text("# secret", encoding="utf-8")
                result = build_skeleton()
                self.assertNotIn(".hidden", result)
            finally:
                os.chdir(orig)

    def test_truncates_long_md_files(self):
        print("\n  ▶ TestBuildSkeleton.test_truncates_long_md_files")
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.getcwd()
            os.chdir(tmpdir)
            try:
                big_content = "x" * 10000
                Path("BIG.md").write_text(big_content, encoding="utf-8")
                result = build_skeleton()
                self.assertIn("TRUNCATED", result)
            finally:
                os.chdir(orig)

    def test_does_not_truncate_claude_md(self):
        print("\n  ▶ TestBuildSkeleton.test_does_not_truncate_claude_md")
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.getcwd()
            os.chdir(tmpdir)
            try:
                big_content = "y" * 6000
                Path("CLAUDE.md").write_text(big_content, encoding="utf-8")
                result = build_skeleton()
                self.assertNotIn("TRUNCATED", result)
            finally:
                os.chdir(orig)

    def test_reuses_cached_md_when_unchanged(self):
        print("\n  ▶ TestBuildSkeleton.test_reuses_cached_md_when_unchanged")
        import llm_light as cl
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.getcwd()
            os.chdir(tmpdir)
            try:
                p = Path("guide.md")
                p.write_text("# Guide\nContent", encoding="utf-8")
                h = _file_hash(p)
                cl._skeleton_md_hashes = {str(p): h}
                cl._skeleton_md_parts = {str(p): "cached_render"}
                result = build_skeleton()
                self.assertIn("cached_render", result)
            finally:
                os.chdir(orig)
                cl._skeleton_md_hashes = {}
                cl._skeleton_md_parts = {}


class TestDocsAnAgentCanOpen(unittest.TestCase):
    """A provider whose agent can read files gets the instruction files and the root
    README; the tree lists the rest (#142). Most excerpts are headings and cost every
    turn. On doc-only questions through the real agent path the smaller skeleton won 6
    of 10 and lost none. With no tool to open a file it lost 7 of 10, so Gemini and
    Codex keep every excerpt.
    """

    def setUp(self):
        import llm_light as cl
        import llm_light.state as state
        self._saved = (cl._skeleton_tree, dict(cl._skeleton_md_hashes),
                       dict(cl._skeleton_md_parts), state.provider)
        self._orig = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        for name, body in (("CLAUDE.md", "claude-body"), ("AGENTS.md", "agents-body"),
                           ("README.md", "readme-body"), ("CHANGELOG.md", "changelog-body"),
                           ("docs/GUIDE.md", "guide-body"), ("pkg/CLAUDE.md", "nested-claude-body"),
                           ("pkg/README.md", "nested-readme-body")):
            Path(name).parent.mkdir(exist_ok=True)
            Path(name).write_text(f"# Heading\n{body}", encoding="utf-8")

    def tearDown(self):
        import llm_light as cl
        import llm_light.state as state
        os.chdir(self._orig)
        self._tmp.cleanup()
        cl._skeleton_tree, cl._skeleton_md_hashes, cl._skeleton_md_parts, state.provider = self._saved

    def _use(self, name):
        import llm_light.state as state
        from llm_light import providers
        state.provider = providers.get(name)

    def test_an_agent_gets_instructions_and_the_root_readme_only(self):
        self._use("claude")
        result = build_skeleton()
        for kept in ("claude-body", "agents-body", "readme-body"):
            self.assertIn(kept, result)
        for left_out in ("guide-body", "changelog-body", "nested-readme-body"):
            self.assertNotIn(left_out, result)

    def test_a_nested_instruction_file_stays(self):
        # The CLI runs with the repo's settings blocked, so it would not load this itself.
        self._use("claude")
        self.assertIn("nested-claude-body", build_skeleton())

    def test_the_tree_still_lists_what_was_left_out(self):
        self._use("claude")
        self.assertIn("GUIDE", build_skeleton())

    def test_a_provider_with_no_tools_keeps_every_excerpt(self):
        for name in ("gemini", "codex"):
            self._use(name)
            result = build_skeleton()
            for kept in ("guide-body", "changelog-body", "nested-readme-body", "claude-body"):
                self.assertIn(kept, result, name)

    def test_editing_a_left_out_doc_does_not_change_the_prompt(self):
        # A change here would rewrite the cached prefix and pay for it.
        self._use("claude")
        before = build_skeleton()
        Path("docs/GUIDE.md").write_text("# Heading\nedited", encoding="utf-8")
        self.assertFalse(_refresh_single_md(str(Path("docs/GUIDE.md")), _tracked_md()))
        self.assertEqual(_assemble_skeleton(), before)

    def test_editing_the_readme_still_changes_the_prompt(self):
        self._use("claude")
        build_skeleton()
        Path("README.md").write_text("# Heading\nedited-readme", encoding="utf-8")
        self.assertTrue(_refresh_single_md("README.md", _tracked_md()))
        self.assertIn("edited-readme", _assemble_skeleton())

    def test_the_readme_match_ignores_case_and_needs_the_root(self):
        from llm_light.skeleton import _in_prompt
        self._use("claude")
        self.assertTrue(_in_prompt(Path("Readme.md"), None))
        self.assertFalse(_in_prompt(Path("pkg/readme.md"), None))

    def test_an_untracked_readme_stays_out_even_for_an_agent(self):
        from llm_light.skeleton import _in_prompt
        self._use("claude")
        self.assertFalse(_in_prompt(Path("README.md"), {"CLAUDE.md"}))
        self.assertFalse(_in_prompt(Path("CLAUDE.md"), {"README.md"}))


@patch("llm_light.skeleton._agent_can_open_docs", new=lambda: False)  # every excerpt, as Gemini and Codex get
class TestUntrackedMarkdown(unittest.TestCase):
    """In a git repo, only .md files git tracks go into the prompt (#142).

    A local draft nobody committed (a plan, a scratch spec) is not project
    documentation, and every turn and cache write paid for it. The tree still
    lists the file, so the model can read it on request.
    """

    def setUp(self):
        import llm_light as cl
        self._saved = (cl._skeleton_tree, dict(cl._skeleton_md_hashes),
                       dict(cl._skeleton_md_parts))
        self._orig = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        import subprocess
        subprocess.run(["git", "init", "-q"], check=True)
        Path(".gitignore").write_text("ignored.md\n", encoding="utf-8")
        Path("TRACKED.md").write_text("# Tracked doc\ntracked-body", encoding="utf-8")
        Path("DRAFT.md").write_text("# Draft\ndraft-body", encoding="utf-8")
        Path("ignored.md").write_text("# Ignored\nignored-body", encoding="utf-8")
        Path("docs").mkdir()
        Path("docs/GUIDE.md").write_text("# Guide\nguide-body", encoding="utf-8")
        subprocess.run(["git", "add", "TRACKED.md", "docs/GUIDE.md", ".gitignore"], check=True)

    def tearDown(self):
        import llm_light as cl
        os.chdir(self._orig)
        self._tmp.cleanup()
        cl._skeleton_tree, cl._skeleton_md_hashes, cl._skeleton_md_parts = self._saved

    def test_tracked_md_goes_in_and_untracked_md_stays_out(self):
        result = build_skeleton()
        self.assertIn("tracked-body", result)
        self.assertIn("guide-body", result)  # tracked in a subdirectory
        self.assertNotIn("draft-body", result)
        self.assertNotIn("ignored-body", result)

    def test_tree_still_lists_the_untracked_file(self):
        self.assertIn("DRAFT", build_skeleton())

    def test_watcher_refresh_does_not_add_an_untracked_file(self):
        import llm_light as cl
        build_skeleton()
        self.assertFalse(_refresh_single_md("DRAFT.md", _tracked_md()))
        self.assertNotIn("draft-body", _assemble_skeleton())
        self.assertNotIn("DRAFT.md", cl._skeleton_md_parts)

    def test_watcher_refresh_picks_up_a_tracked_file_edit(self):
        build_skeleton()
        Path("TRACKED.md").write_text("# Tracked doc\nedited-body", encoding="utf-8")
        self.assertTrue(_refresh_single_md("TRACKED.md", _tracked_md()))
        self.assertIn("edited-body", _assemble_skeleton())

    def test_staging_a_draft_brings_it_in_on_the_next_build(self):
        import subprocess
        build_skeleton()
        subprocess.run(["git", "add", "DRAFT.md"], check=True)
        self.assertIn("draft-body", build_skeleton())


# ---------------------------------------------------------------------------
# _assemble_skeleton / _refresh_single_md
# ---------------------------------------------------------------------------

@patch("llm_light.skeleton._agent_can_open_docs", new=lambda: False)  # every excerpt, as Gemini and Codex get
class TestSkeletonHelpers(unittest.TestCase):

    def setUp(self):
        import llm_light as cl
        self._orig_tree = cl._skeleton_tree
        self._orig_hashes = dict(cl._skeleton_md_hashes)
        self._orig_parts = dict(cl._skeleton_md_parts)

    def tearDown(self):
        import llm_light as cl
        cl._skeleton_tree = self._orig_tree
        cl._skeleton_md_hashes = self._orig_hashes
        cl._skeleton_md_parts = self._orig_parts

    def test_assemble_skeleton_combines_tree_and_docs(self):
        print("\n  ▶ TestSkeletonHelpers.test_assemble_skeleton_combines_tree_and_docs")
        import llm_light as cl
        cl._skeleton_tree = "Directory structure:\n  foo/"
        cl._skeleton_md_parts = {"README.md": "<!-- README.md -->\nHello"}
        result = _assemble_skeleton()
        self.assertIn("Directory structure:", result)
        self.assertIn("Hello", result)

    def test_assemble_skeleton_empty_parts(self):
        print("\n  ▶ TestSkeletonHelpers.test_assemble_skeleton_empty_parts")
        import llm_light as cl
        cl._skeleton_tree = "Directory structure:\n"
        cl._skeleton_md_parts = {}
        result = _assemble_skeleton()
        self.assertNotIn("None", result)

    def test_refresh_single_md_nonexistent_cleans_up(self):
        print("\n  ▶ TestSkeletonHelpers.test_refresh_single_md_nonexistent_cleans_up")
        import llm_light as cl
        cl._skeleton_md_hashes = {"ghost.md": "abc123"}
        cl._skeleton_md_parts = {"ghost.md": "old content"}
        changed = _refresh_single_md("ghost.md", _tracked_md())
        self.assertTrue(changed)
        self.assertNotIn("ghost.md", cl._skeleton_md_parts)

    def test_refresh_single_md_unchanged(self):
        print("\n  ▶ TestSkeletonHelpers.test_refresh_single_md_unchanged")
        import llm_light as cl
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.getcwd()
            os.chdir(tmpdir)
            try:
                p = Path("notes.md")
                p.write_text("# Notes", encoding="utf-8")
                h = _file_hash(p)
                cl._skeleton_md_hashes = {"notes.md": h}
                cl._skeleton_md_parts = {"notes.md": "cached content"}
                changed = _refresh_single_md("notes.md", _tracked_md())
                self.assertFalse(changed)
            finally:
                os.chdir(orig)


# ---------------------------------------------------------------------------
# _render_md_file
# ---------------------------------------------------------------------------

class TestRenderMdFile(unittest.TestCase):

    def test_reads_and_renders(self):
        print("\n  ▶ TestRenderMdFile.test_reads_and_renders")
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "test.md"
            p.write_text("# Hello\nSome content", encoding="utf-8")
            result = _render_md_file(p)
            self.assertIn("Hello", result)
            self.assertIn("test.md", result)

    def test_truncates_long_files(self):
        print("\n  ▶ TestRenderMdFile.test_truncates_long_files")
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "big.md"
            p.write_text("x" * 10000, encoding="utf-8")
            result = _render_md_file(p)
            self.assertIn("TRUNCATED", result)

    def test_does_not_truncate_claude_md(self):
        print("\n  ▶ TestRenderMdFile.test_does_not_truncate_claude_md")
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "CLAUDE.md"
            p.write_text("y" * 8000, encoding="utf-8")
            result = _render_md_file(p)
            self.assertNotIn("TRUNCATED", result)

    def test_missing_file_returns_empty(self):
        print("\n  ▶ TestRenderMdFile.test_missing_file_returns_empty")
        result = _render_md_file(Path("/nonexistent/path/file.md"))
        self.assertEqual(result, "")

    def test_empty_file_returns_empty(self):
        print("\n  ▶ TestRenderMdFile.test_empty_file_returns_empty")
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "empty.md"
            p.write_text("", encoding="utf-8")
            result = _render_md_file(p)
            self.assertEqual(result, "")

    def test_large_non_core_markdown_is_compacted(self):
        print("\n  ▶ TestRenderMdFile.test_large_non_core_markdown_is_compacted")
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "guide.md"
            p.write_text(
                "# Guide\n\n"
                + "Intro paragraph.\n\n"
                + "\n".join(f"- item {i}" for i in range(80))
                + "\n\n## Details\n\n"
                + ("Long body line.\n" * 200),
                encoding="utf-8",
            )
            rendered = _render_md_file(p)
        self.assertIn("<!--", rendered)
        self.assertIn("# Guide", rendered)


# ---------------------------------------------------------------------------
# _refresh_tree_only
# ---------------------------------------------------------------------------

class TestRefreshTreeOnly(unittest.TestCase):

    def test_refresh_tree_only(self):
        print("\n  ▶ TestRefreshTreeOnly.test_refresh_tree_only")
        with tempfile.TemporaryDirectory() as tmpdir:
            orig = os.getcwd()
            os.chdir(tmpdir)
            try:
                Path("foo.py").write_text("x=1", encoding="utf-8")
                result = _refresh_tree_only()
                self.assertIn("Directory structure:", result)
            finally:
                os.chdir(orig)


class TestProjectWalkRespectsGitignore(unittest.TestCase):
    """The project walk lists what git would: tracked files and untracked
    ones that .gitignore does not exclude (#267)."""

    def setUp(self):
        import subprocess
        self.tmpdir = tempfile.mkdtemp()
        self.orig = os.getcwd()
        os.chdir(self.tmpdir)
        from llm_light import skeleton
        skeleton._invalidate_path_cache()
        self.files = {
            ".gitignore": "venv/\ndist/\ngenerated/\n",
            "app.py": "x = 1\n",
            "dist/bundle.js": "var a;\n",
            "generated/client.py": "y = 1\n",
            "venv/Lib/site-packages/pkg/mod.py": "z = 1\n",
            "src/new_untracked.py": "w = 1\n",
        }
        for name, text in self.files.items():
            Path(name).parent.mkdir(parents=True, exist_ok=True)
            Path(name).write_text(text, encoding="utf-8")
        self.git = lambda *a: subprocess.run(["git", *a], capture_output=True, check=True)

    def tearDown(self):
        os.chdir(self.orig)
        from llm_light import skeleton
        skeleton._invalidate_path_cache()
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _files(self):
        from llm_light import skeleton
        skeleton._invalidate_path_cache()
        return {p.as_posix() for p in skeleton._get_cached_paths() if p.is_file()}

    def test_git_repo_leaves_out_ignored_files(self):
        print("\n  ▶ TestProjectWalkRespectsGitignore.test_git_repo_leaves_out_ignored_files")
        self.git("init", "-q")
        self.git("add", ".gitignore", "app.py")
        self.assertEqual(self._files(), {"app.py", "src/new_untracked.py"})

    def test_git_repo_tree_has_no_ignored_directories(self):
        print("\n  ▶ TestProjectWalkRespectsGitignore.test_git_repo_tree_has_no_ignored_directories")
        from llm_light import skeleton
        self.git("init", "-q")
        skeleton._invalidate_path_cache()
        tree = skeleton._build_compressed_tree(skeleton._get_cached_paths())
        for name in ("venv", "dist", "generated", "bundle.js"):
            self.assertNotIn(name, tree)
        self.assertIn("app.py", tree)

    def test_git_that_fails_to_run_falls_back_to_the_walk(self):
        print("\n  ▶ TestProjectWalkRespectsGitignore.test_git_that_fails_to_run_falls_back_to_the_walk")
        with patch("subprocess.run", side_effect=ValueError("not a real git")):
            self.assertEqual(self._files(), {"app.py", "generated/client.py", "src/new_untracked.py"})

    def test_without_git_vendored_directories_are_skipped(self):
        print("\n  ▶ TestProjectWalkRespectsGitignore.test_without_git_vendored_directories_are_skipped")
        # No repository: .gitignore cannot be read, but venv and dist are
        # skipped by name, like node_modules.
        self.assertEqual(self._files(), {"app.py", "generated/client.py", "src/new_untracked.py"})


class TestTreeFollowsTheDisk(unittest.TestCase):
    """The skeleton tree is rebuilt from a fresh walk, not the one taken at
    startup: the watcher refreshes it on create, delete and move (#268)."""

    def setUp(self):
        import llm_light.state as st
        from llm_light import skeleton
        self.tmpdir = tempfile.mkdtemp()
        self.orig = os.getcwd()
        os.chdir(self.tmpdir)
        self.saved = (st._skeleton_tree, dict(st._skeleton_md_hashes), dict(st._skeleton_md_stats))
        skeleton._invalidate_path_cache()
        Path("a.py").write_text("def a():\n    return 1\n", encoding="utf-8")

    def tearDown(self):
        import llm_light.state as st
        from llm_light import skeleton
        os.chdir(self.orig)
        st._skeleton_tree = self.saved[0]
        st._skeleton_md_hashes.clear(); st._skeleton_md_hashes.update(self.saved[1])
        st._skeleton_md_stats.clear(); st._skeleton_md_stats.update(self.saved[2])
        skeleton._invalidate_path_cache()
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _change_files(self):
        Path("brand_new_module.py").write_text("def b():\n    return 2\n", encoding="utf-8")
        Path("a.py").unlink()

    def test_tree_refresh_sees_new_and_deleted_files(self):
        print("\n  ▶ TestTreeFollowsTheDisk.test_tree_refresh_sees_new_and_deleted_files")
        from llm_light import skeleton
        self.assertIn("a.py", skeleton.build_skeleton())
        self._change_files()
        text = skeleton._refresh_tree_only()
        self.assertIn("brand_new_module.py", text)
        self.assertNotIn("a.py", text)

    def test_watcher_create_event_puts_the_file_in_the_prompt(self):
        print("\n  ▶ TestTreeFollowsTheDisk.test_watcher_create_event_puts_the_file_in_the_prompt")
        from llm_light import indexer, skeleton
        skeleton.build_skeleton()
        Path("brand_new_module.py").write_text("def b():\n    return 2\n", encoding="utf-8")
        event = type("Event", (), {"is_directory": False,
                                   "src_path": str(Path(self.tmpdir, "brand_new_module.py"))})()
        with patch("llm_light.indexer._start_applier"), \
             patch("llm_light.llm._apply_skeleton") as apply:
            indexer.SourceHandler().on_created(event)
            indexer.apply_changes()
        apply.assert_called_once()
        self.assertIn("brand_new_module", apply.call_args.args[0])  # the tree may write {a,brand_new_module}.py

    def test_full_build_sees_new_and_deleted_files(self):
        print("\n  ▶ TestTreeFollowsTheDisk.test_full_build_sees_new_and_deleted_files")
        from llm_light import skeleton
        skeleton.build_skeleton()
        self._change_files()
        text = skeleton.build_skeleton()
        self.assertIn("brand_new_module.py", text)
        self.assertNotIn("a.py", text)


if __name__ == "__main__":
    unittest.main()
