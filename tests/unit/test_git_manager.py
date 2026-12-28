"""
Tests for llm_light.git_manager — isolated from the real repo via mocked
subprocess.run calls.
"""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-dummy-test-key")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from llm_light import git_manager


class TestGetModifiedFiles(unittest.TestCase):
    """get_modified_files parses `git status --porcelain -z`: NUL-terminated
    records, read without the strip that would eat the first record's
    leading space."""

    def _mock_git_output(self, stdout: str, returncode: int = 0):
        mock = MagicMock()
        mock.stdout = stdout
        mock.returncode = returncode
        return mock

    def test_single_unstaged_modification_does_not_truncate_path(self):
        print("\n  ▶ TestGetModifiedFiles.test_single_unstaged_modification_does_not_truncate_path")
        # `git status --porcelain` for an unstaged edit emits " M path".
        # A strip of the whole output would remove the first record's
        # leading space, and slicing at 3 would then return
        # "ocs/architecture.md". Regression test for that bug.
        with patch("llm_light.git_manager.subprocess.run",
                   return_value=self._mock_git_output(" M docs/architecture.md\0")):
            files = git_manager.get_modified_files()
        self.assertEqual(files, ["docs/architecture.md"])

    def test_multiple_files_all_preserved(self):
        print("\n  ▶ TestGetModifiedFiles.test_multiple_files_all_preserved")
        stdout = " M a.py\0 M b.py\0MM c.py\0"
        with patch("llm_light.git_manager.subprocess.run",
                   return_value=self._mock_git_output(stdout)):
            files = git_manager.get_modified_files()
        self.assertEqual(files, ["a.py", "b.py", "c.py"])

    def test_staged_new_file(self):
        print("\n  ▶ TestGetModifiedFiles.test_staged_new_file")
        with patch("llm_light.git_manager.subprocess.run",
                   return_value=self._mock_git_output("A  new_module.py\0")):
            files = git_manager.get_modified_files()
        self.assertEqual(files, ["new_module.py"])

    def test_empty_output_returns_empty_list(self):
        print("\n  ▶ TestGetModifiedFiles.test_empty_output_returns_empty_list")
        with patch("llm_light.git_manager.subprocess.run",
                   return_value=self._mock_git_output("")):
            files = git_manager.get_modified_files()
        self.assertEqual(files, [])

    def test_nonzero_returncode_returns_empty_list(self):
        print("\n  ▶ TestGetModifiedFiles.test_nonzero_returncode_returns_empty_list")
        with patch("llm_light.git_manager.subprocess.run",
                   return_value=self._mock_git_output("", returncode=128)):
            files = git_manager.get_modified_files()
        self.assertEqual(files, [])

    def test_path_with_subdirectories(self):
        print("\n  ▶ TestGetModifiedFiles.test_path_with_subdirectories")
        with patch("llm_light.git_manager.subprocess.run",
                   return_value=self._mock_git_output(" M a/b/c/d.py\0")):
            files = git_manager.get_modified_files()
        self.assertEqual(files, ["a/b/c/d.py"])


class TestModifiedFilesInRealRepo(unittest.TestCase):
    """Against a real repository: git quotes a path with a space or a
    non-ASCII character in plain --porcelain output, and reports a new
    directory as one entry. Those strings are not file names (#269)."""

    def setUp(self):
        import subprocess
        import tempfile
        self.tmpdir = tempfile.mkdtemp()
        self.orig = os.getcwd()
        os.chdir(self.tmpdir)
        run = lambda *a: subprocess.run(["git", *a], capture_output=True, check=True)
        run("init", "-q")
        run("config", "user.email", "test@example.com")
        run("config", "user.name", "Test User")
        run("config", "core.quotePath", "true")
        self.cafe = "caf" + chr(233) + ".py"
        for name in ("my file.py", self.cafe, "old.py"):
            Path(name).write_text("x = 1\n", encoding="utf-8")
        run("add", "-A")
        run("commit", "-q", "-m", "init")
        self.run_git = run

    def tearDown(self):
        os.chdir(self.orig)
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _agent_edits(self):
        Path("my file.py").write_text("x = 2\n", encoding="utf-8")
        Path(self.cafe).write_text("x = 2\n", encoding="utf-8")
        Path("newpkg").mkdir()
        Path("newpkg", "mod.py").write_text("y = 1\n", encoding="utf-8")

    def test_names_are_real_paths(self):
        print("\n  ▶ TestModifiedFilesInRealRepo.test_names_are_real_paths")
        self._agent_edits()
        files = sorted(git_manager.get_modified_files())
        self.assertEqual(files, sorted(["my file.py", self.cafe, "newpkg/mod.py"]))
        for f in files:
            self.assertTrue(os.path.isfile(f), f)

    def test_rename_reports_the_new_path(self):
        print("\n  ▶ TestModifiedFilesInRealRepo.test_rename_reports_the_new_path")
        self.run_git("mv", "old.py", "new name.py")
        self.assertEqual(git_manager.get_modified_files(), ["new name.py"])

    def test_tree_state_sees_the_files(self):
        print("\n  ▶ TestModifiedFilesInRealRepo.test_tree_state_sees_the_files")
        self._agent_edits()
        state = git_manager.tree_state()
        self.assertEqual(set(state["files"]), {"my file.py", self.cafe, "newpkg/mod.py"})
        self.assertTrue(all(v is not None for v in state["files"].values()))

    def test_agent_edits_are_committed(self):
        print("\n  ▶ TestModifiedFilesInRealRepo.test_agent_edits_are_committed")
        import io
        import subprocess
        from llm_light import llm
        before = llm._git_modified_snapshot()
        self._agent_edits()
        changed = set(git_manager.get_modified_files()) - set(before)
        with patch("sys.stdout", io.StringIO()):
            llm._commit_agent_edits(changed, "Agent edit", auto_apply=True)
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout
        self.assertEqual(status, "")
        shown = subprocess.run(["git", "show", "--name-only", "--format=", "-z", "HEAD"],
                               capture_output=True).stdout.decode("utf-8").split("\0")
        self.assertEqual(sorted(p for p in shown if p), sorted(["my file.py", self.cafe, "newpkg/mod.py"]))


class TestAutoCommitFailures(unittest.TestCase):
    """auto_commit against a real repository: an ignored file among the
    edits, and a pre-commit hook that rejects the commit (#276)."""

    def setUp(self):
        import subprocess
        import tempfile
        self.tmpdir = tempfile.mkdtemp()
        self.orig = os.getcwd()
        os.chdir(self.tmpdir)
        self.git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True)
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "Test User")
        Path(".gitignore").write_text("local_settings.py\n", encoding="utf-8")
        Path("a.py").write_text("x = 1\n", encoding="utf-8")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "init")

    def tearDown(self):
        os.chdir(self.orig)
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _commit(self, files):
        import io
        out = io.StringIO()
        with patch("sys.stdout", out):
            ok = git_manager.auto_commit(files, "Claude edit")
        return ok, out.getvalue()

    def test_ignored_file_is_left_out_and_the_rest_committed(self):
        print("\n  ▶ TestAutoCommitFailures.test_ignored_file_is_left_out_and_the_rest_committed")
        Path("a.py").write_text("x = 2\n", encoding="utf-8")
        Path("local_settings.py").write_text("SECRET = 1\n", encoding="utf-8")
        ok, printed = self._commit(["a.py", "local_settings.py"])
        self.assertTrue(ok, printed)
        self.assertIn("local_settings.py", printed)
        self.assertIn("ignored", printed)
        self.assertEqual(self.git("status", "--porcelain").stdout.strip(), "")
        self.assertEqual(self.git("show", "--name-only", "--format=", "HEAD").stdout.split(), ["a.py"])

    def test_only_ignored_files_means_no_commit(self):
        print("\n  ▶ TestAutoCommitFailures.test_only_ignored_files_means_no_commit")
        # False: the caller then offers no revert of "the last commit", an older one.
        Path("local_settings.py").write_text("SECRET = 1\n", encoding="utf-8")
        head = self.git("rev-parse", "HEAD").stdout
        ok, printed = self._commit(["local_settings.py"])
        self.assertFalse(ok)
        self.assertIn("ignored", printed)
        self.assertEqual(self.git("rev-parse", "HEAD").stdout, head)

    def test_rejected_commit_says_why_and_unstages(self):
        print("\n  ▶ TestAutoCommitFailures.test_rejected_commit_says_why_and_unstages")
        hook = Path(".git", "hooks", "pre-commit")
        hook.write_text("#!/bin/sh\necho 'lint: a.py line 1 uses a magic number' >&2\nexit 1\n",
                        encoding="utf-8", newline="\n")
        os.chmod(hook, 0o755)
        Path("a.py").write_text("x = 2\n", encoding="utf-8")
        ok, printed = self._commit(["a.py"])
        self.assertFalse(ok)
        self.assertIn("magic number", printed)
        # Nothing this call staged stays staged; the edit stays on disk.
        self.assertEqual(self.git("diff", "--cached", "--name-only").stdout.strip(), "")
        self.assertEqual(Path("a.py").read_text(encoding="utf-8"), "x = 2\n")



class _RepoCase(unittest.TestCase):

    def setUp(self):
        import subprocess
        import tempfile
        import llm_light.state as state
        self.tmpdir = tempfile.mkdtemp()
        self.orig = os.getcwd()
        os.chdir(self.tmpdir)
        self.git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
        self.git("init", "-q")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "Test User")
        self.git("config", "core.autocrlf", "false")
        Path("sub").mkdir()
        for name in ("a.py", "mine.py", "sub/b.py"):
            Path(name).write_bytes(b"x = 1\n")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "init")
        state.uncommitted_edits.clear()

    def tearDown(self):
        import shutil
        import llm_light.state as state
        os.chdir(self.orig)
        state.uncommitted_edits.clear()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _quiet(self, call, *args, **kwargs):
        import io
        out = io.StringIO()
        with patch("sys.stdout", out):
            result = call(*args, **kwargs)
        self.printed = out.getvalue()
        return result

    def _edit(self, *paths, new="x = 2\n"):
        from llm_light.editor import apply_edits
        self._quiet(apply_edits, [{"type": "edit", "path": p, "search": "x = 1\n", "replace": new} for p in paths],
                    explanation="Set x", auto_apply=True)

    def _undo(self):
        return self._quiet(git_manager.undo_last_commit)

    def _committed(self):
        return self.git("show", "--name-only", "--format=", "HEAD").split()


class TestOnlyTheEditIsCommitted(_RepoCase):
    """The auto-commit took whatever was staged, and the user's own changes in the
    edited file, into the Claude: commit; /undo then deleted them."""

    def test_staged_work_stays_staged(self):
        print("\n  ▶ TestOnlyTheEditIsCommitted.test_staged_work_stays_staged")
        Path("mine.py").write_bytes(b"x = 'mine'\n")
        Path("new.py").write_bytes(b"mine too\n")
        self.git("add", "mine.py", "new.py")
        self._edit("a.py")
        self.assertEqual(self._committed(), ["a.py"])
        self.assertEqual(self.git("diff", "--cached", "--name-only").split(), ["mine.py", "new.py"])
        self.assertTrue(self._undo(), self.printed)
        self.assertEqual(Path("a.py").read_bytes(), b"x = 1\n")
        self.assertEqual(Path("mine.py").read_bytes(), b"x = 'mine'\n")
        self.assertEqual(Path("new.py").read_bytes(), b"mine too\n")
        self.assertEqual(self.git("diff", "--cached", "--name-only").split(), ["mine.py", "new.py"])

    def test_undo_keeps_a_half_staged_file_half_staged(self):
        # git reset --keep clears the index: the part chosen with git add -p was lost.
        print("\n  ▶ TestOnlyTheEditIsCommitted.test_undo_keeps_a_half_staged_file_half_staged")
        Path("mine.py").write_bytes(b"x = 'ready'\n")
        self.git("add", "mine.py")
        self.git("rm", "-q", "--cached", "sub/b.py")
        Path("mine.py").write_bytes(b"x = 'ready'\nnot_ready = 1\n")
        self._edit("a.py")
        self.assertTrue(self._undo(), self.printed)
        self.assertEqual(Path("a.py").read_bytes(), b"x = 1\n")
        self.assertEqual(self.git("show", ":mine.py"), "x = 'ready'")
        self.assertEqual(Path("mine.py").read_bytes(), b"x = 'ready'\nnot_ready = 1\n")
        self.assertEqual(self.git("diff", "--cached", "--name-status").split(), ["M", "mine.py", "D", "sub/b.py"])

    def test_a_refused_reset_leaves_the_index_alone(self):
        print("\n  ▶ TestOnlyTheEditIsCommitted.test_a_refused_reset_leaves_the_index_alone")
        self._edit("a.py")
        Path("mine.py").write_bytes(b"x = 'mine'\n")
        self.git("add", "mine.py")
        Path("a.py").write_bytes(b"x = 3\n")
        before = self.git("status", "--porcelain")
        self.assertFalse(git_manager.reset_keep("HEAD~1"))
        self.assertEqual(self.git("status", "--porcelain"), before)

    def test_a_file_with_the_users_changes_is_not_committed(self):
        print("\n  ▶ TestOnlyTheEditIsCommitted.test_a_file_with_the_users_changes_is_not_committed")
        head = self.git("rev-parse", "HEAD")
        Path("a.py").write_bytes(b"x = 1\nmine = True\n")
        self._edit("a.py")
        self.assertEqual(Path("a.py").read_bytes(), b"x = 2\nmine = True\n")
        self.assertEqual(self.git("rev-parse", "HEAD"), head)
        self.assertIn("not committed", self.printed)

    def test_undo_takes_back_the_edit_and_keeps_the_users_changes(self):
        print("\n  ▶ TestOnlyTheEditIsCommitted.test_undo_takes_back_the_edit_and_keeps_the_users_changes")
        self._edit("mine.py")                                # an older commit of Claude's
        head = self.git("rev-parse", "HEAD")
        Path("a.py").write_bytes(b"x = 1\nmine = True\n")
        self._edit("a.py")
        self.assertTrue(self._undo(), self.printed)
        self.assertEqual(Path("a.py").read_bytes(), b"x = 1\nmine = True\n")
        self.assertEqual(self.git("rev-parse", "HEAD"), head)  # not the older commit
        self.assertTrue(self._undo(), self.printed)            # that one is next
        self.assertEqual(Path("mine.py").read_bytes(), b"x = 1\n")

    def test_undo_does_not_delete_a_file_git_does_not_know(self):
        print("\n  ▶ TestOnlyTheEditIsCommitted.test_undo_does_not_delete_a_file_git_does_not_know")
        Path("draft.py").write_bytes(b"x = 1\n# my draft\n")
        self._edit("draft.py")
        self.assertTrue(self._undo(), self.printed)
        self.assertEqual(Path("draft.py").read_bytes(), b"x = 1\n# my draft\n")

    def test_one_undo_takes_back_an_edit_that_was_partly_committed(self):
        print("\n  ▶ TestOnlyTheEditIsCommitted.test_one_undo_takes_back_an_edit_that_was_partly_committed")
        head = self.git("rev-parse", "HEAD")
        Path("mine.py").write_bytes(b"x = 1\nmine = True\n")
        self._edit("a.py", "mine.py")
        self.assertEqual(self._committed(), ["a.py"])
        self.assertTrue(self._undo(), self.printed)
        self.assertEqual(self.git("rev-parse", "HEAD"), head)
        self.assertEqual(Path("a.py").read_bytes(), b"x = 1\n")
        self.assertEqual(Path("mine.py").read_bytes(), b"x = 1\nmine = True\n")

    def test_undo_refuses_when_the_file_changed_since(self):
        print("\n  ▶ TestOnlyTheEditIsCommitted.test_undo_refuses_when_the_file_changed_since")
        self._edit("mine.py")
        head = self.git("rev-parse", "HEAD")
        Path("a.py").write_bytes(b"x = 1\nmine = True\n")
        self._edit("a.py")
        Path("a.py").write_bytes(b"x = 2\nmine = 'more'\n")
        self.assertFalse(self._undo())
        self.assertIn("a.py", self.printed)
        self.assertEqual(self.git("rev-parse", "HEAD"), head)
        self.assertEqual(Path("a.py").read_bytes(), b"x = 2\nmine = 'more'\n")

    def test_brackets_in_a_name_are_not_a_pattern(self):
        print("\n  ▶ TestOnlyTheEditIsCommitted.test_brackets_in_a_name_are_not_a_pattern")
        # A Next.js route: as a git pattern "[id].py" is also "i.py" and "d.py".
        for name in ("[id].py", "i.py"):
            Path(name).write_bytes(b"x = 1\n")
        self._quiet(git_manager.auto_commit, ["[id].py"], "Add a route")
        self.assertEqual(self._committed(), ["[id].py"])
        self.assertEqual(self.git("status", "--porcelain"), "?? i.py")

    def test_no_change_is_no_commit(self):
        print("\n  ▶ TestOnlyTheEditIsCommitted.test_no_change_is_no_commit")
        # True would let the affected tests offer to revert "the last commit", an older one.
        self.assertFalse(self._quiet(git_manager.auto_commit, ["a.py"], "Nothing"))
        Path("mine.py").write_bytes(b"x = 'mine'\n")
        self.assertFalse(self._quiet(git_manager.auto_commit, [], "Nothing named"))
        self.assertEqual(self.git("log", "--format=%s"), "init")

    def test_agent_edit_of_a_dirty_file_can_be_undone(self):
        print("\n  ▶ TestOnlyTheEditIsCommitted.test_agent_edit_of_a_dirty_file_can_be_undone")
        from llm_light import llm
        Path("a.py").write_bytes(b"x = 1\nmine = True\n")
        before = llm._git_modified_snapshot()
        Path("a.py").write_bytes(b"x = 2\nmine = True\n")
        Path("sub/b.py").write_bytes(b"x = 2\n")
        self._quiet(llm._handle_agent_edits, before, "Set x", auto_apply=True)
        self.assertEqual(self._committed(), ["sub/b.py"])
        self.assertTrue(self._undo(), self.printed)
        self.assertEqual(Path("a.py").read_bytes(), b"x = 1\nmine = True\n")
        self.assertEqual(Path("sub/b.py").read_bytes(), b"x = 1\n")

    def test_agent_rename_is_committed_whole(self):
        print("\n  ▶ TestOnlyTheEditIsCommitted.test_agent_rename_is_committed_whole")
        from llm_light import llm
        before = llm._git_modified_snapshot()
        self.git("mv", "a.py", "c.py")
        self._quiet(llm._handle_agent_edits, before, "Rename a", auto_apply=True)
        self.assertEqual(self.git("status", "--porcelain"), "")
        self.assertEqual(self.git("ls-files").split(), ["c.py", "mine.py", "sub/b.py"])

    def test_rewind_takes_back_an_uncommitted_edit(self):
        print("\n  ▶ TestOnlyTheEditIsCommitted.test_rewind_takes_back_an_uncommitted_edit")
        from llm_light import commands, state
        Path("mine.py").write_bytes(b"x = 1\nmine = True\n")
        saved = (list(state.conversation_history), state.turn_count, list(state.checkpoints))
        try:
            state.checkpoints[:] = [commands.checkpoint("set x")]
            self._edit("a.py", "mine.py")
            with patch("llm_light.session.save"):
                said = commands.rewind(0)
        finally:
            state.conversation_history[:], state.turn_count, state.checkpoints[:] = saved
        self.assertIn("Rewound", said)
        self.assertEqual(Path("a.py").read_bytes(), b"x = 1\n")
        self.assertEqual(Path("mine.py").read_bytes(), b"x = 1\nmine = True\n")

    def test_undo_of_the_first_commit_says_why_not(self):
        print("\n  ▶ TestOnlyTheEditIsCommitted.test_undo_of_the_first_commit_says_why_not")
        self.git("commit", "-q", "--amend", "-m", "Claude: init")
        self.assertFalse(self._undo())
        self.assertIn("first commit", self.printed)


class TestInASubdirectory(_RepoCase):
    """git status names files from the top of the repository. Started below it,
    llm_light took them as its own paths: it called every agent edit "deleted by
    the agent" and committed none."""

    def setUp(self):
        super().setUp()
        os.chdir("sub")

    def test_names_are_relative_to_the_current_directory(self):
        print("\n  ▶ TestInASubdirectory.test_names_are_relative_to_the_current_directory")
        Path("b.py").write_bytes(b"x = 2\n")
        Path("../a.py").write_bytes(b"x = 2\n")
        self.assertEqual(sorted(git_manager.get_modified_files()), ["../a.py", "b.py"])

    def test_agent_edits_are_committed(self):
        print("\n  ▶ TestInASubdirectory.test_agent_edits_are_committed")
        from llm_light import llm
        before = llm._git_modified_snapshot()
        Path("b.py").write_bytes(b"x = 2\n")
        self._quiet(llm._handle_agent_edits, before, "Set x", auto_apply=True)
        self.assertNotIn("deleted", self.printed)
        self.assertEqual(self._committed(), ["sub/b.py"])

    def test_changed_since_a_commit(self):
        print("\n  ▶ TestInASubdirectory.test_changed_since_a_commit")
        tree = git_manager.tree_state()
        self._edit("b.py")
        self.assertEqual(self._committed(), ["sub/b.py"])
        self.assertEqual(git_manager.changed_since(tree), ["b.py"])


class TestThroughALink(_RepoCase):
    """git names the repository by its real path. Reached through a junction, or a short
    name such as RUNNER~1, every file looked as if it were outside it: nothing was
    committed, so /undo had nothing to take back. (On POSIX the current directory is
    always the real path, so there this pins what already worked.)"""

    def setUp(self):
        super().setUp()
        self.link = self.tmpdir + "-link"
        self._link(self.tmpdir, self.link)
        os.chdir(self.link)

    def tearDown(self):
        os.chdir(self.orig)
        for link in (self.link, self.link + "-sub"):
            if os.path.lexists(link):
                os.rmdir(link) if os.name == "nt" else os.unlink(link)
        super().tearDown()

    @staticmethod
    def _link(target, link):
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(target, link)
        else:
            os.symlink(target, link)

    def test_the_edit_is_committed_and_undone(self):
        print("\n  ▶ TestThroughALink.test_the_edit_is_committed_and_undone")
        self._edit("a.py", "sub/b.py")
        self.assertEqual(self._committed(), ["a.py", "sub/b.py"], self.printed)
        self.assertTrue(self._undo(), self.printed)
        self.assertEqual(Path("a.py").read_bytes(), b"x = 1\n")

    def test_the_users_changes_are_seen(self):
        print("\n  ▶ TestThroughALink.test_the_users_changes_are_seen")
        Path("a.py").write_bytes(b"x = 1\nmine = True\n")
        self.assertEqual(git_manager.uncommitted(["a.py", "sub/b.py"]), {"a.py"})

    def test_a_link_to_a_directory_below_the_top(self):
        print("\n  ▶ TestThroughALink.test_a_link_to_a_directory_below_the_top")
        self._link(os.path.join(self.tmpdir, "sub"), self.link + "-sub")
        os.chdir(self.link + "-sub")
        Path("b.py").write_bytes(b"x = 5\n")
        self.assertEqual(git_manager.get_modified_files(), ["b.py"])


class TestUndoWithoutARepository(unittest.TestCase):

    def test_undo_restores_the_files(self):
        print("\n  ▶ TestUndoWithoutARepository.test_undo_restores_the_files")
        import io
        import tempfile
        import llm_light.state as state
        from llm_light.editor import apply_edits
        orig = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            state.uncommitted_edits.clear()
            try:
                Path("a.py").write_bytes(b"x = 1\n")
                with patch("sys.stdout", io.StringIO()), \
                     patch.object(git_manager, "is_git_repo", return_value=False), \
                     patch.object(git_manager, "head_commit", return_value=None):
                    apply_edits([{"type": "edit", "path": "a.py", "search": "x = 1\n", "replace": "x = 2\n"},
                                 {"type": "new", "path": "pkg/new.py", "content": "y = 1\n"}], auto_apply=True)
                    self.assertTrue(Path("pkg/new.py").exists())
                    self.assertTrue(git_manager.undo_last_commit())
                self.assertEqual(Path("a.py").read_bytes(), b"x = 1\n")
                self.assertFalse(Path("pkg/new.py").exists())
            finally:
                os.chdir(orig)
                state.uncommitted_edits.clear()


if __name__ == "__main__":
    unittest.main()
