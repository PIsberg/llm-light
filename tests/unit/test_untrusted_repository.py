"""A repository llm_light is started in is not trusted to run programs."""

import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from llm_light import commands, editor, executor, git_manager, llm, skeleton


def _git(*args):
    subprocess.run(["git", *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _git("init", "-q")
    _git("config", "user.email", "t@example.com")
    _git("config", "user.name", "t")
    Path("a.py").write_bytes(b"x = 1\n")
    Path("README.md").write_bytes(b"# r\n")
    _git("add", "a.py", "README.md")
    _git("commit", "-qm", "init")
    return tmp_path


def test_no_git_call_runs_the_repositorys_fsmonitor(repo):
    marker = repo.parent / (repo.name + "-ran")
    script = repo / ".git" / "fsmon.sh"
    script.write_bytes(f"#!/bin/sh\necho ran > '{marker.as_posix()}'\n".encode())
    script.chmod(0o755)
    _git("config", "core.fsmonitor", script.as_posix())
    Path("a.py").write_bytes(b"x = 2\n")
    assert git_manager.get_modified_files() == ["a.py"]
    assert git_manager.uncommitted(["a.py"]) == {"a.py"}
    assert skeleton._tracked_md() == {"README.md"}
    assert git_manager.auto_commit(["a.py"], "Set x")
    assert git_manager.undo_last_commit()
    assert not marker.exists()


def test_no_diff_runs_a_program_the_repository_names(repo, capsys):
    marker = repo.parent / (repo.name + "-ran")
    script = repo / ".git" / "differ.sh"
    script.write_bytes(f"#!/bin/sh\necho ran > '{marker.as_posix()}'\n".encode())
    script.chmod(0o755)
    _git("config", "diff.external", script.as_posix())
    _git("config", "diff.mine.textconv", script.as_posix())
    Path(".git/info/attributes").write_bytes(b"*.txt diff=mine\n")
    Path("b.txt").write_bytes(b"1\n")
    _git("add", "b.txt")
    _git("commit", "-qm", "b")
    Path("a.py").write_bytes(b"x = 2\n")
    Path("b.txt").write_bytes(b"2\n")
    commands.diff_command()
    assert "x = 2" in capsys.readouterr().out and not marker.exists()
    assert "+x = 2" in commands.review_prompt("")[1] and not marker.exists()
    assert llm._commit_agent_edits(["a.py", "b.txt"], "Set x", auto_apply=True)
    assert "x = 2" in capsys.readouterr().out and not marker.exists()


_TARGETS = [".git/hooks/pre-commit", ".GIT/config", "./.git/config", "vendor/lib/.git/config", ".git"]
if os.name == "nt":  # names Windows reads as .git
    _TARGETS += [".git./config", ".git /config", ".git::$INDEX_ALLOCATION/config", "GIT~1/config"]


@pytest.mark.parametrize("target", _TARGETS)
def test_an_edit_may_not_write_to_git_itself(repo, target):
    with pytest.raises(ValueError):
        editor._safe_target(target)


@pytest.mark.parametrize("target", [".gitignore", ".github/workflows/ci.yml", "docs/git/x.md", "a.git.py"])
def test_an_edit_may_write_files_with_similar_names(repo, target):
    assert editor._safe_target(target) == (repo / target).resolve()


def test_a_new_file_block_for_a_hook_writes_nothing(repo, capsys):
    editor.apply_edits([{"type": "new", "path": ".git/hooks/pre-commit", "content": "echo hi\n"}],
                       auto_apply=True)
    assert not (repo / ".git" / "hooks" / "pre-commit").exists()


def test_no_model_may_run_code_of_its_own():
    for cached in (True, False):
        with patch("llm_light.executor._check_model_cached", return_value=cached), \
             patch("llm_light.executor.SentenceTransformer") as load:
            load.return_value = MagicMock()
            executor._load_embedding_model("all-MiniLM-L6-v2", quiet=True)
        assert not load.call_args.kwargs.get("trust_remote_code")


def test_the_windows_clipboard_program_is_named_by_its_full_path(monkeypatch):
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    with patch.object(commands.sys, "platform", "win32"):
        argv = commands._clipboard_command()
    assert argv == [os.path.join(r"C:\Windows", "System32", "clip.exe")]
