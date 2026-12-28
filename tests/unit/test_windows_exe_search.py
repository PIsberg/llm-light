"""On Windows a bare command name must not resolve to a file in the project.

CreateProcess, cmd.exe and shutil.which all search the current directory first unless
NoDefaultCurrentDirectoryInExePath is set. llm_light runs in whatever repository the
user cloned, and calls `git` while indexing, before any prompt.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent

pytestmark = pytest.mark.skipif(os.name != "nt", reason="the search order is a Windows rule")

_PROBE = """
import shutil, subprocess, sys
sys.path.insert(0, {root!r})
import llm_light
print("which:", shutil.which("git"))
print("list:", subprocess.run(["git", "--version"], capture_output=True, text=True).stdout.strip())
print("shell:", subprocess.run("git --version", shell=True, capture_output=True, text=True).stdout.strip())
"""


def test_a_git_exe_in_the_project_does_not_run(tmp_path):
    # whoami --version fails with no stdout, so only the real git prints a version.
    shutil.copy(Path(os.environ["SystemRoot"], "System32", "whoami.exe"), tmp_path / "git.exe")
    env = {k: v for k, v in os.environ.items() if k.lower() != "nodefaultcurrentdirectoryinexepath"}
    out = subprocess.run([sys.executable, "-c", _PROBE.format(root=str(ROOT))], cwd=tmp_path, env=env,
                         capture_output=True, text=True, timeout=120).stdout
    assert "list: git version" in out, out
    assert "shell: git version" in out, out
    assert str(tmp_path).lower() not in out.lower() and "which: .\\" not in out, out
