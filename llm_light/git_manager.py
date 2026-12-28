"""
Git repository management for llm_light.

Handles automatic committing of AI-generated changes with user-friendly undo.
"""

import re
import subprocess
import os
import posixpath
from pathlib import Path
from typing import Dict, Iterable, Optional, List, Set, Tuple
import llm_light.state as state
from llm_light.ui import _T_EDIT, _T_ERR, _T_SYS, _ANSI_GREEN, _ANSI_RED, _ANSI_RESET, _ANSI_DIM, _ANSI_BOLD


# core.fsmonitor names a program git runs to learn what changed: not one a repository chose.
_GIT = ["git", "-c", "core.fsmonitor=false"]
# A diff to show or send, for the same reason without the programs diff.external and
# diff.<driver>.textconv name.
DIFF = ("diff", "--no-ext-diff", "--no-textconv")


def _run_git(*args: str, strip: bool = True, stdin: Optional[str] = None) -> Tuple[str, int]:
    """
    Run a git command and return (stdout, returncode).
    
    Args:
        *args: Git subcommand and arguments.
        strip: strip the output; off for output whose leading space matters.
        stdin: text for the command's input.
        
    Returns:
        Tuple of (command output, return code).
    """
    try:
        result = subprocess.run(
            _GIT + list(args),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            **({} if stdin is None else {"input": stdin}),
        )
        out = result.stdout or ""
        return (out.strip() if strip else out), result.returncode
    except FileNotFoundError:
        return "", 127  # git not found


def is_git_repo() -> bool:
    """
    Check if the current directory is a git repository.
    
    Returns:
        True if we're in a git repo, False otherwise.
    """
    _, code = _run_git("rev-parse", "--git-dir")
    return code == 0


def get_git_root(path: Optional[Path] = None) -> Optional[Path]:
    """
    Get the root directory of the git repository for the given path (or CWD).
    
    Returns:
        Path to git root, or None if not in a git repo.
    """
    folder = path.parent if path else Path(".")
    while not folder.is_dir() and folder != folder.parent:
        folder = folder.parent  # a file about to be made in a new directory
    stdout, code = _run_git("-C", str(folder), "rev-parse", "--show-toplevel")
    if code == 0:
        return Path(stdout)
    return None


def _from_root(path: str, root: Path) -> str:
    """A file as git names it from the top of its repository. Both by their real path, as
    git gives the top: through a junction, or a short name such as RUNNER~1, the file would
    look as if it were outside. A link that is itself the file is not followed."""
    folder, name = os.path.split(os.path.abspath(path))
    return os.path.relpath(os.path.join(os.path.realpath(folder), name), os.path.realpath(root))


def _cwd_in_repo() -> str:
    """The current directory seen from the top of its repository, "" at the top."""
    cwd = Path.cwd().resolve()
    for top in (cwd, *cwd.parents):
        if (top / ".git").exists():
            path = cwd.relative_to(top).as_posix()
            return "" if path == "." else path
    return ""


def _from_cwd(path: str, prefix: str) -> str:
    """A path git gives from the top of the repository, as seen from the current directory."""
    if not prefix:
        return path
    if path.startswith(prefix + "/"):
        return path[len(prefix) + 1:]
    return posixpath.relpath(path, prefix)


def _status_records(stdout: str) -> List[Tuple[str, str, str]]:
    """(status, path, the path it was renamed or copied from) for each -z record."""
    found, records, i = [], stdout.split("\0"), 0
    while i < len(records):
        record = records[i]
        i += 1
        if len(record) < 4:
            continue
        source = ""
        if "R" in record[:2] or "C" in record[:2]:
            source = records[i] if i < len(records) else ""
            i += 1
        found.append((record[:2], record[3:], source))
    return found


def get_modified_files(rename_sources: bool = False) -> List[str]:
    """
    Get list of modified/staged files in the repository, relative to the
    current directory, which may be below the top of it.

    Args:
        rename_sources: also list the old path of a renamed file.
    """
    # -z: records end in NUL and paths are never quoted. Plain --porcelain
    # quotes a path with a space or a non-ASCII character ("my file.py",
    # "caf\303\251.py"), and without --untracked-files=all a new directory
    # is one entry ("newpkg/"); neither string is a file name (#269).
    stdout, code = _run_git("status", "--porcelain", "-z", "--untracked-files=all", strip=False)
    if code != 0:
        return []

    prefix = _cwd_in_repo()
    files = []
    for status, path, source in _status_records(stdout):
        files.append(_from_cwd(path, prefix))
        if rename_sources and "R" in status and source:
            files.append(_from_cwd(source, prefix))
    return files


def uncommitted(paths: Iterable[str]) -> Set[str]:
    """Those of `paths` that differ from the last commit: changed, staged, or files git
    does not know. Asked before an edit, it says which files hold the user's own work."""
    found = set()
    for root, files in _by_root(paths).items():
        names = {os.path.normcase(_from_root(f, root)): f for f in files}
        stdout, code = _run_git("--literal-pathspecs", "-C", str(root), "status", "--porcelain", "-z",
                                "--untracked-files=all", "--", *(_from_root(f, root) for f in files),
                                strip=False)
        if code != 0:
            continue
        for _status, path, _source in _status_records(stdout):
            name = names.get(os.path.normcase(path.replace("/", os.sep)))
            if name is not None:
                found.add(name)
    return found


def _by_root(paths: Iterable[str]) -> Dict[Path, List[str]]:
    """The files of each repository they are in; one outside every repository is left out."""
    roots, known = {}, {}
    for f in paths:
        folder = Path(f).parent
        if folder not in known:
            known[folder] = get_git_root(Path(f))
        if known[folder]:
            roots.setdefault(known[folder], []).append(f)
    return roots


def tree_state() -> Optional[dict]:
    """HEAD and each dirty file's size and mtime, for changed_since(). None outside a
    git repository, where there is no cheap way to tell what changed."""
    if not is_git_repo():
        return None
    files = {}
    for path in get_modified_files():
        try:
            stat = Path(path).stat()
            files[path] = (stat.st_size, stat.st_mtime_ns)
        except OSError:
            files[path] = None  # deleted
    return {"head": head_commit(), "files": files}


def changed_since(before: Optional[dict]) -> Optional[List[str]]:
    """Files that differ from the tree_state() `before`, or None if that cannot be
    told: outside a repository, or after HEAD moved in a way git cannot diff."""
    now = tree_state()
    if before is None or now is None:
        return None
    changed = {path for path in before["files"].keys() | now["files"].keys()
               if before["files"].get(path, "absent") != now["files"].get(path, "absent")}
    if before["head"] != now["head"]:
        if not before["head"] or not now["head"]:
            return None
        stdout, code = _run_git("diff", "--name-only", "-z", before["head"], now["head"], strip=False)
        if code != 0:
            return None
        prefix = _cwd_in_repo()
        changed.update(_from_cwd(path, prefix) for path in stdout.split("\0") if path)
    return sorted(changed)


def get_last_commit_message() -> Optional[str]:
    """
    Get the message of the last commit.
    
    Returns:
        Last commit message, or None if no commits exist.
    """
    stdout, code = _run_git("log", "-1", "--pretty=%B")
    if code == 0 and stdout:
        return stdout
    return None


def auto_commit(
    edited_files: List[str],
    explanation: str = "",
    auto: bool = True,
    left_out: Optional[List[str]] = None,
) -> bool:
    """
    Commit these files, and nothing else, with a descriptive message.
    Handles multiple git repositories if files are spread across them.

    Other staged work stays staged. Returns True when a commit was made for
    every repository; the files that are in none are added to `left_out`.
    """
    left_out = [] if left_out is None else left_out
    roots = _by_root(edited_files)
    left_out += [f for f in edited_files if not any(f in files for files in roots.values())]
    success = bool(roots)
    for root, files in roots.items():
        if not _commit_one_root(root, files, explanation, left_out):
            success = False
    return success


def _git_error(*args: str) -> Tuple[int, str]:
    """Run git; (return code, what it said on failure: stderr, else stdout)."""
    try:
        result = subprocess.run(_GIT + list(args), capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return 127, "git not found"
    return result.returncode, (result.stderr or result.stdout or "").strip()


def _show_git_error(message: str) -> None:
    for line in message.splitlines()[:12]:
        print(f"    {_ANSI_DIM}{line}{_ANSI_RESET}")


def _commit_one_root(root: Path, files: List[str], explanation: str, left_out: List[str]) -> bool:
    """Commit these files of one repository.

    An ignored file among them is left out with a note. If staging or the
    commit fails (a pre-commit hook, say), git's message is shown and what this
    call staged is unstaged again, so the edit stays a plain working-tree change
    (#276).
    """
    # A name is a name, not a pattern: "[id].tsx" would also take "i.tsx".
    git = ["--literal-pathspecs", "-C", str(root)]
    staged: List[str] = []

    def unstage():
        if staged:
            code, _ = _git_error(*git, "reset", "-q", "--", *staged)
            if code != 0:  # no HEAD yet: nothing to reset to
                _git_error(*git, "rm", "-q", "--cached", "--", *staged)

    kept = []
    for f in files:
        rel_f = _from_root(f, root)
        code, message = _git_error(*git, "add", "--", rel_f)
        if code != 0 and not os.path.lexists(f):  # the old name of a file git already renamed
            gone, _ = _git_error(*git, "diff", "--cached", "--quiet", "--", rel_f)
            code = 0 if gone == 1 else code
        if code == 0:
            staged.append(rel_f)
            kept.append(f)
            continue
        ignored, _ = _git_error("-C", str(root), "check-ignore", "-q", "--", rel_f)
        if ignored == 0:
            print(f"{_T_EDIT} {f} is ignored by git: edited, not committed")
            left_out.append(f)
            continue
        print(f"{_T_ERR} Failed to stage {f} (root: {root}):")
        _show_git_error(message)
        unstage()
        left_out += [name for name in files if name not in left_out]
        return False

    # False when every file is ignored or as it was: the caller must not offer
    # to revert "the last commit", which would be an older one.
    if not staged or _git_error(*git, "diff", "--cached", "--quiet", "--", *staged)[0] == 0:
        return False

    subject = _commit_subject(explanation)
    commit_msg = subject + "\n\n" + "\n".join(f"- {name}" for name in staged)

    # --only takes these files and leaves whatever else the user has staged.
    code, message = _git_error(*git, "commit", "-m", commit_msg, "--only", "--", *staged)
    if code != 0:
        print(f"{_T_ERR} Failed to create commit in {root}; the edit is on disk, uncommitted:")
        _show_git_error(message)
        unstage()
        left_out += kept
        return False

    n = f" ({len(kept)} file{'s' if len(kept) != 1 else ''})"
    print(f"{_T_EDIT} {_ANSI_GREEN}Committed{_ANSI_RESET} ({os.path.basename(root)}): {subject}{n}")
    return True


COMMIT_PREFIX = "Claude: "
_SUBJECT_MAX = 72


_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MD_EMPHASIS = re.compile(r"(\*\*|__)(.+?)\1|(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])|(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)")
_MD_LINE_MARK = re.compile(r"^(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s*)")


def _plain_text(line: str) -> str:
    """A markdown line as plain text: the explanation is the model's reply,
    and a commit subject should not carry backticks or ** markers."""
    line = _MD_LINE_MARK.sub("", line.strip())
    line = _MD_LINK.sub(r"\1", line)
    line = _MD_EMPHASIS.sub(lambda m: m.group(2) or m.group(3) or m.group(4), line)
    return line.replace("`", "")


def _commit_subject(explanation: str) -> str:
    """First line of the explanation, cut at a word boundary to fit 72 chars."""
    first = " ".join(_plain_text((explanation or "").strip().split("\n")[0]).split())
    first = first or "Applied AI-generated changes"
    room = _SUBJECT_MAX - len(COMMIT_PREFIX)
    if len(first) > room:
        head = first[:room - 1]
        cut = head.rsplit(" ", 1)[0] if " " in head else head
        first = cut.rstrip(" ,.;:") + "…"
    return COMMIT_PREFIX + first


# --- edits that were not committed ----------------------------------------------
#
# An edit of a file that holds the user's own uncommitted work is written but not
# committed: a commit would mix the two, and undoing it would delete the user's part.
# What such a file held before and after is kept for the session instead.

_UNCOMMITTED_KEEP = 50


def file_bytes(path: str) -> Optional[bytes]:
    """What the file holds, or None when there is none."""
    try:
        return Path(path).read_bytes()
    except OSError:
        return None


def remember_uncommitted(files: Dict[str, tuple], committed: bool) -> None:
    """Keep {path: (bytes before, bytes after)} of an edit for /undo and /rewind, None
    standing for no file. committed: the edit's other files are in the last commit."""
    files = {p: v for p, v in files.items() if v[0] != v[1]}
    if not files:
        return
    edits = state.uncommitted_edits
    edits.append({"seq": edit_seq() + 1, "names": sorted(files), "head": head_commit(), "committed": committed,
                  "files": {str(Path(p).resolve()): v for p, v in files.items()}})
    del edits[:-_UNCOMMITTED_KEEP]


def edit_seq() -> int:
    """The number of the newest uncommitted edit; a checkpoint keeps it for /rewind."""
    return state.uncommitted_edits[-1]["seq"] if state.uncommitted_edits else 0


def uncommitted_edit() -> Optional[dict]:
    """The newest edit, if it was not committed: no commit came after it."""
    if not state.uncommitted_edits:
        return None
    edit = state.uncommitted_edits[-1]
    return edit if edit["head"] == head_commit() else None


def _changed_since_edit(edit: dict) -> List[str]:
    return [path for path, (_before, after) in edit["files"].items() if file_bytes(path) != after]


def _restore(edit: dict) -> None:
    for path, (before, _after) in edit["files"].items():
        if before is None:
            Path(path).unlink(missing_ok=True)
        else:
            Path(path).write_bytes(before)
    state.uncommitted_edits.remove(edit)


def take_back_since(seq: int) -> List[str]:
    """Take back the uncommitted edits after number `seq`, newest first. Returns the files
    left as they are because they changed since."""
    kept = []
    for edit in reversed([e for e in state.uncommitted_edits if e["seq"] > seq]):
        changed = _changed_since_edit(edit)
        if changed:
            kept += changed
            state.uncommitted_edits.remove(edit)
        else:
            _restore(edit)
    return sorted({os.path.basename(p) for p in kept})


def undo_last_commit() -> bool:
    """
    Undo Claude's last edit: its commit (reset_keep), and what it wrote
    without committing it.

    Returns:
        True if undo succeeded, False otherwise.
    """
    edit = uncommitted_edit()
    if edit is None:
        return _undo_commit()
    changed = _changed_since_edit(edit)
    if changed:
        print(f"{_T_ERR} Failed to undo: {', '.join(os.path.basename(p) for p in changed)} "
              f"changed since that edit")
        return False
    if edit["committed"] and not _undo_commit():
        return False
    _restore(edit)
    print(f"{_T_EDIT} {_ANSI_GREEN}Undone{_ANSI_RESET}: the uncommitted edit to {', '.join(edit['names'])}")
    return True


def _undo_commit() -> bool:
    if not is_git_repo():
        print(f"{_T_ERR} Not in a git repository")
        return False
    
    last_msg = get_last_commit_message()
    if not last_msg or not last_msg.startswith(COMMIT_PREFIX):
        # Never rewind a commit the user made on top of Claude's.
        print(f"{_T_ERR} Last commit was not made by Claude; nothing undone")
        return False

    # Get commit hash before reset
    stdout, code = _run_git("rev-parse", "HEAD")
    if code != 0:
        print(f"{_T_ERR} Failed to get commit hash")
        return False
    commit_hash = stdout[:7] if stdout else "??????"

    _, code = _run_git("rev-parse", "--verify", "-q", "HEAD~1")
    if code != 0:
        print(f"{_T_ERR} Failed to undo: {commit_hash} is the repository's first commit")
        return False

    if not reset_keep("HEAD~1"):
        print(f"{_T_ERR} Failed to undo: files in that commit have uncommitted edits")
        return False
    
    # The subject only: the body lists the files, one per line.
    subject = last_msg.strip().splitlines()[0]
    msg_display = f" ({subject})"
    print(f"{_T_EDIT} {_ANSI_GREEN}Undone{_ANSI_RESET}: {commit_hash}{msg_display}")
    return True


def head_commit() -> Optional[str]:
    """The full SHA of HEAD, or None outside a repository or before the first commit."""
    stdout, code = _run_git("rev-parse", "HEAD")
    return stdout.strip() if code == 0 and stdout.strip() else None


def subjects_since(commit: str) -> Optional[List[str]]:
    """Subjects of the commits after `commit` up to HEAD, newest first; None if
    `commit` is not an ancestor of HEAD (history was rewritten since)."""
    _, code = _run_git("merge-base", "--is-ancestor", commit, "HEAD")
    if code != 0:
        return None
    stdout, code = _run_git("log", "--format=%s", f"{commit}..HEAD")
    if code != 0:
        return None
    return [line for line in stdout.splitlines() if line.strip()]


def reset_keep(commit: str) -> bool:
    """git reset --keep, not --hard: it leaves the user's uncommitted work alone, and
    refuses, changing nothing, if a file it would reset has uncommitted edits. git clears
    the index with it, so what the user had staged is staged again."""
    listed, code = _run_git("diff", "--cached", "--name-only", "--no-renames", "-z", "HEAD", strip=False)
    staged = {p for p in listed.split("\0") if p} if code == 0 else set()
    tree = ""
    if staged:
        reset, _ = _run_git("diff", "--name-only", "--no-renames", "-z", commit, "HEAD", strip=False)
        staged -= set(reset.split("\0"))  # a file both would change: the reset has it
        tree, code = _run_git("write-tree")
        if code != 0:
            tree = ""  # an unfinished merge: there is no index to write
    _, code = _run_git("reset", "--keep", commit)
    if code != 0:
        return False
    root = get_git_root()
    if staged and tree and root is not None:
        _run_git("-C", str(root), "--literal-pathspecs", "restore", "--staged", f"--source={tree}",
                 "--pathspec-from-file=-", "--pathspec-file-nul", stdin="\0".join(sorted(staged)))
    return True


def get_commit_history(n: int = 5) -> List[str]:
    """
    Get recent commit messages for reference.
    
    Args:
        n: Number of commits to retrieve.
        
    Returns:
        List of recent commit messages.
    """
    if not is_git_repo():
        return []
    
    stdout, code = _run_git("log", f"-{n}", "--oneline")
    if code == 0:
        return stdout.splitlines()
    return []
