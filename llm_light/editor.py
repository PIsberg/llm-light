import sys
import os
import re
import unicodedata
import difflib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from llm_light.ui import _T_EDIT, _T_ERR, _ANSI_CYAN, _ANSI_GREEN, _ANSI_RED, _ANSI_BOLD, _ANSI_DIM, _ANSI_RESET, show_diff, ToolExecutionManager, choose
import llm_light.state as state
from llm_light.linter import _lint_content
from llm_light import git_manager, permissions
from llm_light.edit_blocks import scan

def _prompt_approval(n: int) -> bool:
    """Ask before applying edits, with the inline menu under the diff.

    "Don't ask again" holds for these edits for the rest of the session
    (state.auto_approve_edits); it does not cover agent commits.
    """
    if state.auto_approve_edits:
        return True
    choice = choose(
        f"Apply {n} change{'s' if n != 1 else ''}?",
        [("yes", "Yes"),
         ("always", "Yes, and don't ask again this session"),
         ("no", "No, discard")],
    )
    if choice == "always":
        state.auto_approve_edits = True
    return choice in ("yes", "always")


def parse_edit_blocks(text):
    """The edits in a reply: "edit" (search, replace), "new" (content), or "malformed"
    (error) for a block that cannot be read, which apply_edits reports for the retry."""
    return [e for block in scan(text) for e in block.edits]


def _is_git_dir(part):
    """Whether a path component is git's own directory, by any name a file system takes for
    it: another case, a character that does not show, and on Windows a trailing dot or
    space, a stream suffix or the short name."""
    name = "".join(c for c in part if unicodedata.category(c) != "Cf")
    if os.name == "nt":
        name = name.split(":")[0].rstrip(" .")
        if re.fullmatch(r"git~\d+", name, re.IGNORECASE):
            return True
    return name.lower() == ".git"


def _safe_target(path_str):
    """Resolve an edit target and confirm it stays inside the project root.

    Claude-authored paths are untrusted: content in indexed files can steer
    the model (prompt injection), so a reply could carry an absolute path or
    a '../' escape. parse_edit_blocks only strips leading separators — it does
    not stop traversal. Reject anything that resolves outside the cwd.
    """
    root = Path.cwd().resolve()
    candidate = (root / path_str).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        raise ValueError(
            f"Refusing to touch '{path_str}': path resolves outside the project root"
        )
    # Inside the project, but git runs programs its files name (hooks, config).
    if any(_is_git_dir(part) for part in (*re.split(r"[\\/]", str(path_str)), *candidate.relative_to(root).parts)):
        raise ValueError(f"Refusing to touch '{path_str}': it belongs to git")
    return candidate


def _read_text(p):
    """A file's text as stored: its own line endings, and any byte that is not
    UTF-8 kept as a surrogate escape, so writing it back with _encode changes
    nothing the edit did not name (#265)."""
    return p.read_bytes().decode("utf-8", errors="surrogateescape")


def _encode(text):
    return text.encode("utf-8", errors="surrogateescape")


def _printable(text):
    """Text safe to print, lint or send: an undecodable byte becomes U+FFFD."""
    return _encode(text).decode("utf-8", errors="replace")


class EditError(str):
    """An error message that knows the file it is about, for the correction request."""

    def __new__(cls, path, text):
        error = super().__new__(cls, text)
        error.path = path
        return error


def _uses_crlf(text):
    crlf = text.count("\r\n")
    return crlf > text.count("\n") - crlf


def _resolve_new_content(edit, current=None):
    """Return (old, new) text for one edit block.

    `current` is the file's text after the earlier blocks of the same reply
    (apply_edits passes it); without it the file is read from disk. SEARCH and
    REPLACE come with LF endings; a file that uses CRLF gets CRLF.
    """
    p = _safe_target(edit["path"])
    if edit["type"] == "malformed":
        raise ValueError(f"cannot read the edit block: {edit['error']}")
    if current is None:
        current = _read_text(p) if p.exists() else None
    if edit["type"] == "new":
        old, new = current or "", edit["content"]
        if old and edit.get("markers"):
            raise ValueError("cannot read the edit block: text before <<<<<<< SEARCH; "
                             "the marker must be the first line of the block")
        if old.strip() and not new.strip():
            raise ValueError("the block is empty and the file is not; use SEARCH/REPLACE to remove text")
        if _uses_crlf(old):
            new = new.replace("\r\n", "\n").replace("\n", "\r\n")
        return old, new
    if not edit["search"].strip():
        # An empty SEARCH is how some models write a new file.
        if (current or "").strip():
            raise ValueError("SEARCH is empty; quote the lines to replace")
        return current or "", edit["replace"]
    if current is None:
        raise FileNotFoundError(f"File not found: {edit['path']}")
    return current, _apply_change(edit, current, p)


def _apply_change(edit, old, p):
    """The file's text with SEARCH replaced by REPLACE.

    SEARCH must be whole lines, and match in one place. Each step below is tried only
    when the one before found nothing, and none of them guesses (#261):

    1. the same lines;
    2. the same without the blank lines around SEARCH;
    3. the same up to indentation, which the new lines take from the file;
    4. the same as 3 in the file without its comments, which is how retrieval sends code
       (#290). The comments stay; a change that would drop one is refused.
    """
    raw = old.split("\n")
    ends_in_newline = raw[-1] == ""
    if ends_in_newline:
        raw.pop()
    lines = [l[:-1] if l.endswith("\r") else l for l in raw]
    eol = "\r" if _uses_crlf(old) else ""

    # Several ======= lines: the longest SEARCH the file has is the one that was meant.
    found = error = None
    for search, replace in reversed(edit.get("splits") or [(edit["search"], edit["replace"])]):
        try:
            found = _find_change(_split_lines(search), _split_lines(replace), lines, edit["path"], p)
        except ValueError as e:
            error = error or e
        if found:
            break
    if error and not found:
        raise error
    if not found:
        s_lines = _trim_pair(_split_lines(edit["search"]), [])[0]
        raise ValueError(
            f"SEARCH block not found in {edit['path']}: it must be whole lines that match the file "
            f"exactly (only indentation and comments may differ).{_hint(p, _nearest_text(s_lines, lines))}")

    start, end, new_lines = found
    out = raw[:start]
    # A line the change keeps comes back as its index, so its own line ending stays.
    out += [raw[l] if isinstance(l, int) else l + eol for l in new_lines]
    out += raw[end:]
    if not out:
        return ""
    if end == len(raw) and not ends_in_newline and out[-1].endswith("\r"):
        out[-1] = out[-1][:-1]
    return "\n".join(out) + ("\n" if ends_in_newline else "")


def _split_lines(text):
    lines = text.replace("\r\n", "\n").split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines


def _trim_pair(search, replace):
    """Both without SEARCH's outer blank lines; REPLACE loses at most as many."""
    search, replace = list(search), list(replace)
    for at in (0, -1):
        while search and not search[at].strip():
            search.pop(at)
            if replace and not replace[at].strip():
                replace.pop(at)
    return search, replace


def _find_change(search, replace, lines, path, p):
    """(first line, line after the last, new lines) for a SEARCH that matches one place,
    None for one that matches nowhere. A new line is text, or the index of a kept line."""
    at = _one_place(_windows(lines, search), path)
    if at is None:
        search, replace = _trim_pair(search, replace)
        at = _one_place(_windows(lines, search), path)
    if at is not None:
        return at, at + len(search), replace

    keys = [l.strip() for l in search]
    at = _one_place(_windows([l.strip() for l in lines], keys), path)
    if at is not None:
        new = _merge(search, replace, lines, list(range(at, at + len(search))), None)
        return at, at + len(search), new

    from llm_light.parsing import comment_free_lines
    code = comment_free_lines("\n".join(lines), p.suffix.lower())
    if code is None:
        return None
    visible = [i for i, l in enumerate(code) if l.strip()]
    wanted = [i for i, k in enumerate(keys) if k]
    at = _one_place(_windows([code[i].strip() for i in visible], [keys[i] for i in wanted]), path,
                    where=visible)
    if at is None:
        return None
    places = [None] * len(search)
    for n, i in enumerate(wanted):
        places[i] = visible[at + n]
    start, end = places[wanted[0]], places[wanted[-1]] + 1
    new = _merge(search, replace, lines, places, code)
    if new is None:
        shown = "\n".join(lines[start:end][:_HINT_MAX_LINES])
        raise ValueError(
            f"SEARCH in {path} matches lines {start + 1}-{end} except for comments, and the change "
            f"would remove some. Quote the lines as they are.{_hint(p, chr(10) + shown)}")
    return start, end, new


def _windows(lines, wanted):
    """Where wanted occurs in lines, as start indexes."""
    if not wanted:
        return []
    n = len(wanted)
    return [i for i in range(len(lines) - n + 1) if lines[i] == wanted[0] and lines[i:i + n] == wanted]


def _one_place(found, path, where=None):
    if len(found) > 1:
        at = ", ".join(str((where[i] if where else i) + 1) for i in found[:5])
        raise ValueError(f"SEARCH matches {len(found)} places in {path} (lines {at}): "
                         "add the lines around the one to change")
    return found[0] if found else None


def _merge(search, replace, lines, places, code):
    """REPLACE for a SEARCH that matched only without indentation or comments.

    places[i] is the file line SEARCH line i matched (None for a blank line that stands
    for a comment); code is the file without comments, or None when they matched too. A
    line REPLACE does not change stays the file's own, and a changed one takes the file's
    indentation and keeps the comment behind it. Returns None if a comment would be lost.
    """
    indents = _Indents((_lead(s), _lead(lines[at])) for s, at in zip(search, places)
                       if at is not None and s.strip())

    def hidden(i):  # the comment lines between this match and the one before
        before = [p for p in places[:i] if p is not None]
        return list(range(before[-1] + 1, places[i])) if before and places[i] is not None else []

    def tail(i):    # the comment behind the code on the line itself
        if code is None or places[i] is None:
            return ""
        full, bare = lines[places[i]], code[places[i]].rstrip()
        return full[len(bare):] if full.startswith(bare) else None

    def changed(i, new):
        if not new.strip():
            return ""
        return indents.of(_lead(new)) + new.lstrip(" \t").rstrip() + (tail(i) or "").rstrip()

    out = []
    matcher = difflib.SequenceMatcher(None, [l.strip() for l in search],
                                      [l.strip() for l in replace], autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal" or (op == "replace" and i2 - i1 == j2 - j1):
            for i, j in zip(range(i1, i2), range(j1, j2)):
                if places[i] is None:  # a blank line where the file has the comment
                    if op == "replace" and replace[j].strip():
                        out.append(indents.of(_lead(replace[j])) + replace[j].lstrip(" \t"))
                    continue
                out += hidden(i)
                if search[i].strip():
                    indents.seen(_lead(search[i]), _lead(lines[places[i]]))
                if op == "equal" and _lead(replace[j]) == _lead(search[i]):
                    out.append(places[i])
                elif tail(i) is None:  # a comment in the middle of the line
                    return None
                else:
                    out.append(changed(i, replace[j]))
            continue
        for i in range(i1, i2):
            if places[i] is not None and (tail(i) is None or tail(i).strip()
                                          or any(lines[h].strip() for h in hidden(i))):
                return None
        out += [indents.of(_lead(l)) + l.lstrip(" \t") if l.strip() else "" for l in replace[j1:j2]]
    return out


def _lead(line):
    return line[:len(line) - len(line.lstrip(" \t"))]


class _Indents:
    """The file's indentation for each indentation SEARCH uses."""

    def __init__(self, pairs):
        self.known = {}
        pairs = list(pairs)
        for given, real in pairs:
            self.known.setdefault(given, real)
        # Spaces per tab, for a file with tabs and an edit written with spaces.
        widths = sorted({(real.count("\t"), len(given)) for given, real in pairs
                         if real and not real.strip("\t") and "\t" not in given})
        self.tab = 0
        if widths:
            (t1, w1), (t2, w2) = (widths[0] if len(widths) > 1 else (0, 0)), widths[-1]
            self.tab = max(1, (w2 - w1) // (t2 - t1)) if t2 > t1 and w2 > w1 else 4

    def seen(self, given, real):
        self.known[given] = real

    def _converted(self, extra):
        return "\t" * (len(extra) // self.tab) if self.tab and extra and not extra.strip(" ") else extra

    def of(self, given):
        if given in self.known:
            return self.known[given]
        shorter = [k for k in self.known if given.startswith(k)]
        if shorter:
            base = max(shorter, key=len)
            return self.known[base] + self._converted(given[len(base):])
        longer = [k for k in self.known if k.startswith(given)]
        if not longer:
            return given
        base = min(longer, key=len)
        less = self._converted(base[len(given):])
        return self.known[base][:max(0, len(self.known[base]) - len(less))]


def _hint(p, text):
    """An excerpt for the retry message. It goes to the model: never from a file the index
    skips (a dotfile such as .env, or anything under a hidden or vendored directory)."""
    from llm_light.skeleton import _is_skipped
    return "" if _is_skipped(p.relative_to(Path.cwd().resolve())) else _printable(text)


_HINT_MAX_LINES = 40


def _nearest_text(s_lines, o_lines):
    """The file's lines most like the SEARCH, as a hint for the retry message.

    Only ever quoted, never written. Windows of the SEARCH's line count plus or
    to plus 2 are compared with difflib (never shorter: a shorter window drops
    the lines the SEARCH got wrong); below a ratio of 0.5 nothing is named.
    """
    if not s_lines or not o_lines:
        return ""
    s_text = "\n".join(l.strip() for l in s_lines)
    o_stripped = [l.strip() for l in o_lines]
    slen = len(s_lines)
    best_ratio, best_idx, best_len = 0.0, -1, 0
    n = len(o_stripped)
    for w_size in range(min(slen, n), min(n, slen + 2) + 1):
        for i in range(len(o_stripped) - w_size + 1):
            matcher = difflib.SequenceMatcher(None, s_text, "\n".join(o_stripped[i:i + w_size]))
            if matcher.real_quick_ratio() <= best_ratio or matcher.quick_ratio() <= best_ratio:
                continue
            ratio = matcher.ratio()
            if ratio > best_ratio:
                best_ratio, best_idx, best_len = ratio, i, w_size
    if best_ratio < 0.5:
        return ""
    shown = o_lines[best_idx:best_idx + min(best_len, _HINT_MAX_LINES)]
    return (f"\nNearest text, lines {best_idx + 1}-{best_idx + best_len}:\n"
            + "\n".join(shown))


def apply_edits(edits, check_only=False, explanation="", auto_apply=False):
    """
    Apply file edits from Claude's response.
    
    Args:
        edits: List of edit dictionaries (from parse_edit_blocks).
        check_only: If True, only check edits for syntax errors, don't write files.
        explanation: Brief explanation of changes (used in auto-commit message).
        
    Returns:
        If check_only=True, returns list of lint errors (empty if no errors).
        If check_only=False, returns None after applying changes (or early on error).
    """
    if not edits:
        if not check_only:
            print(f"  {_T_EDIT}  No file blocks found in response.")
        return [] if check_only else None

    # The system prompt asks for one block per change, even within a file, so
    # a file's blocks apply in order, each to the result of the one before it.
    # Each file is then checked, shown, written and committed once (#260).
    files = {}
    lint_errors = []
    for e in edits:
        try:
            key = _safe_target(e["path"])
            f = files.get(key)
            old, new = _resolve_new_content(e, current=f["_new"] if f else None)
            if f is None:
                files[key] = {"path": e["path"], "_old": old, "_new": new}
            else:
                f["_new"] = new
        except Exception as ex:
            if check_only:
                lint_errors.append(EditError(e["path"], f"Edit failed for {e['path']}: {ex}"))
            else:
                print(f"  {_T_ERR}  {ex}")

    if check_only:
        for f in files.values():
            err = _lint_content(f["path"], _printable(f["_new"]))
            if err:
                lint_errors.append(EditError(f["path"], f"SyntaxError in {f['path']}:\n{err}"))
        return lint_errors

    applicable = list(files.values())
    if not applicable:
        print(f"  {_T_EDIT}  No applicable changes.\n")
        return None

    print()
    for r in applicable:
        is_new = not Path(r["path"]).exists()
        tag = f"{_ANSI_GREEN}new file{_ANSI_RESET}" if is_new else f"{_ANSI_CYAN}edited{_ANSI_RESET}"
        print(f"  {_T_EDIT}  {r['path']}  {_ANSI_DIM}({tag}){_ANSI_RESET}")
    print()

    for r in applicable:
        show_diff(r["path"], _printable(r["_new"]), old_content=_printable(r["_old"]))  # the panel is titled with the path

    if auto_apply or permissions.auto_edits():
        auto = True
    elif not sys.stdin.isatty():
        auto = True
    else:
        auto = _prompt_approval(len(applicable))

    if not auto:
        print(f"  {_T_EDIT}  Cancelled.\n")
        return

    n = len(applicable)
    label = f"Applying {n} change{'s' if n != 1 else ''}"
    created = {r["path"] for r in applicable if not Path(r["path"]).exists()}
    errors = []
    written_files = []

    # Asked before writing: a commit must not hold the user's own changes.
    in_repo = git_manager.is_git_repo()
    mine = git_manager.uncommitted([r["path"] for r in applicable]) if in_repo else set()

    def _write_one(r):
        p = Path(r["path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        if r["path"] not in created and _read_text(p) != r["_old"]:
            raise RuntimeError("it changed on disk since this edit was made; ask again")
        if r["path"] in created:
            p.write_text(r["_new"], encoding="utf-8")  # a new file: the platform's line ending
        else:
            p.write_bytes(_encode(r["_new"]))           # an existing one: its own endings and bytes
        return r["path"]

    with ToolExecutionManager(label):
        if len(applicable) > 1:
            with ThreadPoolExecutor(max_workers=min(len(applicable), 8)) as pool:
                futures = {pool.submit(_write_one, r): r for r in applicable}
                for fut in as_completed(futures):
                    try:
                        written_files.append(fut.result())
                    except Exception as ex:
                        errors.append(f"{futures[fut]['path']}: {ex}")
        else:
            try:
                written_files.append(_write_one(applicable[0]))
            except Exception as ex:
                errors.append(f"{applicable[0]['path']}: {ex}")

    for path in written_files:
        print(f"  {_T_EDIT}  {_ANSI_CYAN}{path}{_ANSI_RESET}")
    for err in errors:
        print(f"  {_T_ERR}  Failed to write {err}")

    # The user's PostToolUse hooks (a formatter, say) run before the commit, so it
    # holds what they made of the file.
    from llm_light import hooks
    if hooks.configured().get("PostToolUse"):
        for path in written_files:
            hooks.after_edit(path, new=path in created)

    # What the user had not committed stays uncommitted, with the edit in it; /undo takes
    # the edit back from these files itself.
    left_out = [path for path in written_files if path in mine or not in_repo]
    for path in left_out:
        if in_repo:
            print(f"  {_T_EDIT}  {path}  {_ANSI_DIM}(not committed: it also holds your uncommitted "
                  f"changes; /undo takes only the edit back){_ANSI_RESET}")
    to_commit = [path for path in written_files if path not in left_out]
    committed = bool(to_commit) and git_manager.auto_commit(to_commit, explanation, left_out=left_out)
    before = {r["path"]: None if r["path"] in created else _encode(r["_old"]) for r in applicable}
    git_manager.remember_uncommitted(
        {path: (before[path], git_manager.file_bytes(path)) for path in left_out}, committed)
    # Only offer the test run (and its revert) when there is an edit to revert;
    # otherwise the revert would target an older commit.
    if committed or (in_repo and git_manager.uncommitted_edit()):
        from llm_light.affected_tests import check_after_edit
        check_after_edit(written_files)
