"""The file edits in a model reply: fenced blocks whose info string names a path.

    ```python:src/foo.py          ```python:src/new.py
    <<<<<<< SEARCH                 the whole file
    lines to replace               ```
    =======
    new lines
    >>>>>>> REPLACE
    ```

editor.py applies what scan() finds and ui.py draws it, so both agree on where a block
ends. That is the hard part: a README edit holds fences of its own, and ending the block at
the first of them turned the edit into a new file of a few bytes. So:

- A SEARCH/REPLACE block ends after its REPLACE marker, whatever the lines before it hold.
- In a block that holds a whole file, an inner fence with a language opens a nested block
  and the next bare one closes it. Fences indented more than the block's own (a docstring)
  are content, and so are shorter ones: a four-backtick block may hold anything.
- A bare fence that could be either is an error for Markdown, not a guess.

This module has no imports from the package, so any module may use it.
"""

import re
from pathlib import PurePosixPath
from typing import List, NamedTuple, Optional

_FENCE = re.compile(r"^([ \t]*)(`{3,}|~{3,})([^`]*)$")
_EDIT_INFO = re.compile(r"^[A-Za-z0-9_+#.-]*:[ \t]*(\S.*)$")
_SEARCH = re.compile(r"^[ \t]*<{5,9} SEARCH[ \t]*$")
_REPLACE = re.compile(r"^[ \t]*>{5,9} REPLACE[ \t]*$")
_DIVIDER = re.compile(r"^={7}[ \t]*$")
_MARKDOWN = frozenset({".md", ".markdown", ".mdx", ".mdc", ".qmd", ".rmd"})


class EditBlock(NamedTuple):
    start: int          # where the opening fence's line starts in the text
    end: int            # just past the closing fence's line; len(text) while open
    path: str
    edits: List[dict]   # "edit", "new" or "malformed", as parse_edit_blocks returns them
    closed: bool


class _Fence(NamedTuple):
    indent: int
    mark: str           # the run of backticks or tildes
    info: str


def _fence(line: str) -> Optional[_Fence]:
    m = _FENCE.match(line)
    return _Fence(len(m[1]), m[2], m[3].strip()) if m else None


def _closes(fence: Optional[_Fence], opening: _Fence) -> bool:
    return (fence is not None and not fence.info and fence.mark[0] == opening.mark[0]
            and len(fence.mark) >= len(opening.mark))


def _edit_path(info: str) -> str:
    """The path in "python:src/foo.py", or "" for a fence that only quotes code: a comment
    that looks like a file name inside the block does not make it an edit."""
    m = _EDIT_INFO.match(info)
    if not m:
        return ""
    path = m[1].strip().lstrip("/\\")
    while path.startswith(("./", ".\\")):
        path = path[2:]
    return path


def is_edit_fence(line: str) -> bool:
    fence = _fence(line)
    return fence is not None and bool(_edit_path(fence.info))


def _content_end(lines: List[str], i: int, opening: _Fence) -> tuple:
    """(line of the closing fence or None, whether the nesting came out even)."""
    depth, first_bare, edit_inside = 0, None, None
    for j in range(i + 1, len(lines)):
        fence = _fence(lines[j])
        if fence is None or fence.mark[0] != opening.mark[0] or len(fence.mark) < len(opening.mark) \
                or fence.indent > opening.indent:
            continue
        if fence.info:
            depth += 1
            if edit_inside is None and first_bare is None and _edit_path(fence.info):
                edit_inside = j
        else:
            if depth == 0:
                return j, True
            depth -= 1
            first_bare = j if first_bare is None else first_bare
    # Never closed when inner fences count. Read it as Markdown does, ending at the first
    # bare fence, unless an edit starts before that: then this block was not closed.
    return (None if edit_inside is not None else first_bare), False


def _dedent(lines: List[str], width: int) -> List[str]:
    """Lines without the indentation of the list item the block sits in."""
    if not width or any(l.strip() and l[:width].strip() for l in lines):
        return lines
    return [l[width:] for l in lines]


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


def _joined(lines: List[str]) -> str:
    return "".join(l + "\n" for l in lines)


def _malformed(path: str, why: str) -> dict:
    return {"type": "malformed", "path": path, "error": why}


def _read_changes(lines: List[str], first: int, path: str, opening: _Fence, partial: bool) -> tuple:
    """The SEARCH/REPLACE sections from line first on: (next line, edits, closed)."""
    edits, j = [], first
    while True:
        indent = _indent(lines[j])
        end = next((k for k in range(j + 1, len(lines)) if _indent(lines[k]) == indent
                    and (_REPLACE.match(lines[k]) or _SEARCH.match(lines[k]))), None)
        if end is None and partial:
            return len(lines), edits, False
        if end is None or _SEARCH.match(lines[end]):
            edits.append(_malformed(path, "a <<<<<<< SEARCH has no >>>>>>> REPLACE line after it"))
            stop = next((k for k in range(j + 1, len(lines))
                         if _closes(_fence(lines[k]), opening) and _fence(lines[k]).indent <= opening.indent), None)
            return (len(lines), edits, False) if stop is None else (stop + 1, edits, True)
        body = _dedent(lines[j + 1:end], indent)
        dividers = [k for k, line in enumerate(body) if _DIVIDER.match(line)]
        if not dividers:
            edits.append(_malformed(path, "no ======= line between SEARCH and REPLACE"))
        else:
            splits = [(_joined(body[:k]), _joined(body[k + 1:])) for k in dividers]
            edit = {"type": "edit", "path": path, "search": splits[0][0], "replace": splits[0][1]}
            if len(splits) > 1:  # a heading underlined with seven "=": the file tells which
                edit["splits"] = splits
            edits.append(edit)
        j = end + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j == len(lines):
            return end + 1, edits, False
        if not _SEARCH.match(lines[j]):
            closed = _closes(_fence(lines[j]), opening)
            return (j + 1 if closed else end + 1), edits, True


def _read_file(lines: List[str], i: int, path: str, opening: _Fence, partial: bool) -> tuple:
    """A block that holds a whole file: (next line, edits, closed)."""
    end, even = _content_end(lines, i, opening)
    if end is None or (partial and not even):
        return len(lines), [_malformed(path, "its code block is never closed")], False
    body = _dedent(lines[i + 1:end], opening.indent)
    if len(opening.mark) == 3 and PurePosixPath(path).suffix.lower() in _MARKDOWN \
            and _may_go_on(lines, end, opening):
        return end + 1, [_malformed(path, "the file has code blocks of its own, so where it ends is "
                                          "unclear: open and close this block with four backticks")], True
    edit = {"type": "new", "path": path, "content": _joined(body)}
    if _outside_fences(body, _SEARCH):
        edit["markers"] = True  # a misplaced SEARCH, unless the file is new and quotes the format
    return end + 1, [edit], True


def _outside_fences(body: List[str], marker) -> bool:
    inside = None
    for line in body:
        fence = _fence(line)
        if inside is None and fence is not None:
            inside = fence
        elif inside is not None and _closes(fence, inside):
            inside = None
        elif inside is None and marker.match(line):
            return True
    return False


def _may_go_on(lines: List[str], end: int, opening: _Fence) -> bool:
    """Whether the bare fence at line end may open a code block of the file: text follows
    at once, and another bare fence comes before the next edit."""
    if end + 1 >= len(lines) or not lines[end + 1].strip() or _fence(lines[end + 1]):
        return False
    for line in lines[end + 1:]:
        fence = _fence(line)
        if fence is not None and fence.info:
            return False
        if _closes(fence, opening) and fence.indent <= opening.indent:
            return True
    return False


def read_block(lines: List[str], i: int, partial: bool = False) -> tuple:
    """The edit block whose fence is line i: (next line, path, edits, closed). With partial,
    the lines are a reply still arriving, so a block is closed only when nothing that
    follows can change where it ends."""
    opening = _fence(lines[i])
    path = _edit_path(opening.info)
    first = next((k for k in range(i + 1, len(lines)) if lines[k].strip()), None)
    if first is not None and _SEARCH.match(lines[first]):
        nxt, edits, closed = _read_changes(lines, first, path, opening, partial)
        # Outside a stream the REPLACE marker is enough: only the last fence is missing.
        if not closed and not partial and all(e["type"] != "malformed" for e in edits):
            closed = True
    else:
        nxt, edits, closed = _read_file(lines, i, path, opening, partial)
    return nxt, path, edits, closed


def scan(text: str, partial: bool = False) -> List[EditBlock]:
    """Every edit block in a reply, in order. A block quoted inside another code block is
    an example, not an edit."""
    raw = text.split("\n")
    lines = [l[:-1] if l.endswith("\r") else l for l in raw]
    starts, pos = [], 0
    for l in raw:
        starts.append(pos)
        pos += len(l) + 1
    blocks, i = [], 0
    while i < len(lines):
        opening = _fence(lines[i])
        if opening is None:
            i += 1
        elif not _edit_path(opening.info):
            end, _ = _content_end(lines, i, opening)
            i = i + 1 if end is None else end + 1
        else:
            nxt, path, edits, closed = read_block(lines, i, partial)
            blocks.append(EditBlock(starts[i], starts[nxt] if nxt < len(lines) else len(text),
                                    path, edits, closed))
            i = nxt
    return blocks


def strip_edit_blocks(text: str) -> str:
    """The reply without its edit blocks. Other code blocks stay: they are for the reader."""
    kept, pos = [], 0
    for block in scan(text):
        kept.append(text[pos:block.start])
        pos = block.end
    return "".join(kept) + text[pos:]
