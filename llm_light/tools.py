"""
Workspace tools the model can call in API-key mode (read-only, plus an
allowlist-gated `shell`).

In OAuth mode the Claude CLI brings its own tools; in API-key mode a turn used
to be one Messages call with only the retrieved chunks, so the model could not
open a file that retrieval missed. These three tools close that gap without
giving the model any way to change or execute anything: edits still go through
SEARCH/REPLACE blocks, which llm_light lint-checks, previews and commits.

Every path is resolved against the project root and refused if it escapes it,
unless it falls inside a directory the user opened with --add-dir or /add-dir
(config.EXTRA_DIRS): read_file and list_files reach one by absolute path, and
grep searches one when its glob starts with it. Those paths come back absolute,
project paths relative, so the tool descriptions and the cached prefix stay as
they were. Output is capped so a single call cannot flood the context window.
"""

import fnmatch
import json
import os
import re
from pathlib import Path

from llm_light import mcp_servers
from llm_light.cli_shell_guard import SHELL_FORBIDDEN, forbidden_chars
from llm_light.config import SKIP_DIRS, env_get
from llm_light.providers.runner import kill_process_tree, new_session

_MAX_READ_LINES = 400
_MAX_OUTPUT_CHARS = 40_000
_MAX_GREP_MATCHES = 100
_MAX_LIST_ENTRIES = 300
_MAX_SCAN_BYTES = 1_000_000  # skip larger files when searching
_MAX_FETCH_IDS = 5
_SKIP = SKIP_DIRS  # dot names (.venv, .llm_light_cache) are skipped by _skipped

TOOLS = [
    {
        "name": "read_file",
        "description": (
            "Read a text file from the project, with line numbers. Use it when the "
            "retrieved context does not contain the code you need. Paths are relative "
            f"to the project root. Returns at most {_MAX_READ_LINES} lines; pass "
            "start_line/end_line (1-based, inclusive) to read another range."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the project root"},
                "start_line": {"type": "integer", "description": "First line to read (1-based)"},
                "end_line": {"type": "integer", "description": "Last line to read (inclusive)"},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        "eager_input_streaming": True,
    },
    {
        "name": "fetch_chunk",
        "description": (
            "Fetch indexed code by chunk id: one function or method body, without the "
            "rest of its file. Use it before read_file when you know the symbol you "
            "need, since it costs a fraction of the tokens. An id is 'path::symbol' as "
            "shown in the retrieved context (e.g. 'llm_light/llm.py::route_query'); a "
            "bare symbol name also works when it is unambiguous. Each result lists the "
            f"chunks the symbol calls and is called by. Takes at most {_MAX_FETCH_IDS} ids."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Chunk ids ('path::symbol') or bare symbol names",
                },
            },
            "required": ["ids"],
            "additionalProperties": False,
        },
        "eager_input_streaming": True,
    },
    {
        "name": "grep",
        "description": (
            "Search the project's text files for a Python regular expression and return "
            "matching lines as path:line: text. Use it to find where something is defined "
            "or used. Version-control, dependency and build directories are skipped. "
            f"Returns at most {_MAX_GREP_MATCHES} matches."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Python regular expression"},
                "glob": {"type": "string", "description": "Only search paths matching this glob, e.g. '*.py' or 'src/*'"},
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
        "eager_input_streaming": True,
    },
    {
        "name": "list_files",
        "description": (
            "List the files under a project directory, recursively, as paths relative to "
            f"the project root. Returns at most {_MAX_LIST_ENTRIES} entries."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory relative to the project root (default: the root)"},
            },
            "additionalProperties": False,
        },
        "eager_input_streaming": True,
    },
    {
        "name": "shell",
        "description": (
            "Run one shell command from the project root and return its output and exit "
            "code. Only commands the user allowed in advance (--allow-command) run; "
            "anything else is refused. One simple command only: no ;, &, |, <, >, "
            "backticks, $ or newlines. Use it to run the tests after an edit."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The command, e.g. 'python -m pytest tests/unit -q'"},
            },
            "required": ["command"],
            "additionalProperties": False,
        },
        "eager_input_streaming": True,
    },
]

# --web with an API key: Anthropic runs these server-side and streams their results
# into the reply, so run_tool never sees a call. The _20260209 versions filter results
# with code before they reach the context; Haiku has only the basic versions.
WEB_SEARCH_MAX_USES = 5  # per request: bounds a turn's search bill (config.WEB_SEARCH_PRICE_USD)
_WEB_TOOLS = {
    "dynamic": [{"type": "web_search_20260209", "name": "web_search", "max_uses": WEB_SEARCH_MAX_USES},
                {"type": "web_fetch_20260209", "name": "web_fetch"}],
    "basic": [{"type": "web_search_20250305", "name": "web_search", "max_uses": WEB_SEARCH_MAX_USES},
              {"type": "web_fetch_20250910", "name": "web_fetch"}],
}


def web_tools(model=None):
    """The server web tools for `model`, or [] without --web."""
    from llm_light import config
    if not config.WEB_ACCESS:
        return []
    return _WEB_TOOLS["basic" if model and "haiku" in model else "dynamic"]


_SHELL_HEAD_LINES = 20
_SHELL_TAIL_LINES = 80
_SHELL_TIMEOUT_DEFAULT = 120


class _ToolError(Exception):
    """A problem to report back to the model as an error result."""


def all_tools(model=None):
    """TOOLS, then the connected MCP servers' tools (mcp_servers.py), then the server web
    tools with --web (web_tools). Without any, TOOLS itself, so a request is byte-identical
    to one sent before MCP and web support: tools render first in the cached prefix. The
    list is fixed for a session and a model; the cache is per model anyway."""
    extra = mcp_servers.tool_definitions() + web_tools(model)
    return TOOLS + extra if extra else TOOLS


def _with_text(output, text):
    """Add a note to a tool result: a string, or a list of content blocks (#222)."""
    if isinstance(output, list):
        return output + [{"type": "text", "text": text}]
    return f"{output}\n\n{text}"


def run_tool(name, tool_input, root=None):
    """Run one tool call, between the user's PreToolUse and PostToolUse hooks (hooks.py).
    Returns (output_text, is_error); never raises."""
    from llm_light import hooks
    root = Path(root or os.getcwd()).resolve()
    if not hooks.configured():
        return _run_tool(name, tool_input, root)
    hook_name = hooks.CLI_NAMES.get(name, name)
    hook_input = hooks.tool_input_for(name, tool_input, root)
    pre = hooks.run_detailed("PreToolUse", hook_name, hook_input, root)
    if pre["stop"] is not None:
        hooks.stop_turn(pre["stop"])
    why = pre["text"]
    if pre["blocked"]:
        return f"Error: a PreToolUse hook blocked this call: {why}", True
    if pre["updated_input"] is not None:  # checked by the tool like the model's own input
        tool_input = hooks.input_from_hook(name, pre["updated_input"], tool_input)
        hook_input = hooks.tool_input_for(name, tool_input, root)
    output, is_error = _run_tool(name, tool_input, root)
    post = hooks.run_detailed("PostToolUse", hook_name, hook_input, root, tool_response=output)
    if post["stop"] is not None:
        hooks.stop_turn(post["stop"])
    if post["updated_output"] is not None:
        output = post["updated_output"]
    said = post["text"]
    if why:  # a PreToolUse hook's additionalContext, which goes with the result
        output = _with_text(output, f"PreToolUse hook: {why}")
    if said:
        output = _with_text(output, f"PostToolUse hook: {said}")
    return output, is_error


def _run_tool(name, tool_input, root):
    try:
        if not isinstance(tool_input, dict):
            raise _ToolError("tool input must be a JSON object")
        if name == "read_file":
            return _read_file(root, tool_input), False
        if name == "fetch_chunk":
            return _fetch_chunk(tool_input), False
        if name == "shell":
            return _shell(root, tool_input)
        if name == "grep":
            return _grep(root, tool_input), False
        if name == "list_files":
            return _list_files(root, tool_input), False
        if name.startswith(mcp_servers.PREFIX):
            return _mcp(name, tool_input)
        raise _ToolError(f"unknown tool {name!r}")
    except _ToolError as e:
        return f"Error: {e}", True
    except Exception as e:  # unexpected I/O problems still go back to the model
        return f"Error: {type(e).__name__}: {e}", True


def _mcp(name, tool_input):
    from llm_light import permissions, ui
    import llm_light.state as state
    if permissions.plan():
        # An MCP tool can change things outside the repo; the CLI agent gets no
        # servers in plan mode either.
        raise _ToolError("plan mode is on: no MCP tool runs. Describe the call in your plan instead.")
    if (permissions.mode() == permissions.DEFAULT and name not in state.mcp_always_allowed
            and ui.can_ask()):
        # As Claude Code asks before an MCP call (#234). Without a terminal (-p) nothing
        # can be asked, and the mcp.json allow list stays the gate.
        shown = json.dumps(tool_input, ensure_ascii=False)
        shown = shown if len(shown) <= 300 else shown[:297] + "..."
        answer = ui.ask_mid_turn(f"Run {name} {shown}?", [
            ("yes", "Yes"),
            ("always", f"Yes, and don't ask again for {name} this session"),
            ("no", "No"),
        ])
        if answer == "always":
            state.mcp_always_allowed.add(name)
        elif answer != "yes":
            raise _ToolError("the user declined this call. Do not retry it; go on without it "
                             "or ask the user.")
    return mcp_servers.call(name, tool_input)


def _str_arg(tool_input, key, required=True):
    value = tool_input.get(key)
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip():
        raise _ToolError(f"'{key}' must be a non-empty string")
    return value.strip()


def _int_arg(tool_input, key):
    value = tool_input.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise _ToolError(f"'{key}' must be a positive integer")
    return value


def _within(base, target):
    return target == base or base in target.parents


def _extra_roots():
    """The --add-dir directories, read-only, for this session."""
    from llm_light import config
    return [Path(d).resolve() for d in config.EXTRA_DIRS]


def _locate(root, rel):
    """Resolve `rel` under the project root, or inside a --add-dir directory, and return
    (that base, the path); refuse anything that escapes both. Resolving first means a
    `..` or a symlink cannot step out of the directory it names."""
    target = (root / rel).resolve()
    if _within(root, target):
        return root, target
    for extra in _extra_roots():
        if _within(extra, target):
            return extra, target
    where = "the project and the --add-dir directories" if _extra_roots() else "the project"
    raise _ToolError(f"{rel!r} is outside {where}")


def _rel(root, path):
    return path.relative_to(root).as_posix()


def _shown(base, root, path):
    """A path as the model sees it: relative in the project, absolute in an added directory."""
    return _rel(root, path) if base == root else path.as_posix()


def _grep_base(root, glob):
    """The directory grep searches: a --add-dir directory when the glob starts with one
    (the directory alone means everything in it), else the project. Returns (base, glob)."""
    if glob:
        wanted = os.path.normcase(glob.replace("\\", "/"))
        for extra in _extra_roots():
            prefix = extra.as_posix().rstrip("/")
            if wanted == os.path.normcase(prefix):
                return extra, prefix + "/*"
            if wanted.startswith(os.path.normcase(prefix + "/")):
                return extra, glob.replace("\\", "/")
    return root, glob


def _skipped(rel_parts):
    return any(p in _SKIP or (p.startswith(".") and p not in (".", "..")) for p in rel_parts)


def _walk_files(root, base):
    # os.walk does not descend into symlinked directories, but it does list
    # symlinked files; one pointing outside the project (say at ~/.ssh) must
    # not be readable through grep or visible through list_files.
    # In the project's git work tree, what .gitignore excludes is left out too (#325).
    # Never in an --add-dir directory: it is granted for reading, and git there would
    # read that repository's own config, which can name commands git runs.
    from llm_light.skeleton import git_visible
    visible = None if Path(root).resolve() in _extra_roots() else git_visible(root)
    for dirpath, dirnames, filenames in os.walk(base):
        rel_dir = Path(dirpath).relative_to(root).parts
        dirnames[:] = sorted(d for d in dirnames if not _skipped(rel_dir + (d,))
                             and (visible is None or visible.has_dir("/".join(rel_dir + (d,)))))
        for fn in sorted(filenames):
            if _skipped(rel_dir + (fn,)):
                continue
            if visible is not None and not visible.has_file("/".join(rel_dir + (fn,))):
                continue
            path = Path(dirpath) / fn
            try:
                real = path.resolve()
            except OSError:
                continue
            if root in real.parents:
                yield path


def _cap(text):
    if len(text) <= _MAX_OUTPUT_CHARS:
        return text
    return text[:_MAX_OUTPUT_CHARS] + "\n… (output truncated)"


# Below this a pointer saves nothing: it is about as long as the text.
_MIN_POINTER_CHARS = 400


def _in_prompt(text, path=None):
    """Whether the question this turn answers already holds `text`, line for line; with
    `path`, inside that file's own <file> block (@path). Every later round sends a tool
    result again, so repeating it would pay for the same text twice (#366). It compares the
    text itself, so a file edited since, a cut attachment or a chunk that retrieval
    stripped or compressed does not match, and comes in full."""
    import llm_light.state as state
    prompt = state.turn_prompt
    if not prompt or len(text) < _MIN_POINTER_CHARS:
        return False
    if path is None:
        return f"\n{text}\n" in prompt
    from llm_light.llm import _FILE_BLOCK
    return any(name == path and f"\n{text}\n" in f"\n{body}\n"
               for name, body in _FILE_BLOCK.findall(prompt))


def _read_file(root, tool_input):
    rel = _str_arg(tool_input, "path")
    start = _int_arg(tool_input, "start_line") or 1
    end = _int_arg(tool_input, "end_line")
    base, path = _locate(root, rel)
    if not path.is_file():
        raise _ToolError(f"{rel!r} not found")
    data = path.read_bytes()
    if b"\0" in data[:8192]:
        raise _ToolError(f"{rel!r} is a binary file")
    lines = data.decode("utf-8", errors="replace").splitlines()
    if end is None or end > start + _MAX_READ_LINES - 1:
        end = min(len(lines), start + _MAX_READ_LINES - 1)
    if start > len(lines):
        return f"{_shown(base, root, path)} has {len(lines)} lines"
    last = min(end, len(lines))
    if _in_prompt("\n".join(lines[start - 1:last]), path=_shown(base, root, path)):
        return (f"Lines {start} to {last} of {_shown(base, root, path)} ({len(lines)} in all) are already in "
                "this question, in its <file> block, and the file has not changed since. Use that text.")
    body = "\n".join(f"{n}\t{lines[n - 1]}" for n in range(start, last + 1))
    more = f"\n… ({len(lines) - end} more lines; pass start_line={end + 1})" if end < len(lines) else ""
    return _cap(body + more)


def _find_chunks(wanted, ids):
    """Chunk ids matching `wanted`: an exact id, else any id ending '::wanted'
    or '/wanted' (a symbol name, or a path suffix plus symbol)."""
    if wanted in ids:
        return [wanted]
    tail = wanted.rsplit("::", 1)[-1] if "::" in wanted else None
    found = [c for c in ids if c.endswith("::" + wanted) or c.endswith("/" + wanted)
             or c.endswith("\\" + wanted)]
    if not found and tail is not None:
        # 'dir/file.py::name' written with another path form: match file suffix + symbol
        head = wanted.rsplit("::", 1)[0].replace("\\", "/")
        found = [c for c in ids if "::" in c and c.rsplit("::", 1)[1] == tail
                 and c.split("::", 1)[0].replace("\\", "/").endswith(head)]
    return sorted(found)


def _fetch_chunk(tool_input):
    from llm_light import callgraph
    import llm_light.state as state

    wanted = tool_input.get("ids")
    if isinstance(wanted, str):
        wanted = [wanted]
    if not isinstance(wanted, list) or not wanted or not all(isinstance(w, str) and w.strip() for w in wanted):
        raise _ToolError("'ids' must be a non-empty list of strings")
    wanted = [w.strip() for w in wanted[:_MAX_FETCH_IDS]]

    with state.lock:
        texts = {cid: e["text"] for cid, e in state.chunk_store.items()}
    if not texts:
        raise _ToolError("the code index is not ready; use read_file instead")

    parts = []
    for w in wanted:
        found = _find_chunks(w, list(texts))
        if not found:
            parts.append(f"## {w}\nNo such chunk. Use grep to find the symbol, or read_file.")
            continue
        if len(found) > 1:
            parts.append(f"## {w}\nAmbiguous; pass one of: " + ", ".join(found[:10]))
            continue
        cid = found[0]
        text = texts[cid]
        body = text.split(callgraph._SEP, 1)[1] if callgraph._SEP in text else text
        body = body.strip()
        if "::" in cid and _in_prompt(f"    // {cid.rsplit('::', 1)[1]}\n{body}"):  # as retrieval renders it
            body = "(already in this question, in full, under Detailed Code Context)"
        callees, callers = callgraph.related_chunks(cid, limit=8)
        links = []
        if callees:
            links.append("Calls: " + ", ".join(callees))
        if callers:
            links.append("Called by: " + ", ".join(callers))
        parts.append("\n".join([f"## {cid}", body] + links))
    return _cap("\n\n".join(parts))


def _shell_timeout():
    raw = env_get("RUN_TIMEOUT", "").strip()
    if not raw:
        return _SHELL_TIMEOUT_DEFAULT
    try:
        val = float(raw)
    except ValueError:
        return _SHELL_TIMEOUT_DEFAULT
    return val if val > 0 else None


def _match_allowed(command):
    """The CLI tool name ('Bash' or 'PowerShell') of the first allowlist entry
    whose prefix starts `command` on a word boundary, else None."""
    from llm_light import config
    for entry in config.ALLOWED_COMMANDS:
        tool, prefix = config.command_rule(entry)
        if prefix and (command == prefix or command.startswith(prefix + " ")):
            return tool
    return None


def _trim_output(raw):
    lines = raw.splitlines()
    if len(lines) > _SHELL_HEAD_LINES + _SHELL_TAIL_LINES:
        omitted = len(lines) - _SHELL_HEAD_LINES - _SHELL_TAIL_LINES
        raw = "\n".join(lines[:_SHELL_HEAD_LINES] + [f"... ({omitted} lines omitted) ..."]
                        + lines[-_SHELL_TAIL_LINES:])
    return _cap(raw)


def _refuse_chars(command, forbidden):
    bad = sorted(set(command) & forbidden)
    if bad:
        raise _ToolError("command may not contain " + " ".join(repr(c) for c in bad)
                         + "; run one simple command")


def _shell(root, tool_input):
    """Run an allowlisted command. Returns (output, is_error); a non-zero exit
    is reported as an error result so the model sees the run failed.

    Plan mode refuses every command. Bypass mode (--dangerously-skip-permissions)
    runs any command through the shell as written, chaining included."""
    import subprocess
    from llm_light import permissions, user_shell
    raw_command = _str_arg(tool_input, "command")
    if permissions.plan():
        raise _ToolError("plan mode is on: no command runs. Describe the command "
                         "in your plan instead.")
    if permissions.bypass():
        command, tool = raw_command.strip(), "Bash"
    else:
        # Check before collapsing whitespace: split() would turn a newline into a
        # space and let "echo a\necho b" through as one harmless-looking command.
        # The OAuth CLI agent's PreToolUse hook (cli_shell_guard) applies the
        # same rule.
        _refuse_chars(raw_command, SHELL_FORBIDDEN)
        command = " ".join(raw_command.split())
        tool = _match_allowed(command)
        if tool is None:
            raise _ToolError(
                f"{command!r} is not allowed. The user can permit it by typing "
                "/allow <prefix> at the prompt, or with --allow-command '<prefix>' at startup.")
        _refuse_chars(command, forbidden_chars(tool))
        if tool == "Bash" and user_shell.name() == "cmd.exe":
            # cmd.exe's %VAR% is what $VAR is to sh, which the list already refuses.
            _refuse_chars(command, frozenset("%"))
    if tool == "PowerShell":
        argv, use_shell = ["powershell", "-NoProfile", "-NonInteractive", "-Command", command], False
    else:
        argv, use_shell = user_shell.command_argv(command)
    timeout = _shell_timeout()
    try:
        proc = subprocess.Popen(
            argv, shell=use_shell, cwd=str(root),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            # Own process group on POSIX, so a timeout can kill sh and its children.
            start_new_session=new_session(),
        )
    except OSError as exc:
        raise _ToolError(f"failed to start: {exc}")
    try:
        stdout, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        # subprocess.run would only kill the shell; on Windows the child keeps
        # the pipe open and communicate() blocks until it exits on its own.
        kill_process_tree(proc)
        try:
            stdout, _ = proc.communicate(timeout=5)
        except Exception:
            stdout = ""
        return f"$ {command}\n[TIMEOUT after {timeout:g}s, process killed]\n{_trim_output(stdout or '')}", True
    out = f"$ {command}\n(exit {proc.returncode})\n{_trim_output(stdout or '')}"
    return out, proc.returncode != 0


def _grep(root, tool_input):
    pattern = _str_arg(tool_input, "pattern")
    glob = _str_arg(tool_input, "glob", required=False)
    try:
        rx = re.compile(pattern)
    except re.error as e:
        raise _ToolError(f"invalid regular expression: {e}")
    base, glob = _grep_base(root, glob)
    matches = []
    for path in _walk_files(base, base):
        rel = _shown(base, root, path)
        if glob and not (fnmatch.fnmatch(rel, glob) or (base == root and fnmatch.fnmatch(path.name, glob))):
            continue
        try:
            if path.stat().st_size > _MAX_SCAN_BYTES:
                continue
            data = path.read_bytes()
        except OSError:
            continue
        if b"\0" in data[:8192]:
            continue
        for n, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
            if rx.search(line):
                matches.append(f"{rel}:{n}: {line.strip()[:200]}")
                if len(matches) >= _MAX_GREP_MATCHES:
                    return _cap("\n".join(matches) + f"\n… (stopped at {_MAX_GREP_MATCHES} matches)")
    return _cap("\n".join(matches)) if matches else "No matches."


def _list_files(root, tool_input):
    rel = _str_arg(tool_input, "path", required=False) or "."
    top, base = _locate(root, rel)
    if not base.is_dir():
        raise _ToolError(f"{rel!r} is not a directory")
    entries = []
    for path in _walk_files(top, base):
        entries.append(_shown(top, root, path))
        if len(entries) >= _MAX_LIST_ENTRIES:
            entries.append(f"… (stopped at {_MAX_LIST_ENTRIES} entries)")
            break
    return "\n".join(entries) if entries else "(empty)"
