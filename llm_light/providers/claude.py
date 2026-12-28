"""Claude provider: the anthropic SDK (API_KEY) or the claude CLI (OAUTH)."""
import atexit
import sys
import os
import time
import json
import subprocess
import re
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import llm_light.config as config
from llm_light.config import API_KEY, AUTH_MODE, MODEL, SUMMARY_MODEL, SYSTEM_PROMPT, ENABLE_STREAMING
from llm_light.ui import (
    _T_SYS, _T_ERR, _T_RAG, _T_CACHE, _T_EDIT,
    _ANSI_GREEN, _ANSI_CYAN, _ANSI_YELLOW, _ANSI_MAGENTA, _ANSI_BOLD, _ANSI_DIM, _ANSI_RESET, _ANSI_RED,
    _SYM_RESP, _SYM_TOOL, print_stats, _Spinner, calculate_cost, _print_reply, usage_unavailable, ResponseView, NullView, notify, choose,
)
import llm_light.state as state
from llm_light import mcp_servers, providers, proxy
from llm_light.providers import base
from llm_light.providers.base import NotLoggedIn, Provider, _text_of, transcript
from llm_light.providers.runner import kill_process_tree as _kill_process_tree
from llm_light.providers.runner import new_session as _new_session
from llm_light.retry import retry_with_backoff
from llm_light.streaming import stream_chat_response, accumulate_usage_from_dict, calculate_usage_cost
from llm_light.llm import (
    _extract_text, _build_system_blocks, _accumulate_usage,
    _EXTENDED_CACHE_HEADERS, BASE_EFFORT, _API_TOOL_STEPS,
)


class ClaudeNotLoggedIn(NotLoggedIn):
    """Raised when the official Claude CLI is not logged in."""


def _api_error_text(exc: Exception) -> str | None:
    """The API's own words for a status error, None for anything else.

    str() of the SDK's error is the repr of the whole response body. Looked up in
    sys.modules because the SDK is imported lazily: not imported means no API call.
    """
    anthropic = sys.modules.get("anthropic")
    if anthropic is None or not isinstance(exc, anthropic.APIStatusError):
        return None
    error = exc.body.get("error") if isinstance(exc.body, dict) else None
    message = error.get("message") if isinstance(error, dict) else None
    request = f" (request {exc.request_id})" if exc.request_id else ""
    return f"Claude API error {exc.status_code}: {message or exc.message}{request}"


def _new_client():
    """An Anthropic client; through the --proxy, trusting its CA, when one is set."""
    import anthropic
    if not proxy.active():
        return anthropic.Anthropic(api_key=API_KEY)
    import httpx2  # the SDK's HTTP client since anthropic 2.0
    # Our own transport, not proxy=: the SDK mounts the environment's
    # HTTPS_PROXY on https://, which beats the all:// mount proxy= gets, so an
    # HTTPS_PROXY in the environment would win over --proxy. With a transport
    # given, httpx2 reads no proxy from the environment.
    # verify=True (no --proxy-ca) keeps the SDK's default trust, the OS store.
    transport = httpx2.HTTPTransport(proxy=proxy.url(), verify=proxy.ssl_context() or True)
    http_client = anthropic.DefaultHttpxClient(transport=transport)
    return anthropic.Anthropic(api_key=API_KEY, http_client=http_client)


if API_KEY == "sk-ant-test-mock-key":
    class MockClient:
        pass
    client = MockClient()
    client.messages = MockClient()
    client.messages.create = None
else:
    class _LazyClient:
        """The Anthropic client, built on first use. Importing the SDK took
        1.3 s warm and 4.9 s cold before the prompt appeared, and OAuth turns
        go through the Claude CLI and never need it."""

        def __init__(self):
            self._client = None
            self._lock = threading.Lock()

        def __getattr__(self, name):
            with self._lock:
                if self._client is None:
                    self._client = _new_client()
            return getattr(self._client, name)

    client = _LazyClient()


def _display_path(path: str) -> str:
    """Project-relative, forward-slash path; absolute only if outside cwd."""
    try:
        rel = os.path.relpath(path)
    except ValueError:  # different drive on Windows
        return path.replace("\\", "/")
    return (path if rel.startswith("..") else rel).replace("\\", "/")


def _describe_tool_call(name: str, tool_input) -> str:
    """One-line label for a CLI agent tool call, e.g. 'Read llm_light/llm.py'."""
    inp = tool_input if isinstance(tool_input, dict) else {}
    for key in ("file_path", "notebook_path", "pattern", "command", "url", "query", "path"):
        val = inp.get(key)
        if isinstance(val, str) and val.strip():
            if key in ("file_path", "notebook_path", "path"):
                val = _display_path(val)
            val = " ".join(val.split())
            if len(val) > 80:
                val = val[:77] + "..."
            return f"{name} {val}"
    return name


def _report_denied_commands(denials) -> None:
    """Tell the user which commands the agent was not allowed to run, and how
    to allow them (the agent itself only sees an error)."""
    commands = []
    for d in denials or []:
        cmd = ((d or {}).get("tool_input") or {}).get("command")
        if isinstance(cmd, str) and cmd.strip() and cmd not in commands:
            commands.append(" ".join(cmd.split()))
    if not commands:
        return
    print(f"\n  {_ANSI_DIM}{_SYM_TOOL} not allowed to run:{_ANSI_RESET}")
    for cmd in commands[:3]:
        print(f"    {_ANSI_DIM}{cmd[:100]}{_ANSI_RESET}")
    print(f"  {_ANSI_DIM}  allow a command prefix with /allow <prefix>, --allow-command \"<prefix>\""
          f" or LLM_LIGHT_ALLOW_COMMANDS{_ANSI_RESET}", flush=True)


def _find_cli() -> str | None:
    return shutil.which("claude")


def _effort_flags() -> list:
    """/effort pins it on the CLI too. A routed turn adds nothing, so its command line
    stays as it was."""
    return ["--effort", state.pinned_effort] if state.pinned_effort else []


def _project_has_notebooks() -> bool:
    from llm_light.skeleton import _get_cached_paths
    return any(path.suffix == ".ipynb" for path in _get_cached_paths())


def _agent_tools() -> str:
    """The --tools list for an agent turn: what this mode can use and nothing else.

    Without it the CLI sends every built-in schema on every model round: 14,874 input
    tokens against 3,911 for the default list on a one-word question (claude 2.1.316).
    It also offered tools that act outside the turn, which reads untrusted repo text:
    Task and CronCreate ran with no permission prompt. --disallowed-tools stays as the
    backstop, since one CLI release ignored --tools.

    NotebookEdit costs 630 tokens a round and is only offered where there are notebooks,
    because Edit refuses .ipynb. The web tools come with bypass, or in any mode with
    --web, which also allows them (_web_rules): offered alone, a -p run denies them.
    """
    from llm_light import permissions
    web = ["WebSearch", "WebFetch"] if config.WEB_ACCESS else []
    if permissions.plan():
        return ",".join(["Read", "Grep", "Glob"] + web)
    names = ["Read", "Grep", "Glob", "Edit", "Write"]
    if _project_has_notebooks():
        names.append("NotebookEdit")
    if permissions.bypass():
        names += ["Bash", "PowerShell", "WebFetch", "WebSearch"]
    else:
        # The same shells the caller leaves off --disallowed-tools.
        shells = {config.command_rule(c)[0] for c in config.ALLOWED_COMMANDS}
        names += [shell for shell in ("Bash", "PowerShell") if shell in shells] + web
    return ",".join(names)


def _web_rules() -> list:
    """Allow rules for --web outside bypass. A -p run has no one to ask, so a web tool
    without a rule is denied (claude 2.1.322)."""
    from llm_light import permissions
    return ["WebSearch", "WebFetch"] if config.WEB_ACCESS and not permissions.bypass() else []


# The CLI runs a full agent loop (read files, edit, re-read), so a multi-file
# change routinely takes several minutes while streaming events the whole
# time. Kill it only when it goes silent; the overall cap is a backstop.
_CLI_IDLE_TIMEOUT_SECS = 300
_STDERR_KEEP = 20_000  # characters of the CLI's stderr kept for error messages
# Every built-in CLI tool, denied by name for tool-free calls.
_ALL_CLI_TOOLS = ",".join([
    "Bash", "PowerShell", "Edit", "MultiEdit", "Write", "NotebookEdit", "Read", "Glob",
    "Grep", "LS", "WebFetch", "WebSearch", "Task", "Agent", "TodoWrite",
])
_CLI_MAX_SECS = 3600


class _ResumeRefused(RuntimeError):
    """A --resume run failed before it showed or did anything, so running the turn
    on the whole prompt repeats nothing."""


_SESSION_ID = re.compile(r"[\w-]{1,128}")


def _cli_session_home() -> str:
    """This run's isolated home for the conversation. Resuming needs the transcript the
    CLI wrote under it, so it outlives a call, unlike the one a hidden call gets."""
    import tempfile
    with state.lock:
        if state.cli_home is None:
            state.cli_home = tempfile.mkdtemp(prefix="llm_light_home_")
            atexit.register(_remove_cli_home)
        return state.cli_home


def _remove_cli_home() -> None:
    with state.lock:
        home, state.cli_home, state.cli_session = state.cli_home, None, None
        state.cli_resume_failed = False
    if home:
        shutil.rmtree(home, ignore_errors=True)


def _session_to_resume(model: str) -> str | None:
    """The CLI session id this turn continues, or None to start a new one."""
    if not config.CLI_RESUME or state.cli_resume_failed:
        return None
    with state.lock:
        session = state.cli_session
        if session and session["model"] != model:
            # Its cached prefix is per model, so a resume would pay for the whole
            # session again; the new model gets the history as llm_light keeps it.
            session = state.cli_session = None
        elif session and time.time() - session["at"] >= config.CACHE_TTL_SECS:
            # The entry has expired, so a resume would write the whole session again:
            # 51,583 tokens and $0.2066 for a one-word turn after 65 idle minutes, against
            # 4,680 and $0.0188 on the whole prompt. The agent reads again what it needs.
            session = state.cli_session = None
    return session["id"] if session else None


_MAX_CHANGED_NAMED = 20


def _changed_files_note() -> str | None:
    """Text for a resumed turn naming the files that changed since the last one, or None
    if that cannot be told, so the turn must start over.

    A resumed session remembers what it read and edited. Asked about a file changed
    between turns, it answered from memory: "LIMIT is 42", in a file that said 77
    (claude 2.1.316). The CLI says nothing on a -p resume, so this does.
    """
    from llm_light import git_manager
    changed = git_manager.changed_since(state.cli_tree)
    if changed is None:
        return None
    if not changed:
        return ""
    state.cli_tree = git_manager.tree_state()  # a lint retry in this turn need not repeat it
    named = ", ".join(changed[:_MAX_CHANGED_NAMED])
    more = f" and {len(changed) - _MAX_CHANGED_NAMED} more" if len(changed) > _MAX_CHANGED_NAMED else ""
    return ("Files changed outside this conversation since your last reply, so what you "
            f"read or edited earlier may be out of date: {named}{more}\n\n")


def _remember_session(session_id, model: str, usage) -> None:
    """Keep the session the turn ran in, and make usage this turn's alone: the CLI's
    usage is per run, but on a resume its total_cost_usd is the whole session's."""
    if not (isinstance(session_id, str) and _SESSION_ID.fullmatch(session_id)):
        with state.lock:
            state.cli_session = None
        return
    total = usage.cost_usd
    with state.lock:
        before = state.cli_session["cost"] if state.cli_session else 0.0
        state.cli_session = {"id": session_id, "model": model, "at": time.time(),
                             "cost": total if total is not None else before}
    from llm_light import git_manager
    state.cli_tree = git_manager.tree_state()
    if total is not None:
        usage.cost_usd = total - before if total >= before else total


def _make_cli_subprocess_call(
    prompt: str,
    model: str = "",
    extra_flags: list | None = None,
    render: bool = True,
    tools: bool = True,
    resume: str | None = None,
    conversation: bool = False,
) -> tuple[str, any, str | None]:
    """
    Execute the official 'claude' CLI binary as a subprocess for OAUTH mode.
    Returns (reply_text, usage, session_id).
    Handles the 8,191 character limit on Windows by using temporary context files.

    conversation: run in the session's kept home (_cli_session_home), so a later call
    can resume this one. resume: the session id to continue; the prompt is then only
    the new message. Hidden calls pass neither and leave nothing behind.
    """
    import shutil
    import tempfile
    import subprocess
    import json

    # 1. Determine the 'claude' CLI binary path
    # On Windows, we use the bare command string 'claude' and shell=True.
    # This allows the shell to find the official '.cmd' or '.ps1' shims which
    # set up the Bun/NPM environment correctly. Resolving full path can bypass these shims.
    if os.name == 'nt':
        claude_bin = "claude"
    else:
        claude_bin = shutil.which("claude")
        if not claude_bin:
            raise RuntimeError("Claude CLI binary not found. Please install with 'npm install -g @anthropic-ai/claude-code'")

    # 2. Build the command
    current_os = os.name
    temp_context_file = None
    temp_system_prompt_file = None
    isolated_home = None  # temp dir used to neutralize CLAUDE.md auto-discovery

    try:
        # Prepare the environment
        env = proxy.child_env(os.environ.copy())

        # Inject the automation token on all platforms.
        # On Linux/macOS: primary auth mechanism (no Credential Manager).
        # On Windows: fallback — CLI prefers the Credential Manager, but will use
        # this env var if no Credential Manager entry exists.
        if config.AUTH_TOKEN and config.AUTH_TOKEN.startswith("sk-ant-oat01"):
            env["CLAUDE_CODE_OAUTH_TOKEN"] = config.AUTH_TOKEN

        # Isolate HOME/USERPROFILE so the Claude CLI's CLAUDE.md auto-discovery
        # cannot pull in the user's personal ~/.claude/CLAUDE.md. Without this,
        # instructions like "always prefer ctx_read/ctx_shell MCP tools" leak
        # into the model's context and it tries tools it does not have here.
        # The `--bare`
        # CLI flag would also disable this, but `--bare` forbids OAuth reads
        # even when CLAUDE_CODE_OAUTH_TOKEN is set, so it breaks subscription
        # users. This HOME-override sidesteps that: we keep OAuth auth via the
        # env var (or by copying the real .credentials.json into the fake HOME)
        # while neutralizing user-memory leakage.
        import tempfile as _tempfile
        import shutil as _shutil
        isolated_home = _cli_session_home() if conversation else _tempfile.mkdtemp(prefix="llm_light_home_")
        fake_claude_dir = Path(isolated_home) / ".claude"
        fake_claude_dir.mkdir(parents=True, exist_ok=True)
        (fake_claude_dir / "CLAUDE.md").write_text("", encoding="utf-8")
        # Copy real credentials.json so OAuth still resolves when the env-var
        # token path isn't available (e.g., user only has .credentials.json,
        # not the sk-ant-oat01 automation token).
        real_creds = Path(os.path.expanduser("~")) / ".claude" / ".credentials.json"
        if real_creds.is_file():
            try:
                _shutil.copy2(str(real_creds), str(fake_claude_dir / ".credentials.json"))
            except OSError:
                pass
        env["HOME"] = isolated_home
        env["USERPROFILE"] = isolated_home

        # The HOME override does not cover a repo that lives under the
        # user's home (~/code/x): the CLI walks up parent directories for
        # project memory and finds ~/.claude/CLAUDE.md as an ancestor's
        # .claude/CLAUDE.md. Exclude it by its real path as well.
        real_user_md = (
            os.path.expanduser("~").replace("\\", "/") + "/.claude/CLAUDE.md"
        )
        settings = {"claudeMdExcludes": [real_user_md]}
        from llm_light import permissions
        # Bypass runs any command, chained or not, so no guard; plan mode
        # disallows both shells, so the guard would never fire.
        if tools and config.ALLOWED_COMMANDS and permissions.mode() in (
                permissions.DEFAULT, permissions.ACCEPT_EDITS):
            # An allow rule covers only a command's first statement, so
            # `echo a && touch b` ran under Bash(echo:*) (issue #70). The
            # guard blocks chaining for both shells before the rule is read.
            from llm_light import cli_shell_guard
            guard = (f'"{Path(sys.executable).as_posix()}" -I '
                     f'"{Path(cli_shell_guard.__file__).as_posix()}"')
            settings["hooks"] = {"PreToolUse": [{
                "matcher": "Bash|PowerShell",
                "hooks": [{"type": "command", "command": guard}],
            }]}
        if tools:
            # The user's own hooks (~/.llm_light/hooks.json), after the guard: one must
            # not run first and change the command the guard is about to check.
            from llm_light import hooks as _hooks
            for event, groups in _hooks.cli_hooks().items():
                settings.setdefault("hooks", {}).setdefault(event, []).extend(groups)
        settings_path = Path(isolated_home) / "llm_light_settings.json"
        settings_path.write_text(json.dumps(settings), encoding="utf-8")

        # The user's MCP servers (~/.llm_light/mcp.json), for agent turns outside plan
        # mode. A -p run denies every MCP call without an allow rule (claude 2.1.321:
        # permission_denials named the tool), so each server gets mcp__<name>.
        mcp_args, mcp_rules = [], []
        servers = mcp_servers.configured() if tools and not permissions.plan() else {}
        if servers:
            mcp_path = Path(isolated_home) / "llm_light_mcp.json"
            mcp_path.write_text(json.dumps(mcp_servers.cli_config(servers)), encoding="utf-8")
            os.chmod(mcp_path, 0o600)  # its env and headers may hold tokens
            mcp_args = ["--mcp-config", mcp_path.as_posix()]
            if not permissions.bypass():
                mcp_rules = mcp_servers.allow_rules(servers)

        # On Windows, ensure critical path variables are present for the Bun-based CLI to find its profile
        if current_os == 'nt':
            # Note: USERPROFILE was just overridden above to isolated_home.
            # APPDATA/LOCALAPPDATA/HOMEDRIVE/HOMEPATH intentionally remain the
            # real user's values so things like Node caches keep working.
            real_home = os.path.expanduser('~')  # real user HOME for app caches
            env.setdefault('APPDATA', os.environ.get('APPDATA', str(Path(real_home) / "AppData" / "Roaming")))
            env.setdefault('LOCALAPPDATA', os.environ.get('LOCALAPPDATA', str(Path(real_home) / "AppData" / "Local")))
            env.setdefault('HOMEDRIVE', os.environ.get('HOMEDRIVE', 'C:'))
            env.setdefault('HOMEPATH', os.environ.get('HOMEPATH', real_home.split(':', 1)[1] if ':' in real_home else real_home))

        # The prompt and the system prompt never go on the command line. cmd.exe stops at
        # 8,191 characters and Linux at 131,072 per argument, so a long conversation
        # failed there with "Argument list too long" (#183). The prompt reaches -p on
        # stdin, from its file (see TestCliPromptOnStdin: an @file mention lost the
        # whole prompt past 24k to 34k tokens, with no error); the system prompt goes
        # through --system-prompt-file.
        processed_extra_flags = list(extra_flags) if extra_flags else []

        # Write main prompt to temp file. newline="" keeps its bytes as written.
        fd, path = tempfile.mkstemp(suffix=".md", prefix="llm_light_ctx_")
        temp_context_file = path
        with os.fdopen(fd, 'w', encoding='utf-8', newline="") as f:
            f.write(prompt)
        prompt_args = []

        # Check for --system-prompt in extra_flags and move it to a temp file too
        new_flags = []
        i = 0
        while i < len(processed_extra_flags):
            flag = processed_extra_flags[i]
            if flag == "--system-prompt" and i + 1 < len(processed_extra_flags):
                # Next item is the system prompt text - move it to a temp file
                system_prompt_text = processed_extra_flags[i + 1]
                fd, path = tempfile.mkstemp(suffix=".md", prefix="llm_light_sys_")
                temp_system_prompt_file = path
                with os.fdopen(fd, 'w', encoding='utf-8') as f:
                    f.write(system_prompt_text)
                safe_sys_path = Path(temp_system_prompt_file).as_posix()
                # --system-prompt-file, not `--system-prompt @path`: the
                # CLI takes the latter literally, so the skeleton never
                # reached the model (verified with claude 2.1.310).
                new_flags.append("--system-prompt-file")
                new_flags.append(safe_sys_path)
                i += 2
            else:
                new_flags.append(flag)
                i += 1
        processed_extra_flags = new_flags

        # No --bare on any OS: it never reads OAuth credentials, so subscription
        # users get "Not logged in" (verified with claude 2.1.310 even with
        # CLAUDE_CODE_OAUTH_TOKEN set and .credentials.json present).
        # stream-json + --verbose + --include-partial-messages gives us per-
        # token content_block_delta events so we can echo text as the model
        # generates it, instead of the old blocking subprocess.run() that
        # showed nothing but "Processing…" for up to 3 minutes.
        #
        # Permissions: acceptEdits lets the agent edit files without asking.
        # With Bash enabled the CLI also runs commands it classifies as
        # read-only; any other command needs an allow rule. With -p and stdin=DEVNULL an
        # unapproved one is denied (the model gets an error), never left
        # waiting on a prompt. config.ALLOWED_COMMANDS is the user's opt-in
        # list, e.g. the test command, so the agent can check its own edits.
        # Plan mode (read-only) runs the CLI in its own plan mode with every
        # writing tool and both shells disallowed. Bypass (--dangerously-skip-
        # permissions) runs it with bypassPermissions: any edit, any command.
        allow_rules = False
        if tools and permissions.plan():
            permission_mode = "plan"
            disallowed = "PowerShell,Bash,Edit,Write,NotebookEdit"
        elif tools and permissions.bypass():
            permission_mode = "bypassPermissions"
            disallowed = ""
        elif tools:
            permission_mode = "acceptEdits"
            # A shell stays off unless the user allowlisted a command for it.
            shells = {config.command_rule(c)[0] for c in config.ALLOWED_COMMANDS}
            disallowed = ",".join(t for t in ("PowerShell", "Bash") if t not in shells)
            allow_rules = bool(config.ALLOWED_COMMANDS)
        else:
            # A hidden call over text that may quote repo content (the
            # history summary): no tools at all. --tools "" alone is not
            # relied on, since CLI 2.1.118 ignored it; with the default
            # mode and -p, any edit is denied rather than auto-accepted.
            permission_mode = "default"
            disallowed = _ALL_CLI_TOOLS
        command = [claude_bin]
        command += [
            "-p", *prompt_args,
            "--output-format", "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--permission-mode", permission_mode,
            # Only llm_light's own settings apply. A repo's
            # .claude/settings*.json could add allow rules or hooks (which run
            # commands) and its .mcp.json could add servers. This also stops
            # the CLI loading the repo's CLAUDE.md, which the skeleton prompt
            # already carries (skeleton._in_prompt).
            "--setting-sources", "user",
            "--strict-mcp-config",
            *mcp_args,
            "--settings", settings_path.as_posix(),
            *(["--disallowed-tools", disallowed] if disallowed else []),
        ]
        command += ["--tools", _agent_tools() if tools else ""]
        rules = [f"{tool}({prefix}:*)" for tool, prefix in map(config.command_rule, config.ALLOWED_COMMANDS)
                 ] if allow_rules else []
        rules += _web_rules() if tools else []
        # Read rules, not --add-dir, which would let the agent write there too.
        rules += [config.read_rule(d) for d in config.EXTRA_DIRS] if tools and not permissions.bypass() else []
        if rules or mcp_rules:
            command += ["--allowedTools", ",".join(rules + mcp_rules)]
        if model:
            command += ["--model", model]
        command += _effort_flags()
        if processed_extra_flags:
            command += processed_extra_flags
        if resume:
            # The snapshot would resend the first turn's system prompt for the whole
            # session, so a skeleton rebuilt after an edit would never reach the model.
            command += ["--resume", resume, "--system-prompt-snapshot", "off"]

        # 3. Execute (streamed)
        # - stdin is DEVNULL, or the prompt's file, so the child can never
        #   block waiting on an inherited stdin (observed as silent
        #   "Processing..." hangs): a file ends, where a pipe could wait.
        # - Popen + line-by-line stdout so stream-json events surface as
        #   they arrive. A watchdog thread enforces the overall timeout
        #   (Popen has no timeout on iteration).
        # - shell=True on Windows ensures the Bun-based CLI finds its shim.
        import threading as _threading

        prompt_stdin = open(temp_context_file, "rb") if temp_context_file else None
        try:
            proc = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                encoding='utf-8',
                errors='replace',
                shell=(current_os == 'nt'),
                stdin=prompt_stdin or subprocess.DEVNULL,
                bufsize=1,
                # Own process group on POSIX, so a timeout or Ctrl+C kills the
                # CLI and everything it started (_kill_process_tree).
                start_new_session=_new_session(),
            )
        finally:
            # The child has its own handle; ours would stop the file being removed.
            if prompt_stdin:
                prompt_stdin.close()
        state.turn_process = proc  # Esc on Windows kills it (esc_key.py)

        # Drain stderr while the CLI runs (#273): read only after exit, a full
        # pipe (a few KB on Windows) blocked the child's next write, stdout went
        # quiet, and the idle watchdog killed a turn that was still working.
        stderr_buf: list = []

        def _drain_stderr():
            try:
                kept = 0
                for line in proc.stderr:
                    stderr_buf.append(line)
                    kept += len(line)
                    while kept > _STDERR_KEEP and len(stderr_buf) > 1:
                        kept -= len(stderr_buf.pop(0))
            except Exception:
                pass

        stderr_reader = _threading.Thread(target=_drain_stderr, daemon=True, name="claude-cli-stderr")
        stderr_reader.start()

        def _stderr_text() -> str:
            stderr_reader.join(timeout=2)
            text = "".join(stderr_buf)
            try:  # a stream that does not iterate (a test double) still has read()
                rest = proc.stderr.read()
                if isinstance(rest, str):
                    text += rest
            except Exception:
                pass
            return text

        timed_out = _threading.Event()
        idle_out = _threading.Event()
        start_time = time.monotonic()
        last_activity = [start_time]  # list so the stdout loop can update it

        def _watchdog():
            while proc.poll() is None:
                now = time.monotonic()
                if now - last_activity[0] > _CLI_IDLE_TIMEOUT_SECS:
                    idle_out.set()
                elif now - start_time > _CLI_MAX_SECS:
                    timed_out.set()
                if idle_out.is_set() or timed_out.is_set():
                    try:
                        _kill_process_tree(proc)
                    except Exception:
                        pass
                    return
                time.sleep(min(0.5, _CLI_IDLE_TIMEOUT_SECS / 4))

        _wd = _threading.Thread(target=_watchdog, daemon=True)
        _wd.start()

        # One view for the whole turn: spinner until the first token, the
        # reply as rendered markdown while it streams, a line per tool call.
        view = ResponseView("Thinking") if render else NullView()
        view.__enter__()

        reply_parts: list[str] = []
        streamed_via_delta = False
        usage_data: dict = {}
        session_id = None
        final_result_text: str | None = None
        cli_cost_usd = None
        denials = None
        # The agent narrates in separate text blocks between tool calls.
        # Without a break they print as one run-on paragraph.
        new_block = False
        after_tool = False  # the view already separates text from a tool line
        shown_tool_ids: set = set()

        def _emit_text(text):
            nonlocal new_block, after_tool
            if new_block and reply_parts:
                reply_parts.append("\n\n")
                if not after_tool:
                    view.text("\n\n")
            new_block = after_tool = False
            view.text(text)
            reply_parts.append(text)

        def _show_tool_call(block):
            nonlocal new_block, after_tool
            tool_id = block.get("id")
            if tool_id in shown_tool_ids:
                return
            shown_tool_ids.add(tool_id)
            view.tool(_describe_tool_call(block.get("name", "tool"), block.get("input")))
            view.status("Working")
            new_block = after_tool = True

        for raw_line in proc.stdout:
            last_activity[0] = time.monotonic()
            line = raw_line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue

            ev_type = event.get("type")

            if ev_type == "stream_event":
                # Per-token deltas when --include-partial-messages is active.
                inner = event.get("event", {})
                if inner.get("type") == "content_block_start":
                    block_type = (inner.get("content_block") or {}).get("type")
                    if block_type == "text":
                        new_block = True
                    elif block_type == "thinking":
                        view.status("Thinking")
                elif inner.get("type") == "content_block_delta":
                    delta = inner.get("delta", {})
                    if delta.get("type") == "text_delta":
                        text = delta.get("text", "")
                        if text:
                            _emit_text(text)
                            streamed_via_delta = True

            elif ev_type == "assistant":
                # The CLI emits one complete block per event. Text is only
                # printed here if deltas didn't already cover it.
                msg = event.get("message", {})
                for block in msg.get("content", []):
                    if block.get("type") == "tool_use":
                        _show_tool_call(block)
                    elif block.get("type") == "text" and not streamed_via_delta:
                        text = block.get("text", "")
                        if text:
                            new_block = True
                            _emit_text(text)

            elif ev_type == "result":
                final_result_text = event.get("result")
                usage_data = event.get("usage", {}) or {}
                cli_cost_usd = event.get("total_cost_usd")
                denials = event.get("permission_denials")
                session_id = event.get("session_id")

        returncode = proc.wait()

        if not reply_parts and final_result_text and returncode == 0:
            # Fallback: deltas and assistant events missing (older CLI or
            # unexpected format), so show the terminal result.
            reply_parts.append(final_result_text)
            view.text(final_result_text)
        view.close()
        if render:
            _report_denied_commands(denials)

        if resume and not reply_parts and not shown_tool_ids and (
                returncode != 0 or timed_out.is_set() or idle_out.is_set()):
            stderr_tail = _stderr_text()[-2000:]
            if "Not logged in" in stderr_tail or "Invalid API key" in stderr_tail:
                raise ClaudeNotLoggedIn("Claude CLI: Not logged in. Please run 'claude auth login' in your terminal.")
            raise _ResumeRefused(stderr_tail.strip() or f"exit code {returncode}")

        if timed_out.is_set() or idle_out.is_set():
            stderr_tail = _stderr_text()[-2000:]
            reason = (
                f"produced no output for {_CLI_IDLE_TIMEOUT_SECS:g}s"
                if idle_out.is_set()
                else f"timed out after {_CLI_MAX_SECS:g}s"
            )
            raise RuntimeError(
                f"Claude CLI {reason}. "
                f"Last stderr: {stderr_tail.strip() or '(empty)'}"
            )

        if returncode != 0:
            stderr_output = _stderr_text()
            error_output = stderr_output or (final_result_text or "")
            if "Not logged in" in error_output or "Invalid API key" in error_output:
                raise ClaudeNotLoggedIn("Claude CLI: Not logged in. Please run 'claude auth login' in your terminal.")
            raise RuntimeError(f"Claude CLI error (code {returncode}): {error_output}")

        response_text = "".join(reply_parts)

        class UsageObj:
            pass
        usage = UsageObj()
        usage.input_tokens = usage_data.get("input_tokens", 0)
        usage.output_tokens = usage_data.get("output_tokens", 0)
        usage.cache_creation_input_tokens = usage_data.get("cache_creation_input_tokens", 0)
        usage.cache_read_input_tokens = usage_data.get("cache_read_input_tokens", 0)
        # The CLI splits writes by TTL and reports the exact cost of the turn
        # (every model it ran); calculate_cost() prefers that figure.
        usage.cache_creation = usage_data.get("cache_creation")
        usage.cost_usd = cli_cost_usd

        return response_text.strip(), usage, session_id

    finally:
        state.turn_process = None
        # A turn that ends early (Ctrl+C, Esc, an error mid-stream) must not leave
        # the agent running: it edits files with permission prompts off.
        try:
            _kill_process_tree(proc)
        except NameError:
            pass  # Popen never ran

        # Always close the view (idempotent) so a raised exception does not
        # leave the spinner running on screen.
        try:
            view.close()
        except NameError:
            pass  # raised before the view existed

        # Cleanup temporary files if created
        for temp_file in (temp_context_file, temp_system_prompt_file):
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                except OSError:
                    pass

        # Cleanup the isolated HOME directory (contains only the empty
        # CLAUDE.md and a copy of .credentials.json — safe to remove). The
        # conversation's stays for the next turn, without the credentials,
        # which the next call copies again.
        if conversation:
            try:
                os.remove(Path(isolated_home) / ".claude" / ".credentials.json")
            except (OSError, TypeError):
                pass
        elif isolated_home and os.path.isdir(isolated_home):
            try:
                import shutil as _shutil
                _shutil.rmtree(isolated_home, ignore_errors=True)
            except Exception:
                pass

def _make_streaming_api_call(**create_kwargs):
    """
    Make an API call using streaming if enabled, otherwise use non-streaming.
    In OAUTH mode, routes to the official Claude CLI backend via subprocess.
    """
    from llm_light.config import AUTH_MODE

    if AUTH_MODE == "OAUTH":
        model = create_kwargs.get("model", MODEL)

        # A flattened history is one text block, so no cache boundary falls inside it
        # and every turn wrote all of it again; the files the agent read were gone too.
        # A resumed session has the earlier turns as messages, cached, reads included.
        resume = _session_to_resume(model)
        changed_note = _changed_files_note() if resume else ""
        if changed_note is None:
            resume, changed_note = None, ""
            with state.lock:
                state.cli_session = None
        sent = dict(create_kwargs, messages=create_kwargs["messages"][-1:]) if resume else create_kwargs
        system_text, prompt = transcript(sent)
        prompt = changed_note + prompt
        from llm_light import permissions
        if permissions.bypass():
            # Any command runs, so the agent edits with its own tools and
            # checks its work, as with an allowlist but without the list.
            system_text = system_text.replace(SYSTEM_PROMPT, config.AGENT_SYSTEM_PROMPT, 1)
            system_text += ("\n\nYou may run any shell command with your Bash or PowerShell "
                            "tool, for example the tests after an edit.")
        elif config.ALLOWED_COMMANDS and not permissions.plan():
            # The agent may run the tests, so it edits with its own tools and
            # can check the result (SEARCH/REPLACE lands only after the turn).
            system_text = system_text.replace(SYSTEM_PROMPT, config.AGENT_SYSTEM_PROMPT, 1)
            # Name the tool for each command, so the agent calls Bash or
            # PowerShell to match the shell the command is written for.
            by_tool = {}
            for c in config.ALLOWED_COMMANDS:
                tool, prefix = config.command_rule(c)
                by_tool.setdefault(tool, []).append(prefix)
            system_text += (
                "\n\nYou may run these shell commands to check your work, for example"
                " the tests after an edit: "
                + "; ".join(f"With the {tool} tool: {'; '.join(prefixes)}"
                            for tool, prefixes in by_tool.items())
                + ". Other commands, apart from read-only ones, will be refused."
            )

        extra_flags = ["--system-prompt", system_text]
        conversation = bool(config.CLI_RESUME and not state.cli_resume_failed)

        try:
            try:
                reply_text, usage, session_id = _make_cli_subprocess_call(
                    prompt, model=model, extra_flags=extra_flags,
                    resume=resume, conversation=conversation,
                )
            except _ResumeRefused as refused:
                # A CLI without these flags, or a session it cannot find. The history
                # still has every turn, so this run goes on without resuming.
                print(f"  {_ANSI_DIM}could not resume the CLI session ({str(refused)[:200]});"
                      f" sending the whole history from now on{_ANSI_RESET}", flush=True)
                with state.lock:
                    state.cli_session = None
                    state.cli_resume_failed = True
                conversation = False
                reply_text, usage, session_id = _make_cli_subprocess_call(
                    transcript(create_kwargs)[1], model=model, extra_flags=extra_flags,
                )
            if conversation:
                _remember_session(session_id, model, usage)
            # _make_cli_subprocess_call renders the reply as the CLI emits
            # stream-json events (ResponseView), so the caller must not
            # print it again.
            return reply_text, usage, True
        except ClaudeNotLoggedIn:
            raise
        except Exception as e:
            print(f"  {_T_ERR}  failed ({e})", flush=True)
            raise

    # API Key mode — use the anthropic client directly
    if ENABLE_STREAMING and hasattr(client.messages, 'stream'):
        try:
            return _api_tool_loop(create_kwargs)  # already streamed to stdout
        except (AttributeError, NotImplementedError):
            @retry_with_backoff
            def _call_api():
                return client.messages.create(**create_kwargs)
            response = _call_api()
            return _extract_text(response.content), response.usage, False
    else:
        @retry_with_backoff
        def _call_api():
            return client.messages.create(**create_kwargs)
        response = _call_api()
        return _extract_text(response.content), response.usage, False

# Most rounds of tool calls in one API-key turn before the model must answer.


class _TurnUsage:
    """Token usage summed over the API calls of one tool-loop turn."""

    def __init__(self):
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_creation_input_tokens = 0
        self.cache_read_input_tokens = 0
        self.cache_creation = {"ephemeral_1h_input_tokens": 0}
        self.server_tool_use = SimpleNamespace(web_search_requests=0)
        self.cost_usd = None

    def add(self, usage):
        from llm_light.ui import _count, _one_hour_writes
        if isinstance(usage, dict):  # a stream that gave no final message
            self.input_tokens += _count(usage.get("input_tokens", 0))
            self.output_tokens += _count(usage.get("output_tokens", 0))
            self.cache_creation_input_tokens += _count(usage.get("cache_creation_tokens", 0))
            self.cache_read_input_tokens += _count(usage.get("cache_read_tokens", 0))
            return
        self.input_tokens += _count(getattr(usage, "input_tokens", 0))
        self.output_tokens += _count(getattr(usage, "output_tokens", 0))
        self.cache_creation_input_tokens += _count(getattr(usage, "cache_creation_input_tokens", 0))
        self.cache_read_input_tokens += _count(getattr(usage, "cache_read_input_tokens", 0))
        self.cache_creation["ephemeral_1h_input_tokens"] += _one_hour_writes(usage)
        self.server_tool_use.web_search_requests += _count(
            getattr(getattr(usage, "server_tool_use", None), "web_search_requests", 0))


def _api_tool_loop(create_kwargs):
    """One API-key turn with read-only tools (read_file, grep, list_files).

    Without tools the model only saw the retrieved chunks and could not open
    a file retrieval missed. Edits still come back as SEARCH/REPLACE blocks in
    the reply text. Returns (reply_text, usage, streamed=True).
    """
    from llm_light import tools
    kwargs = dict(create_kwargs, tools=tools.all_tools(create_kwargs.get("model")))
    messages = list(create_kwargs["messages"])
    usage = _TurnUsage()
    texts = []
    with ResponseView("Thinking") as view:  # one view, so rounds read as one reply
        state.turn_view = view  # a question mid-turn pauses it (ui.ask_mid_turn)
        # What the tools need not repeat (#366). Each message ends in a line break, and
        # the line breaks are as read_file gives them.
        state.turn_prompt = "".join("\n" + "\n".join(_text_of(m.get("content")).splitlines()) + "\n"
                                    for m in messages if m.get("role") == "user")
        try:
            # The caller reads it: a reply cut off at max_tokens may end inside
            # an edit block (#271).
            state.last_stop_reason = _run_tool_rounds(kwargs, messages, usage, texts, view)
        except BaseException:
            # The caller never sees this usage, but the rounds were billed: /budget reads
            # the session's spend.
            if usage.input_tokens or usage.cache_read_input_tokens or usage.cache_creation_input_tokens:
                from llm_light.llm import _record_usage
                _record_usage(usage, create_kwargs.get("model"))
            raise
        finally:
            state.turn_view = None
            state.turn_prompt = ""
    return "\n\n".join(texts), usage, True


# Tools that only read: a round made of these alone runs its calls in parallel (#196).
_PARALLEL_TOOLS = frozenset({"read_file", "grep", "list_files", "fetch_chunk"})


def _call_key(block):
    """A read-only call's identity: tool and input, key order ignored. None for others."""
    if block.name not in _PARALLEL_TOOLS:
        return None
    return block.name, json.dumps(block.input, sort_keys=True, default=str)


def _already_sent(tool_use_id: str) -> str:
    return (f"Same call and input as {tool_use_id} earlier in this turn, and nothing that could "
            "change files ran since: that result still applies, so it is not repeated here.")


_LAST_ROUND = ("[That was the last round of tool calls for this question. Answer now with what you have, "
               "and say what you could not check.]")


def _with_note(output, note: str):
    """A tool's output with a line for the model after it. In the result, not as a text block
    after the results: that teaches the model to end its turn there, with nothing said."""
    if isinstance(output, list):
        return [*output, {"type": "text", "text": note}]
    return f"{output}\n\n{note}"


def _stream_round(kwargs, usage, view):
    """One request of the tool loop. A failure that passes (an overload, a dropped
    connection) repeats this request only: the rounds before it are in its messages. Not
    once text of it is on screen, which a second try would write again."""
    @retry_with_backoff
    def request():
        try:
            return stream_chat_response(client, view=view, **kwargs)
        except BaseException as e:
            shown, billed = getattr(e, "partial", ("", {}))
            usage.add(billed)
            e.repeatable = not shown.strip()
            raise
    try:
        return request()
    except ValueError:
        # Tool input the SDK could not parse (eager input streaming).
        # Retry the request once; a second failure is a real error.
        return request()


def _run_tool_rounds(kwargs, messages, usage, texts, view):
    """Run the model and its tool calls; return the last stop_reason.

    A read-only call repeated with the same input later in the turn gets a one-line note
    naming the earlier result instead of its output again (#326): every round resends
    the turn's messages, so a repeated 40,000-character read was paid for twice on every
    later round. shell and MCP tools may change files, so they reset that memory; a
    failed call is not remembered, so its repeat runs."""
    from llm_light import tools
    stop = None
    sent: dict = {}   # _call_key -> tool_use_id of the result that holds it
    for step in range(_API_TOOL_STEPS + 1):
        kwargs["messages"] = messages
        text, usage_dict = _stream_round(kwargs, usage, view)
        message = usage_dict.get("message")
        usage.add(message.usage if message is not None else usage_dict)
        if text and text.strip():
            texts.append(text.strip())
        stop = getattr(message, "stop_reason", None) if message is not None else None
        if stop == "pause_turn" and step < _API_TOOL_STEPS:
            # The server's own tool loop (a web search) stopped at its iteration limit.
            # Sending its content back, with no new user message, resumes it.
            messages = messages + [{"role": "assistant", "content": message.content}]
            continue
        # Only a completed tool_use turn runs tools: never on max_tokens (the
        # input may be cut off) or refusal.
        if stop != "tool_use":
            return stop
        if step == _API_TOOL_STEPS:
            print(f"  {_T_ERR}  stopped after {_API_TOOL_STEPS} rounds of tool calls", flush=True)
            return stop
        calls = [b for b in message.content if getattr(b, "type", None) == "tool_use"]
        for block in calls:
            view.tool(_describe_tool_call(block.name, block.input))
        view.status("Working")
        if len(calls) > 1 and all(b.name in _PARALLEL_TOOLS for b in calls):
            # Read-only calls do not depend on one another: run them together (#196).
            # A round with shell or an MCP tool stays in order: one may depend on
            # another, and an MCP call may stop to ask the user.
            first = {}   # key -> the block of this round that runs it
            for b in calls:
                if _call_key(b) not in sent:
                    first.setdefault(_call_key(b), b)
            to_run = list(first.values())
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=max(1, min(len(to_run), 8))) as pool:
                ran = dict(zip((b.id for b in to_run),
                               pool.map(lambda b: tools.run_tool(b.name, b.input), to_run)))
            outcomes = []
            for b in calls:
                k = _call_key(b)
                if b.id in ran:
                    outcomes.append(ran[b.id])
                    if not ran[b.id][1]:
                        sent[k] = b.id
                elif k in sent:
                    outcomes.append((_already_sent(sent[k]), False))
                else:   # a repeat of a call in this round that failed: the same error
                    outcomes.append(ran[first[k].id])
        else:
            outcomes = []
            for b in calls:
                k = _call_key(b)
                if k is not None and k in sent:
                    outcomes.append((_already_sent(sent[k]), False))
                    continue
                outcome = tools.run_tool(b.name, b.input)
                outcomes.append(outcome)
                if k is None:
                    sent.clear()   # shell or an MCP tool may have changed files
                elif not outcome[1]:
                    sent[k] = b.id
        results = []
        for block, (output, is_error) in zip(calls, outcomes):
            result = {"type": "tool_result", "tool_use_id": block.id, "content": output}
            if is_error:
                result["is_error"] = True
            results.append(result)
        if results and step == _API_TOOL_STEPS - 1:
            results[-1]["content"] = _with_note(results[-1]["content"], _LAST_ROUND)
        # One moving cache breakpoint on the newest results keeps the request
        # within the 4-breakpoint limit while each round reads the last one.
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), list):
                for b in m["content"]:
                    if isinstance(b, dict) and b.get("type") == "tool_result":
                        b.pop("cache_control", None)
        if results:
            results[-1]["cache_control"] = {"type": "ephemeral"}
        messages = messages + [
            {"role": "assistant", "content": message.content},  # thinking blocks included, unchanged
            {"role": "user", "content": results},
        ]
    return stop


class ClaudeProvider(Provider):
    name = "claude"
    capabilities = frozenset({base.CACHING, base.EFFORT, base.TOP_TIER, base.USD_BUDGET,
                              base.USAGE, base.AGENT, base.SHELL, base.IMAGES, base.MCP})

    def model_label(self, routed_model: str) -> str:
        return routed_model

    def diagnose(self) -> list:
        from llm_light.ui import access_label
        found = []
        if config.API_KEY:
            found.append((base.OK, f"Access: {access_label(config.API_KEY_SOURCE) or 'API key'}"))
        elif config.AUTH_TOKEN:
            found.append((base.OK, f"Access: {access_label(config.API_KEY_SOURCE) or 'Claude subscription'}"))
        else:
            found.append((base.PROBLEM, "Access: no credentials found; run claude auth login, "
                                        "or set ANTHROPIC_API_KEY"))
        path = _find_cli()
        if path:
            found.append((base.OK, f"claude CLI: {path}"))
        elif not config.API_KEY:
            found.append((base.PROBLEM, "claude CLI not found: a subscription turn needs it"))
        else:
            found.append((base.NOTE, "claude CLI not found: only a subscription needs it"))
        return found

    def require_auth(self) -> None:
        """Exit if no credential was found. main() calls it once the arguments
        are parsed, not at import, so --help works on a fresh install (#101)."""
        from llm_light.ui import _T_ERR, _T_SYS, _ANSI_CYAN, _ANSI_RESET, _ANSI_BOLD
        if not config.AUTH_MODE or (config.AUTH_MODE == "OAUTH"
                                    and not config.AUTH_TOKEN and not config.API_KEY):
            print(f"\n  {_T_ERR}  No authentication found.", file=sys.stderr)
            print(f"  {_T_SYS}  To use your Claude Pro subscription:", file=sys.stderr)
            print(f"          {_ANSI_CYAN}claude auth login{_ANSI_RESET}\n", file=sys.stderr)
            print(f"  {_T_SYS}  Or set {_ANSI_BOLD}ANTHROPIC_API_KEY{_ANSI_RESET} in your environment.", file=sys.stderr)
            sys.exit(1)

    def offer_login(self, retry) -> None:
        """After NotLoggedIn: offer `claude setup-token`, save the token, then retry()."""
        print(f"\n  {_T_ERR}  Claude CLI is not logged in.")
        choice = choose("Set up a long-lived automation token?",
                        [("yes", "Yes, run claude setup-token"), ("no", "No")])
        if choice == "yes":
            claude_bin = shutil.which("claude")
            if claude_bin:
                print(f"  {_T_SYS}  Launching 'claude setup-token'…")
                print(f"  {_ANSI_DIM}Follow the browser prompt, then paste the token below.{_ANSI_RESET}")
                subprocess.run([claude_bin, "setup-token"])
                print(f"\n  Automation Token: ", end="", flush=True)
                try:
                    new_token = input().strip()
                    if new_token.startswith("sk-ant-oat01"):
                        token_path = Path.home() / ".llm_light_automation_token"
                        token_path.write_text(new_token, encoding="utf-8")
                        print(f"  {_T_SYS}  Token saved to {token_path}")
                        config.API_KEY, config.AUTH_MODE, config.API_KEY_SOURCE, config.AUTH_TOKEN = config._resolve_api_key()
                        retry()
                    else:
                        print(f"  {_T_ERR}  Token must start with 'sk-ant-oat01'.")
                except (KeyboardInterrupt, EOFError):
                    print(f"\n  {_T_SYS}  Cancelled.")
            else:
                print(f"  {_T_ERR}  Claude CLI not found. Install with: npm install -g @anthropic-ai/claude-code")
        else:
            print(f"  {_T_SYS}  Proceeding without auth. Requests will likely fail.")

    def complete(self, request: dict):
        try:
            return _make_streaming_api_call(**request)
        except Exception as e:
            text = _api_error_text(e)
            if text is None:
                raise
            raise base.ProviderError(text) from e

    def start_mcp(self, servers: dict) -> list:
        """A subscription's CLI agent starts the servers itself each turn; with an API key
        llm_light connects now, before the first turn fixes the tool list."""
        if config.AUTH_MODE == "OAUTH":
            return mcp_servers.cli_status_lines(servers)
        return mcp_servers.start(servers)

    def turn_done(self) -> None:
        """Files the agent or an edit changed this turn are ones the session knows about."""
        if state.cli_session:
            from llm_light import git_manager
            state.cli_tree = git_manager.tree_state()

    def warm(self, quiet: bool = False) -> None:
        if AUTH_MODE == "OAUTH":
            return
        from llm_light import tools as _tools
        from llm_light.llm import plan_skeleton, touch_skeleton
        skeleton, _ = plan_skeleton()   # the entry the conversation's turns read (#364)
        with state.lock:
            # The cache is per model, so warm the one the next turn reads: the
            # --model or /model pin, else the session model ROUTE_ONCE set on
            # the first turn (or --continue restored).
            model = state.pinned_model or state.session_model
        if model is None:
            # No turn yet, or LLM_LIGHT_ROUTE_ONCE=0: the next turn's model is
            # unknown. A guess is a 1-hour write that a turn on another model
            # never reads (most questions route to Haiku, not MODEL), and the
            # first turn writes its own model's entry anyway.
            return
        try:
            response = client.messages.create(
                model=model,
                # 0 = prefill only: writes the cache, bills no output tokens.
                max_tokens=0,
                # Tools render before the system prompt in the cache prefix; warm
                # with the same list the turns send, or this warms nothing they use.
                tools=_tools.all_tools(model),
                system=_build_system_blocks(skeleton),
                messages=[{"role": "user", "content": "ok"}],
                # Effort is rendered into the prompt; warm at the level turns send.
                output_config={"effort": BASE_EFFORT},
                extra_headers=_EXTENDED_CACHE_HEADERS,
            )
            touch_skeleton()
            cost = calculate_cost(response.usage, model)
            _accumulate_usage(response.usage, model)
            with state.lock:
                state.session_cost += cost

            if not quiet:
                print_stats(response.usage, label="Cache warm", model=model)
        except Exception as e:
            if quiet:
                notify(f"cache warm failed: {e}", error=True)
            else:
                print(f"{_T_ERR} Cache warm failed: {e}")

    def summarize(self, instructions: str):
        if AUTH_MODE == "OAUTH":
            # No API key in this mode: the summary goes through the CLI too.
            text, usage, _ = _make_cli_subprocess_call(
                instructions, model=SUMMARY_MODEL,
                extra_flags=["--system-prompt", "You summarize conversations."],
                render=False,
                tools=False,  # the turns may quote repo text; nothing may act on it
            )
            return _nonempty_summary(text), usage

        @retry_with_backoff
        def _call_api():
            return client.messages.create(
                model=SUMMARY_MODEL,
                # Thinking is always on and shares this cap with the summary.
                max_tokens=4_000,
                output_config={"effort": "low"},
                messages=[{"role": "user", "content": instructions}],
            )

        response = _call_api()
        # Thinking is on, so the first block may be a thinking block (#272).
        text = "".join(b.text for b in response.content if getattr(b, "type", None) == "text")
        return _nonempty_summary(text), response.usage


def _nonempty_summary(text: str) -> str:
    """The summary, stripped; an empty one is a failure, so compression falls
    back to truncating and /compact leaves the conversation as it was."""
    text = text.strip()
    if not text:
        raise ValueError("the summary came back empty")
    return text


PROVIDER = ClaudeProvider()
