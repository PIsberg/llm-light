import math
import os
import sys
from pathlib import Path

# Configure UTF-8 output as early as possible (config is the first module
# imported by __init__.py) so that ui.py's _UNICODE detection sees UTF-8
# rather than the cp1252 default on Windows.
if os.name == 'nt':
    for _s in (sys.stdout, sys.stderr):
        try:
            if hasattr(_s, 'reconfigure'):
                _s.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass

from llm_light.testing import is_test_mode_enabled, get_test_api_key

def env_get(name: str, default: str | None = None) -> str | None:
    """Return LLM_LIGHT_<name>, else default."""
    value = os.environ.get("LLM_LIGHT_" + name)
    return default if value is None else value


# The project was called claude_light before it supported Gemini and Codex. The
# old names were read for one release and are not any more (#119).
_LEGACY_HOME_FILES = (
    (".claude_light_automation_token", ".llm_light_automation_token"),
    (".claude_light_stats.json", ".llm_light_stats.json"),
    (".claude_light_sessions", ".llm_light_sessions"),
)


def legacy_notices() -> list:
    """One line per pre-rename setting or home file still present, naming its new name.

    None of them is read. main() prints these at startup, because a setting
    that silently stops applying can matter: CLAUDE_LIGHT_PROXY would no longer
    route the model traffic through the proxy.
    """
    notices = [f"{var} is no longer read; rename it LLM_LIGHT_{var[len('CLAUDE_LIGHT_'):]}."
               for var in sorted(os.environ) if var.startswith("CLAUDE_LIGHT_")]
    import pathlib  # not the module's Path: --test-mode swaps that for a mock
    home = pathlib.Path.home()
    for old, new in _LEGACY_HOME_FILES:
        if (home / old).exists() and not (home / new).exists():
            notices.append(f"~/{old} is no longer read; rename it ~/{new}.")
    return notices


try:
    from tree_sitter import Language, Parser as TSParser
    _TREESITTER_AVAILABLE = True
except ImportError:
    _TREESITTER_AVAILABLE = False
    print(
        "[Warning] tree-sitter not installed. Falling back to whole-file chunking.\n"
        "  pip install tree-sitter tree-sitter-java tree-sitter-python "
        "tree-sitter-go tree-sitter-rust tree-sitter-javascript tree-sitter-typescript"
    )

is_test_mode = is_test_mode_enabled()

def _get_pro_token() -> str:
    """Read Claude CLI credentials. Prioritize the automation token if it exists."""
    # 1. Check for the local automation token (most reliable for subprocesses on Windows)
    auto_token_path = Path.home() / ".llm_light_automation_token"
    if auto_token_path.exists():
        try:
            return auto_token_path.read_text(encoding="utf-8").strip()
        except Exception:
            pass

    # 2. Fallback to the official Claude CLI credentials (from ~/.claude/.credentials.json)
    cred_path = Path.home() / ".claude" / ".credentials.json"
    if cred_path.exists():
        try:
            import json
            data = json.loads(cred_path.read_text(encoding="utf-8"))
            return data.get("claudeAiOauth", {}).get("accessToken", "")
        except Exception:
            pass
    return ""

def _resolve_api_key() -> tuple[str, str, str, str]:
    """Return (api_key, auth_mode, source, auth_token)."""
    if is_test_mode:
        return get_test_api_key(), "API_KEY", "Test", get_test_api_key()
    
    # 1. Check environment variable
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if key:
        return key, "API_KEY", "Environment", key
    
    # 2. The user's own dotfile
    k = _dotfile_key(Path.home() / ".anthropic")
    if k:
        return k, "API_KEY", "Dotfile (.anthropic)", k

    # 3. The Claude CLI Pro subscription (via CLI subprocess)
    pro_token = _get_pro_token()
    project_key = _dotfile_key(Path(".env"))
    if pro_token:
        # We don't actually use the token directly anymore in llm.py,
        # but presence of the token confirms the user is logged in to the CLI.
        # A project's .env key comes after the login: apps built on the API keep
        # theirs there, and reading it first billed that key per token in this
        # one project (#277). Export ANTHROPIC_API_KEY to use it.
        source = "Claude CLI (Pro Subscription), .env key skipped" if project_key \
            else "Claude CLI (Pro Subscription)"
        return "", "OAUTH", source, pro_token

    # 4. The project's .env, when there is no login
    if project_key:
        return project_key, "API_KEY", "Dotfile (.env)", project_key

    return "", "OAUTH", "None", ""


def _dotfile_key(path: Path) -> str:
    """ANTHROPIC_API_KEY from a KEY=value file, or "" when there is none."""
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("ANTHROPIC_API_KEY=") and not line.startswith("#"):
                k = line.split("=", 1)[1].strip().strip('"').strip("'")
                if k:
                    return k
    except OSError:
        pass
    return ""

API_KEY, AUTH_MODE, API_KEY_SOURCE, AUTH_TOKEN = _resolve_api_key()
ECONOMY_MODE = "USD" if AUTH_MODE == "API_KEY" else "TOKENS"

MODEL_HAIKU             = "claude-haiku-5-5"
MODEL_SONNET            = "claude-sonnet-5-5"
MODEL_OPUS              = "claude-opus-5-5"
# Never routed to: offered when a question routes to Opus (llm._finalize_route).
MODEL_FABLE             = "claude-fable-5-1"
MODEL                   = MODEL_SONNET              # default; overridden per-turn by router
SUMMARY_MODEL           = MODEL_HAIKU               # cheap model for history compression
HEARTBEAT_SECS          = 30
# Seconds since the last cache use (a turn or a warm) before the heartbeat
# re-reads the skeleton entry: five minutes inside its 1-hour TTL, which is
# counted from the start of the request that last used it.
CACHE_TTL_SECS          = 3_300
# The entry's lifetime: turns and warms write it with a 1-hour TTL. Past this
# the entry is gone and a warm would be a 1-hour write at twice the input
# price, so the heartbeat leaves it to the next turn (#319).
CACHE_LIFETIME_SECS     = 3_600


def _env_int(name: str, default: int) -> int:
    try:
        return max(0, int(env_get(name, str(default))))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        value = float(env_get(name, str(default)))
    except ValueError:
        return default
    return value if math.isfinite(value) else default


# How many doc excerpts a question brings, the closest ones, with a provider that cannot
# open files (Gemini, Codex); the instruction files and the root README always go. 0 sends
# every excerpt with every question. 8 halves the skeleton on this repository and keeps the
# answering doc for 23 of 25 doc questions (benchmark_doc_excerpts.py), but answers were not
# compared live yet, so it is off (#180). LLM_LIGHT_DOC_EXCERPTS.
DOC_EXCERPTS            = _env_int("DOC_EXCERPTS", 0)
# Warms the heartbeat sends after the last turn before it stops, so a
# forgotten terminal stops spending (#319). A warm reads the prefix and the
# turn it saves would write it for an hour: 20x a read on Haiku, 40x on Sonnet
# and Opus (MODEL_PRICES). So warm until the warms have cost about one write
# and then stop, the rent-or-buy rule: 20 warms keep the entry for about 18
# idle hours, an overnight gap, and a forgotten weekend sends 20 instead of 65.
# 0 turns the heartbeat off. LLM_LIGHT_MAX_IDLE_WARMS.
MAX_IDLE_WARMS          = _env_int("MAX_IDLE_WARMS", 20)
ENABLE_STREAMING        = True         # enable real-time token streaming
# An attachment longer than this (an @file, piped text, !command output, a /review
# diff) goes with its own question in full, but the history keeps only a note per
# attached file and the start and end of the rest, since every later turn resends
# the history (#322).
HISTORY_CONTEXT_CHARS   = 1_500
TARGET_RETRIEVED_TOKENS = 6_000   # desired context size per query in tokens
# Absolute similarity floor. Natural questions score lower against code than
# keyword queries (all-mpnet-base-v2: 0.38 for "In which file and function is
# the exponential backoff implemented?" on the right chunk). On 19 questions
# about this repo, 0.45 left 13 with no context at all; 0.35 kept 13, with the
# right file in the top 6 for 11 of them. Lower floors mostly admitted noise.
MIN_SCORE               = 0.35
RELATIVE_SCORE_FLOOR    = 0.60    # drop chunks below this fraction of the top chunk's score

# Hybrid retrieval (#61). A static embedding model indexes in seconds (2 s for
# this repo vs 383 s for all-mpnet-base-v2 on CPU) and is the best of six
# models at questions that name code; a dense model is best at paraphrases.
# The static index is built first, so retrieval works from the first query;
# the dense vectors follow in the background and the two z-scored
# similarities are averaged. Measured with tests/benchmarks/benchmark_models.py.
# LLM_LIGHT_HYBRID=0 restores the single dense model chosen by auto_tune().
HYBRID_RETRIEVAL   = env_get("HYBRID", "1") != "0"
# Keep the model the first turn routes to for the whole session (effort is
# still routed per turn); /clear re-routes. On by default, the developer's
# choice: in benchmark_session_cache.py a session that opens on Sonnet cost
# 71% more than per-turn routing, and one that opens on Haiku cost 91% less
# by answering every later question on Haiku (quality unscored, #90).
# LLM_LIGHT_ROUTE_ONCE=0 routes the model per turn again.
ROUTE_ONCE         = env_get("ROUTE_ONCE", "1") != "0"
# Subscription turns continue one claude CLI session (--resume), so earlier turns stay
# in the prompt cache and the agent keeps the files it read. LLM_LIGHT_CLI_RESUME=0
# sends the whole history as one prompt on every turn again.
CLI_RESUME         = env_get("CLI_RESUME", "1") != "0"

# Hybrid retrieval adds this many fused z-score units to chunks in files git
# reports as modified, staged or untracked: questions are mostly about what you
# are working on now. Tuned with benchmark_models.py --worktree: 1.0 sends the
# right file for 25/25 identifier questions when it is the modified one (19/25
# without), and loses nothing when an unrelated file is; 1.5 starts losing.
# LLM_LIGHT_WORKTREE_BOOST=0 turns it off.
WORKTREE_BOOST     = _env_float("WORKTREE_BOOST", 1.0)
FAST_EMBED_MODEL   = "sentence-transformers/static-retrieval-mrl-en-v1"
DENSE_EMBED_MODEL  = "all-mpnet-base-v2"
HYBRID_FAST_WEIGHT = 0.5
# Below these, the best chunk is no closer to the query than it is to "hi" or
# "what's the weather in Paris": retrieve nothing. Per model, since cosine
# scales differ. Checked against the chunks that may be sent (retrieval._sendable_chunks):
# there the off-topic questions measured reach mpnet 0.226, one at 0.275 apart, and the
# on-topic ones below the static floor start at 0.264 (#315).
HYBRID_MIN_SCORE = {FAST_EMBED_MODEL: 0.22, DENSE_EMBED_MODEL: 0.23, "all-MiniLM-L6-v2": 0.25}
# Keep chunks whose fused z-score is within this of the top chunk's.
HYBRID_SCORE_GAP = 1.5
# Per-effort retrieval token budgets (scaled from TARGET_RETRIEVED_TOKENS). Max is no
# larger than high: 9,000 sent more tokens and found no further answer file (#345).
_RETRIEVAL_BUDGET = {"low": 1_500, "medium": 3_000, "high": 6_000, "max": 6_000}
MAX_HISTORY_TURNS       = 6       # compress+cap when stored turns exceed this
SUMMARIZE_BATCH         = 3       # how many old turns to collapse into a summary at once
# ... or when the stored turns hold more tokens than this and the next turn pays for them
# in full anyway (llm._oversized_batch, #365). 0 leaves only the turn cap.
# LLM_LIGHT_MAX_HISTORY_TOKENS.
MAX_HISTORY_TOKENS      = _env_int("MAX_HISTORY_TOKENS", 6_000)
HISTORY_CACHE_SECS      = 300     # the history's cache entry has the API's default 5 minutes

# LLMLingua-2 prompt compression (optional; falls back silently if not installed).
# See docs/llmlingua_plan.md. ON by default — opt out with LLM_LIGHT_LLMLINGUA=0.
# If `llmlingua` isn't installed, compress_context() is a silent no-op, so this
# default is safe on fresh machines: it only activates once the user runs
# `pip install llmlingua`.
LLMLINGUA_ENABLED      = env_get("LLMLINGUA", "1") != "0"
LLMLINGUA_MODEL        = env_get(
    "LLMLINGUA_MODEL",
    "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
)
LLMLINGUA_TARGET_RATE  = _env_float("LLMLINGUA_RATE", 0.5)
LLMLINGUA_MIN_TOKENS   = _env_int("LLMLINGUA_MIN_TOKENS", 800)  # below this, skip: overhead > savings
LLMLINGUA_FORCE_TOKENS = ["\n", "```", "::", "//"]

# Comment stripping of retrieved context (see parsing._strip_comments).
# Docstrings / Javadoc are the natural-language description of what code does —
# exactly the signal that answers "what does X do?" — so they are PRESERVED by
# default and only line-noise comments are removed. Set LLM_LIGHT_STRIP_DOCS=1
# to also strip docstrings/Javadoc when you need to squeeze the context further.
STRIP_DOCSTRINGS = env_get("STRIP_DOCS", "0") == "1"

# Shell names that may lead an allowlist entry, as "bash: npm test" or
# "powershell: Get-ChildItem". Anything else before a colon is part of the command.
_SHELL_TAGS = {"bash": "Bash", "powershell": "PowerShell", "pwsh": "PowerShell"}


def command_rule(entry: str) -> tuple:
    """Return (CLI tool, command prefix) for one allowlist entry. An untagged
    entry is a Bash prefix, as it was before PowerShell was supported."""
    head, sep, rest = entry.partition(":")
    tool = _SHELL_TAGS.get(head.strip().lower()) if sep else None
    if tool:
        return tool, rest.strip()
    return "Bash", entry.strip()


def parse_allowed_commands(spec: str) -> list:
    """Split a ';'-separated list of command prefixes, dropping blanks and
    entries that name a shell but no command ("bash:")."""
    entries = [c.strip() for c in (spec or "").split(";") if c.strip()]
    return [c for c in entries if command_rule(c)[1]]


# Shell commands the OAuth CLI agent may run unattended (e.g. the test suite),
# as prefixes: "python -m pytest" allows "python -m pytest tests/ -q". An entry
# becomes a Bash(<prefix>:*) rule, or a PowerShell(<prefix>:*) rule when it is
# written "powershell: <prefix>". Anything else is denied, apart from the
# read-only commands the CLI approves by itself. Set with --allow-command
# (repeatable) or LLM_LIGHT_ALLOW_COMMANDS="python -m pytest; powershell: Invoke-Pester".
ALLOWED_COMMANDS = parse_allowed_commands(env_get("ALLOW_COMMANDS", ""))


def parse_flag(value: str | None) -> bool:
    """An on/off environment value: 1, true, yes or on (any case) is on."""
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


# Let the model search the web and fetch pages: the OAuth CLI agent's WebSearch and
# WebFetch in every permission mode, not only in bypass; with an API key, Anthropic's
# server-run web_search and web_fetch tools (tools.web_tools). Off by default: a turn
# reads untrusted repo text, and a fetched URL can carry what it read out of the
# machine. Set with --web or LLM_LIGHT_WEB=1.
WEB_ACCESS = parse_flag(env_get("WEB", ""))
# A server-run web search bills $10 per 1,000 searches on top of tokens (Anthropic's
# pricing, via the claude-api skill's reference of 2026-11-03); a fetch bills tokens only.
WEB_SEARCH_PRICE_USD = 0.01

# Directories outside the project the OAuth CLI agent may read (Read, Grep, Glob), never
# write: an edit there would bypass llm_light's diff, commit and /undo. Absolute paths,
# from --add-dir or /add-dir, for this session only.
EXTRA_DIRS: list = []


def read_rule(path: str) -> str:
    """The CLI allow rule that lets Read, Grep and Glob into `path` and everything under
    it. A Windows drive becomes /c/...: claude 2.1.322 matched //c/Users/... and not
    //C:/Users/..."""
    posix = path.replace("\\", "/").rstrip("/")
    if len(posix) >= 2 and posix[1] == ":":
        posix = "/" + posix[0].lower() + posix[2:]
    return f"Read(/{posix}/**)"

# One list for the project walk, the API tools and the affected-test search.
# In a git work tree the walk also leaves out what .gitignore excludes
# (skeleton._git_listed_files); these names cover the rest. Any name starting
# with "." is skipped too.
SKIP_DIRS      = {
    ".git", "target", "build", "node_modules",
    ".idea", "__pycache__", ".mvn", ".gradle",
    "venv", "dist",
}

# Global Stats - stored in home directory to persist across all repositories.
# LLM_LIGHT_STATS_FILE moves it; the test suite points it at a temp file.
GLOBAL_STATS_FILE = Path(env_get("STATS_FILE") or Path.home() / ".llm_light_stats.json")

# Saved conversations for --continue, one file per project (session.py).
# In the home directory, not the project, so a cloned repo cannot supply one.
# LLM_LIGHT_SESSION_DIR moves it; the test suite points it at a temp dir.
SESSION_DIR = Path(env_get("SESSION_DIR") or Path.home() / ".llm_light_sessions")
# Earlier conversations kept per project and provider after /clear, for /resume.
SESSION_KEEP = 10

# The user's own slash commands: <name>.md here becomes /<name> (commands.py).
# Only the user's directory: a repo's .llm_light/commands/ would be prompt text
# a cloned repo controls. LLM_LIGHT_COMMANDS_DIR moves it; the tests use a temp dir.
USER_COMMANDS_DIR = Path(env_get("COMMANDS_DIR") or Path.home() / ".llm_light" / "commands")

# MCP servers (mcp_servers.py) come from ~/.llm_light/mcp.json only, read when used so
# LLM_LIGHT_MCP_CONFIG can move it; never the project's .mcp.json, which a cloned repo
# controls. Seconds to wait for a server to start and list its tools, and for one call.
MCP_START_TIMEOUT = 60
MCP_CALL_TIMEOUT = 120

# Disk cache — stored in a hidden dir so _is_skipped() ignores it automatically
CACHE_DIR      = Path(".llm_light_cache")


def ensure_cache_dir(path=None) -> None:
    """Create the project's cache directory, ignored by git from the inside: it would
    otherwise show in every `git status` and be swept up by `git add -A`."""
    path = CACHE_DIR if path is None else path
    path.mkdir(exist_ok=True)
    try:
        ignore = path / ".gitignore"
        # is_symlink first: exists() is False for a dangling link, and writing to that
        # would create whatever file a cloned repo pointed it at.
        if not (path.is_symlink() or ignore.is_symlink() or ignore.exists()):
            ignore.write_text("*\n", encoding="utf-8")
    except OSError:
        pass  # it only keeps git quiet, so a read-only tree can still run


CACHE_INDEX    = CACHE_DIR / "index.npz"   # numpy + JSON; never a pickle (see indexer._decode_index)
CACHE_MANIFEST = CACHE_DIR / "manifest.json"

_DOC_PREFIX   = {"nomic-ai/nomic-embed-text-v1.5": "search_document: "}
_QUERY_PREFIX = {"nomic-ai/nomic-embed-text-v1.5": "search_query: "}

# ---------------------------------------------------------------------------
# Tree-sitter language configuration
# ---------------------------------------------------------------------------

_SENTINEL_UNLOADED = object()

class _LazyLangConfig(dict):
    """Dict of tree-sitter language configs; loads each entry on first access.

    We pre-populate keys with _SENTINEL_UNLOADED at import (cheap — just extension
    strings), then lazily import the heavy per-language grammar packages
    (tree_sitter_python, tree_sitter_java, …) only when a file of that
    extension is actually parsed. For a Python-only project this cuts out
    ~300-500 ms of grammar loads at startup.
    """

    def _load(self, ext):
        if not _TREESITTER_AVAILABLE:
            super().__setitem__(ext, None)
            return None
        try:
            if ext in _WANTED_LANGS:
                get_lang, node_types = _WANTED_LANGS[ext]
                cfg = {"lang": get_lang(), "node_types": node_types}
                super().__setitem__(ext, cfg)
                return cfg
            if ext in (".ts", ".tsx"):
                import tree_sitter_typescript as _tspy
                ts_nodes = ["function_declaration", "method_definition", "arrow_function"]
                super().__setitem__(".ts",  {"lang": Language(_tspy.language_typescript()), "node_types": ts_nodes})
                super().__setitem__(".tsx", {"lang": Language(_tspy.language_tsx()),         "node_types": ts_nodes})
                return super().__getitem__(ext)
        except Exception:
            pass
        super().__setitem__(ext, None)
        return None

    def __getitem__(self, key):
        val = super().__getitem__(key)
        if val is _SENTINEL_UNLOADED:
            return self._load(key)
        return val

    def get(self, key, default=None):
        if not super().__contains__(key):
            return default
        val = super().__getitem__(key)
        if val is _SENTINEL_UNLOADED:
            return self._load(key)
        return val


_LANG_CONFIG: _LazyLangConfig = _LazyLangConfig()  # ext → {"lang": Language, "node_types": [...]} | None
INDEXABLE_EXTENSIONS: set = set()  # all file extensions we want to index
_NAME_CHILD_TYPES = {"identifier", "name", "field_identifier", "type_identifier"}

# Extensions to index and their preferred tree-sitter node types (loaded lazily)
_WANTED_LANGS = {
    ".java": (lambda: Language(__import__("tree_sitter_java").language()),
              ["method_declaration", "constructor_declaration"]),
    ".py":   (lambda: Language(__import__("tree_sitter_python").language()),
              ["function_definition", "async_function_definition", "decorated_definition"]),
    ".js":   (lambda: Language(__import__("tree_sitter_javascript").language()),
              ["function_declaration", "method_definition", "arrow_function"]),
    # The same grammar parses JSX and ES/CommonJS modules (#270).
    ".jsx":  (lambda: Language(__import__("tree_sitter_javascript").language()),
              ["function_declaration", "method_definition", "arrow_function"]),
    ".mjs":  (lambda: Language(__import__("tree_sitter_javascript").language()),
              ["function_declaration", "method_definition", "arrow_function"]),
    ".cjs":  (lambda: Language(__import__("tree_sitter_javascript").language()),
              ["function_declaration", "method_definition", "arrow_function"]),
    ".go":   (lambda: Language(__import__("tree_sitter_go").language()),
              ["function_declaration", "method_declaration"]),
    ".rs":   (lambda: Language(__import__("tree_sitter_rust").language()),
              ["function_item"]),
}

def _load_languages():
    """Populate _LANG_CONFIG and INDEXABLE_EXTENSIONS at import time."""
    if not _TREESITTER_AVAILABLE:
        for ext in _WANTED_LANGS:
            _LANG_CONFIG[ext] = None
        INDEXABLE_EXTENSIONS.update(_WANTED_LANGS)
        return

    for ext, (get_lang, node_types) in _WANTED_LANGS.items():
        try:
            _LANG_CONFIG[ext] = {"lang": get_lang(), "node_types": node_types}
        except Exception:
            _LANG_CONFIG[ext] = None

    # TypeScript exposes two separate callables
    try:
        import tree_sitter_typescript as _tspy
        ts_nodes = ["function_declaration", "method_definition", "arrow_function"]
        _LANG_CONFIG[".ts"]  = {"lang": Language(_tspy.language_typescript()), "node_types": ts_nodes}
        _LANG_CONFIG[".tsx"] = {"lang": Language(_tspy.language_tsx()),         "node_types": ts_nodes}
    except Exception:
        _LANG_CONFIG[".ts"] = _LANG_CONFIG[".tsx"] = None

    INDEXABLE_EXTENSIONS.update(_LANG_CONFIG)

def _register_lazy_langs():
    """Populate _LANG_CONFIG keys with sentinels and INDEXABLE_EXTENSIONS.

    Cheap: just adds extension strings. Actual grammar loading is deferred
    until _LazyLangConfig.__getitem__/get triggers it.
    """
    for ext in list(_WANTED_LANGS) + [".ts", ".tsx"]:
        _LANG_CONFIG[ext] = _SENTINEL_UNLOADED
    INDEXABLE_EXTENSIONS.update(_LANG_CONFIG)

_register_lazy_langs()

SYSTEM_PROMPT = """\
You are an expert code assistant. Answer questions about the codebase provided below. Be concise and precise.

You can edit and create files. SEARCH/REPLACE blocks (described below) ARE your write mechanism — the host system detects and applies them automatically. Never say you lack write access, never ask the user to paste content manually, and never ask for confirmation before writing — just write. Do NOT use Bash, shell commands, or Python scripts to write files; use SEARCH/REPLACE blocks only.

To edit an existing file, use one or more SEARCH/REPLACE blocks — one per contiguous change:

```python:path/to/file.py
<<<<<<< SEARCH
    exact lines to replace (must match the file verbatim, including explicit indentation)
=======
    replacement lines (must include the exact same indentation as the original)
>>>>>>> REPLACE
```

To create a new file, use a plain block with no SEARCH/REPLACE markers:

```python:path/to/newfile.py
full file content here
```

Rules:
1. CRITICAL: SEARCH must match the file exactly (character for character), and only one place in it: add the lines around the change if it could match several. Include all leading whitespace, indentation, and trailing blank lines. If modifying an indented block, DO NOT strip the leading spaces!
2. CRITICAL: REPLACE must contain the exact same leading indentation as the SEARCH block. If you output a flat REPLACE block, it will cause SyntaxErrors in Python!
3. Use multiple blocks for multiple changes, even within the same file.
4. Use the correct path relative to the project root.
5. If a file's content has ``` lines of its own, open and close its block with four backticks.
6. After all blocks, write a short plain-English summary of what changed.
"""

# Used instead of SYSTEM_PROMPT in OAuth mode when the user allowlisted
# commands (ALLOWED_COMMANDS). SEARCH/REPLACE blocks are applied only after
# the turn ends, so an agent writing them could never run the tests on its
# own change; editing with the CLI's tools lets it check its work. llm_light
# still shows a diff of the agent's edits and commits them for /undo.
AGENT_SYSTEM_PROMPT = """You are an expert code assistant working in the user's repository. Answer questions about the codebase provided below. Be concise and precise.

You can edit and create files with your Edit and Write tools; the changes are applied directly and committed for the user afterwards, so never ask for confirmation and never ask the user to paste content. Do not write files with shell commands or scripts.

After changing code, run the allowed commands listed at the end of this prompt (for example the tests) to check your work, and fix what fails before you finish. End with a short plain-English summary of what changed and how you checked it.
"""

# PRICING (USD per million tokens), Claude API list prices from
# platform.claude.com/docs/en/about-claude/pricing, checked 2026-10-24.
# "write" is a 5-minute cache write (1.25x input); "write_1h" a 1-hour write
# (2x input), which is what the skeleton block uses. Haiku 5.5 rates are for
# prompts up to 100K tokens; llm_light prompts stay well below that.
MODEL_PRICES = {
    MODEL_HAIKU:  {"input": 0.10, "write": 0.125, "write_1h": 0.20, "read": 0.01, "output": 0.50},
    MODEL_SONNET: {"input": 2.00, "write": 2.50,  "write_1h": 4.00, "read": 0.10, "output": 10.00},
    MODEL_OPUS:   {"input": 4.00, "write": 5.00,  "write_1h": 8.00, "read": 0.20, "output": 20.00},
    # claude-api skill models.md, 2026-10-25: reads are 0.025x input, writes the usual 1.25x / 2x
    MODEL_FABLE:  {"input": 10.00, "write": 12.50, "write_1h": 20.00, "read": 0.25, "output": 50.00},
}


def model_prices(model=None) -> dict:
    """Rates for `model`; the default model's rates for anything unlisted."""
    return MODEL_PRICES.get(model or MODEL, MODEL_PRICES[MODEL])


# Default-model rates, for code that prices tokens without knowing the model.
PRICE_INPUT  = MODEL_PRICES[MODEL]["input"]
PRICE_WRITE  = MODEL_PRICES[MODEL]["write"]
PRICE_READ   = MODEL_PRICES[MODEL]["read"]
PRICE_OUTPUT = MODEL_PRICES[MODEL]["output"]

# --- Dynamic router: hybrid (keyword+embedding) + cost-aware tuning ---
ROUTER_SEMANTIC_WEIGHT    = 6.0    # max points a fully-on-prototype dimension adds
ROUTER_SEMANTIC_FLOOR     = 0.30   # cosine below this contributes 0 (kills noise)
ROUTER_COST_CEILING       = 0.12   # USD soft cap; only the Opus/max tier is gated
ROUTER_ESCALATE_MARGIN    = 0.15   # confidence margin needed to keep a cost-gated tier
ROUTER_FIXED_INPUT_TOKENS = 1500   # system+skeleton+query estimate for cost calc
ROUTER_PROTOTYPES = {
    "arch":  ["evaluate architecture trade-offs and design",
              "analyze performance scalability security deeply",
              "compare approaches and reason step by step"],
    "logic": ["implement and refactor this code",
              "fix the bug and debug the algorithm",
              "write a new function to build the feature"],
    "infra": ["list and show files in the codebase",
              "where is this defined, find and locate it",
              "what is the value, count how many"],
}
