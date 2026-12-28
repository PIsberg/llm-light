import threading
import time
import json
from llm_light.config import GLOBAL_STATS_FILE

chunk_store = {}
conversation_history = []
# Completed turns this session. Not len(history) // 2: compression shrinks that.
turn_count = 0
# (text, expires_at, is_error) posted by background threads; the toolbar shows it.
notice = None
# "Yes, and don't ask again this session", one flag per question: approving
# SEARCH/REPLACE writes and committing the CLI agent's own edits differ.
auto_approve_edits = False
auto_commit_agent_edits = False
session_cost = 0.0
# /budget <dollars>: once session_cost reaches it, routing drops to the cheapest
# tier. None = no cap. budget_asked: the one-time prompt has been answered.
session_budget = None
budget_asked = False
# ROUTE_ONCE (on by default): the model the session's first turn routed to.
# None until then; /clear resets it.
session_model = None
# /rename: the conversation's name, saved with it so --resume <name> finds it (#210).
# None until named; /clear resets it, restoring a conversation loads its own.
session_name = None
provider = None
# What may happen without asking (llm_light.permissions): "default",
# "acceptEdits", "plan" or "bypassPermissions". bypass_allowed: started with
# --dangerously-skip-permissions (or its allow- variant), so /permissions and
# shift+tab may switch to bypass.
permission_mode = "default"
bypass_allowed = False
# /model or --model: the model every question runs on, instead of routing's
# pick. None = route. Survives /clear, unlike session_model.
pinned_model = None
# Output of `!command` runs, sent with the next question and then dropped.
# Set by headless.run(): ResponseView sends its text and tool calls here, not the terminal.
event_sink = None
theme = "dark"  # /config theme: code and diff colours
notify = "off"  # /config notify: the bell when a long turn ends
extra_system = ""  # --append-system-prompt
pinned_effort = None  # /effort: every question runs at this effort instead of the routed one
vim_mode = False  # /vim: the prompt edits with vi keys
pending_context = []
# Keys typed while a turn ran (esc_key.py); the next prompt starts with them.
typeahead = ""
# The agent CLI process of the running turn, if any: Esc on Windows kills it (esc_key.py).
turn_process = None
# The running Esc listener (esc_key.listening) and the API-key turn's ResponseView, which a
# question in the middle of a turn pauses (ui.ask_mid_turn).
esc_listener = None
turn_view = None
# The API turn's final stop_reason ("end_turn", "max_tokens", "refusal", ...), or
# None when the provider does not report one; chat() reads it after each reply (#271).
last_stop_reason = None
# The API-key turn's open response stream, which Esc on Windows closes (#229).
turn_stream = None
# MCP tools the user answered "don't ask again" for, by name, for this session (#234).
mcp_always_allowed = set()
# This run's full replies, newest last, for /copy (history keeps them
# without their code blocks, and compression rewrites it).
replies = []
# One checkpoint per completed turn of this run, oldest first, for /rewind:
# {"question", "history_len", "head", "turn"}, taken before the turn ran.
# Cleared when the history is compressed (the lengths no longer apply) and by
# /clear; not saved, so a --continue session can only rewind its own turns.
checkpoints = []
# Edits that were written but not committed, oldest first, so /undo and /rewind can still
# take them back (git_manager.remember_uncommitted). Not saved with the session.
uncommitted_edits = []
# "Sonnet 5.5, and don't ask again" at the top-tier prompt: later questions
# routed to Opus run on Sonnet without asking.
top_tier_declined = False
session_tokens = {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0, "compress_pre": 0, "compress_post": 0}
# USD per token category, each call priced at the model that ran it
session_costs = {"input": 0.0, "cache_write": 0.0, "cache_read": 0.0, "output": 0.0,
                 "web_search": 0.0,     # server-run searches (--web with an API key)
                 "without_cache": 0.0}  # what the same calls would cost with no caching

# Global statistics accumulated across all sessions
global_stats = {
    "total_tokens_full": 0,   # Tokens that were billed at 100%
    "total_tokens_saved": 0,  # Tokens that were billed at 10% (cache hits)
    "total_dollars_saved": 0.0,
    "total_sessions": 0,
    # LLMLingua-2 compression stats (additive with the cache savings above)
    "total_tokens_pre_compress": 0,
    "total_tokens_post_compress": 0,
    "total_dollars_saved_llmlingua": 0.0,
}

def load_global_stats():
    global global_stats
    if GLOBAL_STATS_FILE.exists():
        try:
            data = json.loads(GLOBAL_STATS_FILE.read_text(encoding="utf-8"))
            global_stats.update(data)
        except Exception:
            pass

def save_global_stats():
    with lock:
        try:
            GLOBAL_STATS_FILE.write_text(json.dumps(global_stats, indent=2), encoding="utf-8")
        except Exception:
            pass

# Initialize global stats on import
load_global_stats()
global_stats["total_sessions"] += 1

# The claude CLI session the next OAuth turn resumes: {"id", "model", "at", "cost"}, at
# being when its last turn ended and cost the CLI's running total for it. None sends the whole history as one prompt and starts
# a new session. Set it to None whenever the conversation stops matching the session.
cli_session = None
# git_manager.tree_state() at the end of that session's last turn: a file that changed
# since then is one the session may remember wrongly, so the next turn names it.
cli_tree = None
# That session's isolated home, one per run: resuming needs the transcript the CLI wrote.
cli_home = None
# A resume failed on this CLI, so this run sends the whole history on every turn.
cli_resume_failed = False
last_interaction = time.time()
lock = threading.Lock()
stop_event = threading.Event()
_source_files = []
_file_hashes = {}
_file_stats = {}            # {path: [mtime, size]} — fast-path to skip re-hashing unchanged files
skeleton_context = ""
_skeleton_tree = ""
_skeleton_md_hashes = {}
_skeleton_md_stats = {}     # same fast-path cache for .md files
_skeleton_md_parts = {}
_skeleton_paths = frozenset()   # the paths _skeleton_tree was built from
# What skeleton_context was built from, {"text", "paths", "docs"}, so a turn can say what
# changed since the skeleton this conversation sends (llm.plan_skeleton, #364).
skeleton_parts = None
# That skeleton: the same keys and "at", when a turn or a warm last used its cache entry.
# None before the first turn and where there is nothing to compare.
frozen_skeleton = None
# The text of the user messages an API-key turn is sending, while its tool loop runs, so a
# tool can point at what they already hold (tools._in_prompt, #366). "" otherwise.
turn_prompt = ""

# Diagnostics for the most recent query, surfaced by the /why command so the
# RAG black box (model/effort routing + which chunks were retrieved at what
# score) is inspectable. Set by llm.chat(); None until the first query.
last_retrieval = None

EMBED_MODEL = None
TOP_K = None
embedder = None
device: str | None = None   # "cuda" | "mps" | "cpu" — detected on first model load

# Set once the embedder is actually loaded into state.embedder. When we can
# defer model load (full cache hit), index_files() starts a background thread
# and retrieve() waits on this before using state.embedder.
embedder_ready = threading.Event()

# Set once the initial full_refresh() (skeleton + index + cache warm) finishes.
# The prompt loop starts before this — any query submitted before it's set will
# wait briefly rather than blocking startup.
indexing_done = threading.Event()
# Hybrid retrieval (config.HYBRID_RETRIEVAL): the static model, loaded with the
# first index pass, and an event set once every chunk also has its dense vector.
fast_embedder = None
fast_ready = threading.Event()    # the static model's load has finished (or failed)
hybrid_index = False              # chunk_store holds static vectors
dense_ready = threading.Event()
last_retrieval_mode = ""   # for /why: which vectors the last retrieval used
embedder_load_error: Exception | None = None

# Serializes calls into state.embedder.encode(). Several watchdog debounce
# timers can fire concurrently (one per changed file), and PyTorch CPU
# inference is not guaranteed safe under concurrent forward passes.
embedder_lock = threading.Lock()

# Serializes on-disk cache writes (index.npz + manifest.json). Without it two
# concurrent reindex_file() timers can interleave writes and corrupt the cache.
cache_io_lock = threading.Lock()
