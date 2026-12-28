import sys
import os
import time
import json
import subprocess
import re
import shutil
import threading
from pathlib import Path

import llm_light.config as config
from llm_light.config import (
    API_KEY, AUTH_MODE, API_KEY_SOURCE, ECONOMY_MODE, MODEL, MODEL_HAIKU, MODEL_SONNET, MODEL_OPUS, MODEL_FABLE, SUMMARY_MODEL,
    MAX_HISTORY_TURNS, SUMMARIZE_BATCH, _RETRIEVAL_BUDGET, SYSTEM_PROMPT,
    ENABLE_STREAMING,
    ROUTER_SEMANTIC_WEIGHT, ROUTER_SEMANTIC_FLOOR, ROUTER_COST_CEILING,
    ROUTER_ESCALATE_MARGIN, ROUTER_FIXED_INPUT_TOKENS, ROUTER_PROTOTYPES,
)
from llm_light.ui import (
    _T_ROUTE, _T_SYS, _T_ERR, _T_RAG, _T_CACHE, _T_EDIT,
    _ANSI_GREEN, _ANSI_CYAN, _ANSI_YELLOW, _ANSI_MAGENTA, _ANSI_BOLD, _ANSI_DIM, _ANSI_RESET, _ANSI_RED,
    _SYM_RESP, _SYM_TOOL, print_stats, _Spinner, calculate_cost, _print_reply, usage_unavailable, ResponseView, NullView, notify, choose, priced,
)
import llm_light.state as state
from llm_light import providers, permissions
from llm_light import esc_key
from llm_light.providers.base import NotLoggedIn, AGENT, CACHING, EFFORT, SHELL, TOP_TIER, USD_BUDGET, USAGE
from llm_light.skeleton import build_skeleton, _refresh_tree_only, _assemble_skeleton, _refresh_single_md, _tracked_md, changes_since, doc_excerpts
from llm_light.indexer import index_files
from llm_light.retrieval import retrieve, record_retrieval
from llm_light.edit_blocks import strip_edit_blocks
from llm_light.editor import parse_edit_blocks, apply_edits
from llm_light.retry import retry_with_backoff
from llm_light.compressor import compress_context

from llm_light.streaming import stream_chat_response, accumulate_usage_from_dict, calculate_usage_cost

# ---------------------------------------------------------------------------
# Router — module-level keyword sets (not re-allocated per call)
# ---------------------------------------------------------------------------

# Signals match whole words (#263). A substring test fired on parts of words:
# "this" held the greeting "hi", "address" held "add", "prefix" held "fix",
# "builder" held "build", so "fix this bug" went to Haiku and a lookup to Opus.
# Each entry lists the word forms it stands for, and scores once however
# many of them a question holds.
def _word_signals(entries: dict) -> dict:
    return {name: re.compile(r"\b(?:" + forms + r")\b") for name, forms in entries.items()}


# A greeting or a session word is the whole question, not a word inside one.
_META_SIGNALS = frozenset({
    "hi", "hello", "help", "who are you", "what are you", "clear history", "compact"
})
# A message of nothing but pleasantries ("thanks, that's all for now", #374). At least one
# must greet, thank or part: a bare "ok" or "great" may answer something the model asked.
_PLEASANTRY = (r"(?:hi|hello|hey|thanks|thank you|bye|goodbye|see you|good (?:morning|afternoon|evening|night)"
               r"|that'?s all|that is all)")
_PLEASANTRIES = re.compile(
    r"(?=.*\b" + _PLEASANTRY + r"\b)(?:(?:" + _PLEASANTRY
    + r"|there|ok|okay|great|perfect|nice|cool|a lot|very much|so much|for now|for today)\b[\s,.!]*)+")
_ARCH_SIGNALS = _word_signals({
    "architect": r"architect\w*", "architecture": r"architectures?",
    "design system": r"design systems?", "deeply": r"deeply",
    "deep analysis": r"deep analys[ie]s", "performance": r"performance",
    "optimize": r"optimi[sz]\w*", "security": r"security", "scalability": r"scalability",
    "trade-off": r"trade-offs?", "trade off": r"trade offs?", "tradeoff": r"tradeoffs?",
    "cross-cutting": r"cross-cutting", "evaluate": r"evaluat\w+", "compare": r"compar\w+",
    "strategy": r"strateg\w+", "reasoning": r"reasoning", "step by step": r"step by step",
    "comprehensive": r"comprehensive\w*", "deadlock": r"deadlock\w*",
    "race condition": r"race conditions?",
})
_LOGIC_SIGNALS = _word_signals({
    "implement": r"implement\w*", "write": r"write|writes|writing",
    "create": r"creat\w+", "add": r"add|adds|added|adding", "refactor": r"refactor\w*",
    "fix": r"fix|fixes|fixed|fixing", "debug": r"debug\w*",
    "build": r"build|builds|building|built",
    "develop": r"develop|develops|developed|developing|development",
    "generate": r"generat\w+", "update": r"updat\w+", "change": r"chang\w+",
    "modify": r"modif\w+", "migrate": r"migrat\w+", "convert": r"convert\w*",
    "extend": r"extend\w*|extension\w*", "integrate": r"integrat\w+",
    "logic": r"logic", "algorithm": r"algorithm\w*",
})
# Edit verbs matched as whole words: "make" must not fire on "makefile" or
# "make_report". Without them, "Make divide raise ValueError..." and
# "Rename x to y" went to Haiku at low effort.
_EDIT_VERB_RE = re.compile(
    r"\b(?:make|rename|remove|delete|replace|raise|handle|rewrite|move|split|validate|wrap|drop|inline|extract)\b"
)
_INFRA_SIGNALS = _word_signals({
    "list": r"list|lists|listing|listed", "show": r"show|shows|showing|shown",
    "where": r"where", "what is": r"what is", "what are": r"what are",
    "how many": r"how many", "print": r"print|prints|printing|printed",
    "display": r"display\w*", "tell me": r"tell me", "which file": r"which files?",
    "which files": r"which files", "find": r"find|finds|finding", "locate": r"locat\w+",
    "count": r"count|counts|counting", "search": r"search\w*", "grep": r"grep\w*",
})

# Prototype embedding cache — keyed by EMBED_MODEL, built once per model load.
_PROTO_CACHE = {"model": None, "mat": None}

# Side-channel: last routing diagnostic written by route_query, read by chat().
_last_route_info: dict = {}


def _encode_if_free(texts):
    """Encode with the shared embedder unless it is busy; None if it is.

    The index build holds embedder_lock for its whole embedding pass, which
    is minutes on a cold start. Routing must not wait for that: it falls back
    to lexical scores instead.
    """
    import numpy as np
    if not state.embedder_lock.acquire(timeout=0.5):
        return None
    try:
        return np.asarray(state.embedder.encode(texts, normalize_embeddings=True))
    finally:
        state.embedder_lock.release()


def _get_prototype_embeddings():
    """Return {dim: ndarray (P,D)} for the current embedder, or None.

    Lazy, cached per EMBED_MODEL. Never blocks, never raises — returns None on
    any problem (test mode, embedder mid-load, encode error).
    """
    if state.embedder is None or not state.embedder_ready.is_set():
        return None
    if _PROTO_CACHE["model"] == state.EMBED_MODEL and _PROTO_CACHE["mat"] is not None:
        return _PROTO_CACHE["mat"]
    try:
        import numpy as np
        from llm_light.config import _QUERY_PREFIX
        prefix = _QUERY_PREFIX.get(state.EMBED_MODEL, "")
        dims = list(ROUTER_PROTOTYPES.keys())
        all_phrases = [prefix + p for d in dims for p in ROUTER_PROTOTYPES[d]]
        all_vecs = _encode_if_free(all_phrases)
        if all_vecs is None:
            return None
        mat = {}
        idx = 0
        for d in dims:
            n = len(ROUTER_PROTOTYPES[d])
            mat[d] = all_vecs[idx:idx + n]
            idx += n
        _PROTO_CACHE.update(model=state.EMBED_MODEL, mat=mat)
        return mat
    except Exception:
        return None


def _lexical_dimension_scores(q: str) -> dict:
    """Weighted whole-word match scores for each intent dimension."""
    return {
        "arch":  sum(4.0 for p in _ARCH_SIGNALS.values()  if p.search(q)),
        "logic": sum(5.0 for p in _LOGIC_SIGNALS.values() if p.search(q))
                 + (5.0 if _EDIT_VERB_RE.search(q) else 0.0),
        "infra": sum(0.5 for p in _INFRA_SIGNALS.values() if p.search(q)),
    }


def _semantic_dimension_scores(query: str):
    """Embedding-based per-dimension scores in the same units as lexical.

    Returns (scores: dict, used: bool). When embedder is unavailable, all
    scores are 0 and used=False — the caller's fused score then equals the
    pure lexical score exactly, keeping unit-test outcomes unchanged.
    """
    zeros = {"arch": 0.0, "logic": 0.0, "infra": 0.0}
    protos = _get_prototype_embeddings()
    if protos is None:
        return zeros, False
    try:
        from llm_light.config import _QUERY_PREFIX
        import numpy as np
        prefix = _QUERY_PREFIX.get(state.EMBED_MODEL, "")
        q_emb = _encode_if_free(prefix + query)
        if q_emb is None:
            return zeros, False
        scores = {}
        for dim, proto_mat in protos.items():
            sim = float(np.max(proto_mat @ q_emb))
            floor = ROUTER_SEMANTIC_FLOOR
            scores[dim] = (
                0.0 if sim < floor
                else ROUTER_SEMANTIC_WEIGHT * (sim - floor) / (1.0 - floor)
            )
        return scores, True
    except Exception:
        return zeros, False


def _estimate_query_cost(max_tokens: int, retrieval_budget: int, model=None) -> float:
    """Rough per-query cost estimate used only for tier gating."""
    from llm_light.config import model_prices
    p = model_prices(model)
    expected_input  = retrieval_budget + ROUTER_FIXED_INPUT_TOKENS
    expected_output = max_tokens * 0.5
    return expected_input / 1e6 * p["input"] + expected_output / 1e6 * p["output"]


def route_query(query: str) -> tuple[str, str, int]:
    import re
    q = query.lower()
    words = q.split()
    word_count = len(words)

    # 1. Meta quick-route — short greetings/commands → Haiku immediately
    if _is_meta(query):
        return MODEL_HAIKU, "low", 2_048

    # 2. Fused intent scores (keyword + semantic, additive)
    lex = _lexical_dimension_scores(q)
    sem, sem_used = _semantic_dimension_scores(query)
    arch  = lex["arch"]  + sem["arch"]
    logic = lex["logic"] + sem["logic"]
    infra = lex["infra"] + sem["infra"]
    score = arch + logic + infra

    # 3. Contextual multipliers (identical math to previous router)
    if re.search(r'[a-zA-Z0-9_\-/]+\.[a-zA-Z0-9]{2,4}', q):
        score += 3.0

    # Word-count complexity bonus, gated on non-lookup intent
    if arch + logic > 0:
        if word_count > 30:
            score += 5.0
        elif word_count > 10:
            score += 2.0
        elif word_count > 4:
            score += 1.5
    elif word_count > 30:
        score += 5.0

    # Deeper conversations need better instruction following
    history_depth = len(state.conversation_history) // 2
    score += history_depth * 0.5

    # 4. Intent shape
    intent_is_lookup = infra > (arch + logic)

    # 5. Raw tier (same thresholds as before)
    if score >= 12.0:
        effort, model, max_tokens = "max",    MODEL_OPUS,    16_000
    elif score >= 5.0:
        effort, model, max_tokens = "high",   MODEL_SONNET,   8_192
    elif score >= 1.5 or word_count > 15:
        effort, model, max_tokens = "medium", MODEL_SONNET,   4_096
    else:
        effort, model, max_tokens = "low",    MODEL_HAIKU,    2_048

    # 6. Cost-aware adjustments

    def _record_and_return(effort, model, max_tokens):
        _last_route_info.clear()
        _last_route_info.update(
            arch=arch, logic=logic, infra=infra,
            semantic_used=sem_used,
            est_cost=_estimate_query_cost(max_tokens, _RETRIEVAL_BUDGET[effort], model),
        )
        return model, effort, max_tokens

    # Explicit downgrade: lookup-dominant queries (no real arch/logic intent)
    # should never be promoted by verbosity or file-path bonuses.
    if intent_is_lookup and (arch + logic) < 1.0:
        return _record_and_return("low", MODEL_HAIKU, 2_048)

    # Escalation gate: only allow an expensive tier when the score justifiably clears
    # a margin above its threshold. Uses raw score (not conf) so the gate stays
    # reachable — conf caps at 1.0, which would block max-tier entirely.
    _tier_threshold = {"max": 12.0, "high": 5.0, "medium": 1.5, "low": 0.0}
    _tier_order     = ["max", "high", "medium", "low"]
    _tier_params    = {
        "max":    (MODEL_OPUS,    16_000),
        "high":   (MODEL_SONNET,   8_192),
        "medium": (MODEL_SONNET,   4_096),
        "low":    (MODEL_HAIKU,    2_048),
    }
    while True:
        cand_cost = _estimate_query_cost(max_tokens, _RETRIEVAL_BUDGET[effort], model)
        required_score = _tier_threshold[effort] * (1.0 + ROUTER_ESCALATE_MARGIN)
        if cand_cost <= ROUTER_COST_CEILING or score >= required_score:
            break
        next_idx = _tier_order.index(effort) + 1
        if next_idx >= len(_tier_order):
            break
        effort = _tier_order[next_idx]
        model, max_tokens = _tier_params[effort]

    return _record_and_return(effort, model, max_tokens)

_TOP_TIER_MODELS = (MODEL_OPUS, MODEL_FABLE)


def _top_tier_model(effort, max_tokens) -> str:
    """The model a question routed to Opus runs on: asked, or Sonnet 5.5."""
    with state.lock:
        current = state.session_model if config.ROUTE_ONCE else None
        declined = state.top_tier_declined
    if current in _TOP_TIER_MODELS:
        return current
    if declined:
        return MODEL_SONNET
    if not sys.stdin.isatty():
        print(f"  {_ANSI_DIM}◆  top tier needs a terminal to confirm: using sonnet-5-5{_ANSI_RESET}",
              file=sys.stderr)
        return MODEL_SONNET

    def label(name, model):
        est = _estimate_query_cost(max_tokens, _RETRIEVAL_BUDGET[effort], model)
        return f"{name}  ~${est:.2f}"

    choice = choose("This question routed to the top tier. Run it on", [
        ("opus", label("Opus 5.5", MODEL_OPUS)),
        ("fable", label("Fable 5.1", MODEL_FABLE)),
        ("sonnet", label("Sonnet 5.5", MODEL_SONNET)),
        ("never", "Sonnet 5.5, and don't ask again this session"),
    ])
    if choice == "never":
        with state.lock:
            state.top_tier_declined = True
    return {"opus": MODEL_OPUS, "fable": MODEL_FABLE}.get(choice, MODEL_SONNET)


def _finalize_route(model, effort, max_tokens) -> tuple[str, str, int]:
    """Apply the session to route_query()'s pick: budget cap, top-tier
    confirmation and ROUTE_ONCE. route_query() itself stays a pure router, so
    benchmarks and /why never pin or prompt."""
    _effort_color = {
        "low":    _ANSI_GREEN,
        "medium": _ANSI_CYAN,
        "high":   _ANSI_YELLOW,
        "max":    _ANSI_MAGENTA,
    }
    provider = providers.active()
    if not provider.has(TOP_TIER):
        # The provider's tool picks the model: nothing to pin, prompt for or price.
        label = provider.model_label(model)
        note = "" if provider.has(EFFORT) else f"  ·  effort unavailable for {provider.name}"
        if model == MODEL_OPUS:
            note += f"  ·  top tier unavailable for {provider.name}"
        print(f"  {_ANSI_DIM}◆  {provider.name}  ·  {label}{note}{_ANSI_RESET}", file=sys.stderr)
        return label, effort, max_tokens
    budget = state.session_budget
    over_budget = budget is not None and state.session_cost >= budget
    if state.pinned_effort:
        effort = state.pinned_effort
    if over_budget:
        effort, model, max_tokens = "low", MODEL_HAIKU, 2_048
    elif state.pinned_model:
        # /model or --model: the user chose, so no top-tier prompt and no
        # ROUTE_ONCE pin; the routed effort still applies.
        model = state.pinned_model
    elif model == MODEL_OPUS:
        # The only route that may move a ROUTE_ONCE session to another model.
        model = _top_tier_model(effort, max_tokens)
        if config.ROUTE_ONCE:
            with state.lock:
                state.session_model = model
    elif config.ROUTE_ONCE:
        with state.lock:
            if state.session_model is None:
                state.session_model = model
            model = state.session_model
    color = _effort_color[effort]
    model_short = model.replace("claude-", "").replace("-20251001", "")
    extra = ""
    if budget is not None:
        est = _estimate_query_cost(max_tokens, _RETRIEVAL_BUDGET[effort], model)
        extra = f"  ·  ~${est:.3f}"
        if config.WEB_ACCESS and config.AUTH_MODE == "API_KEY":
            # How many searches the model makes is its choice: show the range up to
            # the per-request cap instead of guessing a rate (#245).
            from llm_light.tools import WEB_SEARCH_MAX_USES
            extra += f" to ${est + WEB_SEARCH_MAX_USES * config.WEB_SEARCH_PRICE_USD:.3f}"
        extra += "  ·  over budget" if over_budget else ""
    print(
        f"  {_ANSI_DIM}◆  {model_short}  ·  {color}{effort}{_ANSI_RESET}{_ANSI_DIM}{extra}{_ANSI_RESET}",
        file=sys.stderr,
    )
    return model, effort, max_tokens

def _extract_text(content_blocks) -> str:
    return "".join(
        b.text for b in content_blocks if getattr(b, "type", None) == "text"
    )

def _accumulate_usage(usage, model=None):
    from llm_light.config import model_prices
    from llm_light.ui import cost_breakdown
    p = model_prices(model)
    input_tokens = usage.input_tokens
    cache_read = getattr(usage, "cache_read_input_tokens", 0)
    cache_write = getattr(usage, "cache_creation_input_tokens", 0)
    output_tokens = usage.output_tokens
    costs = cost_breakdown(usage, model)

    with state.lock:
        state.session_tokens["input"]       += input_tokens
        state.session_tokens["cache_write"] += cache_write
        state.session_tokens["cache_read"]  += cache_read
        state.session_tokens["output"]      += output_tokens
        for category, dollars in costs.items():
            state.session_costs[category] = state.session_costs.get(category, 0.0) + dollars
        state.session_costs["without_cache"] += (
            (input_tokens + cache_write + cache_read) / 1e6 * p["input"]
            + output_tokens / 1e6 * p["output"]
            + costs.get("web_search", 0.0)  # caching does not change what searches cost
        )

        # Update Global Stats
        # Saved tokens = everything that hit the cache (read)
        # Full tokens = everything that didn't hit the cache (input + write)
        state.global_stats["total_tokens_full"]  += (input_tokens + cache_write)
        state.global_stats["total_tokens_saved"] += cache_read
        
        # Dollars saved = tokens * (Full Price - Cache Read Price)
        dollars_saved = (cache_read / 1_000_000.0) * (p["input"] - p["read"])
        state.global_stats["total_dollars_saved"] += dollars_saved
    
    # Persist after every interaction
    state.save_global_stats()

def _record_usage(usage, model) -> bool:
    """Add one call's figures to the session totals. A provider that reports
    none (usage is None) adds nothing; returns False so the caller can say so."""
    if usage is None:
        return False
    if not priced():
        # Token counts only: model_prices() would price them at Claude's rates.
        with state.lock:
            state.session_tokens["input"]       += usage.input_tokens
            state.session_tokens["cache_write"] += getattr(usage, "cache_creation_input_tokens", 0)
            state.session_tokens["cache_read"]  += getattr(usage, "cache_read_input_tokens", 0)
            state.session_tokens["output"]      += usage.output_tokens
        return True
    cost = calculate_cost(usage, model)
    _accumulate_usage(usage, model)
    with state.lock:
        state.session_cost += cost
    return True


def _accumulate_compression_stats(info: dict, model=None) -> None:
    """Record tokens saved by LLMLingua-2 in global_stats.

    Priced at the model's 5-minute cache-write rate: the retrieved-context
    block is new on nearly every query (unique top-K chunks), so its first
    trip through the API is a cache write. The input rate would overstate
    savings; the read rate would understate them.

    A provider without dollar pricing (no USD_BUDGET or USAGE capability,
    Gemini and Codex) keeps the token counts but adds no dollars:
    model_prices() would fall back to Claude's rates for its models.
    """
    if not info or info.get("skipped"):
        return
    from llm_light.config import model_prices
    delta = max(0, info["tokens_before"] - info["tokens_after"])
    if delta == 0:
        return
    provider = providers.active()
    priced = provider.has(USD_BUDGET) and provider.has(USAGE)
    dollars = (delta / 1_000_000.0) * model_prices(model)["write"] if priced else 0.0
    with state.lock:
        state.global_stats["total_tokens_pre_compress"]    += info["tokens_before"]
        state.global_stats["total_tokens_post_compress"]   += info["tokens_after"]
        state.global_stats["total_dollars_saved_llmlingua"] += dollars
        state.session_tokens["compress_pre"]  += info["tokens_before"]
        state.session_tokens["compress_post"] += info["tokens_after"]
    state.save_global_stats()

def _summarize_turns(messages: list, focus: str = "") -> tuple:
    lines = []
    for msg in messages:
        role = msg["role"].capitalize()
        content = msg["content"]
        if isinstance(content, list):
            content = " ".join(b.get("text", "") for b in content if b.get("type") == "text")
        lines.append(f"{role}: {content}")
    dialogue = "\n\n".join(lines)
    instructions = (
        "Summarize the following conversation turns concisely (under 300 words).\n"
        "Capture: what was asked, decisions reached, files edited and what changed, "
        "key facts established about the codebase.\n"
        "Output only the summary — no preamble.\n\n"
        + (f"Pay particular attention to: {focus}\n\n" if focus else "")
        + f"<turns>\n{dialogue}\n</turns>"
    )

    return providers.active().summarize(instructions)

def compact_history(focus: str = "") -> int:
    """Replace the whole conversation with a summary of it (/compact [focus]).

    Returns how many turns were summarised; 0 means there was nothing to do.
    """
    history = state.conversation_history
    if not history:
        return 0
    turns = (len(history) + 1) // 2
    _run_pre_compact_hooks("manual", focus)
    summary_text, usage = _summarize_turns(list(history), focus) if focus else _summarize_turns(list(history))
    _record_usage(usage, SUMMARY_MODEL)
    state.checkpoints.clear()  # the summary replaces the turns they point into
    state.cli_session = None   # and the CLI session still holds them
    history[:] = [
        {"role": "user",      "content": f"[Summary of earlier conversation]\n{summary_text}"},
        {"role": "assistant", "content": "Understood, I have context from our earlier discussion."},
    ]
    return turns


def _run_stop_hooks():
    """Stop hooks after a completed API-key turn (#226). Exit 2 cannot send the model
    back to work here, as it can in Claude Code; its message is shown."""
    if _agent_oauth():
        return
    from llm_light import hooks
    if hooks.configured().get("Stop"):
        done = hooks.run_event("Stop", Path.cwd(), stop_hook_active=False)
        if done["blocked"] and done["text"]:
            print(f"  {_ANSI_DIM}Stop hook: {done['text']}{_ANSI_RESET}")


def _run_pre_compact_hooks(trigger: str, focus: str = ""):
    """PreCompact hooks before history compression (#226), informational as in Claude Code."""
    if _agent_oauth():
        return
    from llm_light import hooks
    if hooks.configured().get("PreCompact"):
        done = hooks.run_event("PreCompact", Path.cwd(), match_value=trigger,
                               trigger=trigger, custom_instructions=focus)
        if done["blocked"] and done["text"]:
            print(f"  {_ANSI_DIM}PreCompact hook: {done['text']}{_ANSI_RESET}")


def _history_tokens(messages) -> int:
    """Estimated at 4 characters per token."""
    total = 0
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            content = "".join(b.get("text", "") for b in content)
        total += len(content) // 4
    return total


def _oversized_batch() -> int:
    """How many of the oldest messages to summarise because the history is long, 0 for none
    (#365). Six turns of long replies can hold 25,000 tokens.

    Only when the next turn pays for the whole history anyway: a provider without a prompt
    cache, a subscription turn with no CLI session to resume, or a cache entry past its 5
    minutes. Compressing a cached history writes what is left again at 1.25x input: modelled,
    a session that ends by turn 7 then costs up to 8% more on Sonnet and 87% more on Haiku,
    and only a longer one gets it back (benchmark_session_cache.py). A live CLI session also
    holds the files the agent read. The newest turn always stays, and a batch
    under a quarter of the limit is left: the length is then in the newest turns, and a
    summary of the rest (or of an earlier summary) would save nothing, turn after turn."""
    history, limit = state.conversation_history, config.MAX_HISTORY_TOKENS
    if not limit or state.cli_session or _history_tokens(history) <= limit:
        return 0
    cached = providers.active().has(CACHING) and not _agent_oauth()
    if cached and time.time() - state.last_interaction < config.HISTORY_CACHE_SECS:
        return 0
    batch = min(SUMMARIZE_BATCH, len(history) // 2 - 1) * 2
    return batch if batch > 0 and _history_tokens(history[:batch]) >= limit // 4 else 0


def _maybe_compress_history():
    over_cap = len(state.conversation_history) > MAX_HISTORY_TURNS * 2
    batch_msgs = SUMMARIZE_BATCH * 2 if over_cap else _oversized_batch()
    if not batch_msgs:
        return
    _run_pre_compact_hooks("auto")
    if over_cap:
        state.checkpoints.clear()  # their history lengths stop matching either way
        # The next prompt carries the shorter history into a new CLI session, which is
        # also what bounds a session: the old one grows with every file the agent reads.
        state.cli_session = None
    to_summarize = state.conversation_history[:batch_msgs]
    remaining    = state.conversation_history[batch_msgs:]
    try:
        print(f"  {_T_SYS}  Compressing history…", end="", flush=True)
        summary_text, usage = _summarize_turns(to_summarize)
        _record_usage(usage, SUMMARY_MODEL)
        summary_pair = [
            {"role": "user",      "content": f"[Summary of earlier conversation]\n{summary_text}"},
            {"role": "assistant", "content": "Understood, I have context from our earlier discussion."},
        ]
        state.conversation_history = summary_pair + remaining
        state.checkpoints.clear()
        print(f" done")
    except Exception as e:
        if not over_cap:
            print(f"\n  {_T_ERR}  History compression failed ({e}); keeping it in full.")
            return
        print(f"\n  {_T_ERR}  History compression failed ({e}) — truncating.")
        state.conversation_history = state.conversation_history[-(MAX_HISTORY_TURNS * 2):]

# Changing the top-level effort between requests invalidates the cached
# conversation, and on some models the cached tools and system prompt too. So
# every request sends BASE_EFFORT, and each turn's routed effort travels as an
# effort-only system message (EFFORT_BETA), which keeps the cache. Lowering
# effort that way is reliable, so the base is the highest level used often.
BASE_EFFORT = "high"
# Most tool rounds one API turn may run (tests/unit/test_llm.py reads it here).
_API_TOOL_STEPS = 8
EFFORT_BETA = "mid-conversation-output-config-2026-07-01"

# The 1h cache TTL used in _build_system_blocks() requires the first beta;
# without it the API silently drops the cache_control block (no caching at all).
# The second allows the effort messages above.
_EXTENDED_CACHE_HEADERS = {"anthropic-beta": f"extended-cache-ttl-2025-04-11,{EFFORT_BETA}"}

# The 5.5 models always think adaptively; depth is set by output_config.effort
# and a thinking budget is rejected with a 400. Thinking tokens count against
# max_tokens, so the router's caps (sized for the answer alone) would truncate
# replies. Requests stream, so a larger cap costs nothing unless it is used.
_MIN_MAX_TOKENS = {"low": 8_000, "medium": 16_000, "high": 32_000, "max": 64_000}


def _agent_oauth() -> bool:
    """True when a CLI agent (not the SDK) answers and can edit files itself."""
    return AUTH_MODE == "OAUTH" and providers.active().has(AGENT)


def _apply_effort(create_kwargs: dict, effort: str) -> None:
    """Run the request's last user turn at `effort` without changing the top-level effort."""
    create_kwargs["output_config"] = {"effort": BASE_EFFORT}
    create_kwargs["max_tokens"] = max(create_kwargs["max_tokens"], _MIN_MAX_TOKENS[effort])
    # The effort message goes right before the question and is not stored in
    # the history: the history's cache breakpoint sits ahead of it, so the next
    # turn's prefix still matches. The CLI path flattens messages to text.
    if effort != BASE_EFFORT and providers.active().has(EFFORT) and not _agent_oauth():
        messages = create_kwargs["messages"]
        create_kwargs["messages"] = messages[:-1] + [
            {"role": "system", "content": [], "output_config": {"effort": effort}},
            messages[-1],
        ]


def _build_system_blocks(skeleton, ttl="1h"):
    # ttl=None is the API's default 5 minutes, for a run of one turn (#367): its tool
    # rounds and retries follow within seconds, so it would pay 2x input for an hour
    # it does not use, against 1.25x. A second -p run within 5 minutes still reads it.
    #
    # Skeleton uses the 1-hour extended TTL: it changes only when source files
    # or .md docs are edited (rare within a session), so the 5-minute default
    # forces unnecessary cache writes on idle conversations. The 1h variant
    # costs 2x on write but reads stay at $0.30/M for an hour, which dominates
    # for any session with idle gaps over 5 min.
    # The user's own instructions, then --append-system-prompt; neither, and the text
    # is SYSTEM_PROMPT alone, as it was.
    from llm_light import instructions
    system = "\n\n".join(part for part in (SYSTEM_PROMPT, instructions.text(), state.extra_system) if part)
    blocks = [
        {"type": "text", "text": system},
        {"type": "text", "text": skeleton,
         "cache_control": {"type": "ephemeral", **({"ttl": ttl} if ttl else {})}},
    ]
    return blocks


_SNAPSHOT_MAX_BYTES = 2_000_000


def _git_modified_snapshot():
    """The files dirty in the working tree, with what each holds:
    {path: bytes}, or (size, mtime) for one over 2 MB, None if unreadable.

    Used in OAUTH mode to detect edits the Claude CLI agent made directly
    via its own Read/Edit/Bash tools (`--tools ""` doesn't actually disable
    those in CLI 2.1.118). We snapshot before the API call and compare after
    so we only commit files the agent touched during this turn, not
    whatever the user had dirty beforehand. The content matters for a file
    that was dirty already: its name is in both snapshots (#275).
    """
    from llm_light import git_manager
    if not git_manager.is_git_repo():
        return {}
    return {path: _snapshot_of(path) for path in git_manager.get_modified_files(rename_sources=True)}


def _snapshot_of(path):
    try:
        p = Path(path)
        st = p.stat()
        if st.st_size > _SNAPSHOT_MAX_BYTES:
            return (st.st_size, st.st_mtime_ns)
        return p.read_bytes()
    except OSError:
        return None


def _drop_cut_off_edits(edits):
    """Edits from a reply that stopped at max_tokens are not applied (#271).

    The cut may fall inside a block, and parse_edit_blocks needs the closing
    fence, so only the blocks before it come back: half of a two-file refactor
    is worse than none. A refusal gets a line too.
    """
    stop = state.last_stop_reason
    if stop == "max_tokens":  # the block the cut fell in is not one of the complete ones
        edits = [e for e in edits if e["type"] != "malformed"]
    if stop == "refusal":
        print(f"  {_T_ERR}  The model declined to answer (stop reason: refusal).")
    if stop != "max_tokens":
        return edits
    if edits:
        n = len(edits)
        print(f"  {_T_ERR}  The reply was cut off at the output limit; its {n} complete edit "
              f"block{'s' if n != 1 else ''} {'were' if n != 1 else 'was'} not applied. "
              f"Ask again, or for a smaller change.")
        return []
    print(f"  {_ANSI_DIM}The reply was cut off at the output limit.{_ANSI_RESET}")
    return edits


# Stands in the history for a reply without text. An empty message there makes the API
# refuse every request that carries it, so each question after it failed until /clear.
_NO_TEXT = "(no text in this reply)"


def _no_answer(reply, edits, file=None) -> bool:
    """Whether the turn ended with nothing, and a line that says so. A subscription's agent
    may edit files without a word, and _drop_cut_off_edits reports a refusal."""
    if reply.strip() or edits or _agent_oauth():
        return False
    stop = state.last_stop_reason
    if stop != "refusal":
        print(f"  {_T_ERR}  No answer: the model sent no text{f' (stop reason: {stop})' if stop else ''}. "
              "Ask again, or a narrower question.", file=file)
    return True


class _Corrections:
    """The edit blocks of one turn across its attempts. A correction often holds only
    the block that failed, so the files whose blocks were fine are kept from the reply
    before it; a file sent again replaces what was kept of it."""

    def __init__(self):
        self.kept, self.asked = [], False

    def merged(self, edits):
        if not edits:
            return edits
        again = {e["path"] for e in edits}
        return [e for e in self.kept if e["path"] not in again] + edits

    def request(self, errors, edits) -> str:
        """The message that asks for a correction, and what to keep until it comes."""
        failed = {getattr(err, "path", None) for err in errors}
        self.kept = [] if None in failed else [e for e in edits if e["path"] not in failed]
        self.asked = True
        message = "[Error] No edit was applied yet. The code you provided failed with the following errors:\n" \
                  + "\n".join(errors) + "\nPlease provide corrected SEARCH/REPLACE blocks, all of them for "
        if not self.kept:
            return message + "each file."
        fine = ", ".join(dict.fromkeys(e["path"] for e in self.kept))
        return message + f"each file you send. The blocks for {fine} were fine and are kept: leave them out."

    def missing(self, planned, edits) -> str:
        """What to tell the user when a requested correction holds no edit."""
        return "" if edits or planned or not self.asked else \
            "The reply has no corrected edit block; no edit was applied."


def _agent_edits_since(pre):
    """(files the agent made dirty, files dirty before that it changed)."""
    post = _git_modified_snapshot()
    before = pre if isinstance(pre, dict) else dict.fromkeys(pre or ())
    new = {p for p in post if p not in before}
    changed = {p for p in post if p in before and before[p] is not None and post[p] != before[p]}
    return new, changed, before


def _handle_agent_edits(pre, explanation, auto_apply=False):
    """After an OAUTH turn: commit what the agent made dirty, and show, without
    committing, what it changed in files that already held the user's own
    uncommitted work. Committing those would mix the two, and /undo would
    then take the user's work back too; it takes back only the agent's part."""
    from llm_light import git_manager
    new, changed, before = _agent_edits_since(pre)
    committed = bool(new) and _commit_agent_edits(new, explanation, auto_apply=auto_apply)
    if changed:
        from llm_light.ui import show_diff
        print()
        for path in sorted(changed):
            old, now = before[path], _snapshot_of(path)
            if isinstance(old, bytes) and isinstance(now, bytes):
                show_diff(path, now.decode("utf-8", "replace"),
                          old_content=old.decode("utf-8", "replace"))
            print(f"  {_T_EDIT}  {path}  {_ANSI_DIM}(edited by the agent, not committed: "
                  f"it also holds your uncommitted changes; /undo takes only the edit back){_ANSI_RESET}")
        git_manager.remember_uncommitted(
            {path: (before[path], git_manager.file_bytes(path)) for path in changed
             if isinstance(before[path], bytes)}, committed is True)


def _commit_agent_edits(new_files, explanation, auto_apply=False):
    """Commit edits the OAUTH CLI agent made directly (outside our
    SEARCH/REPLACE pipeline). Shows a git diff per file first; if stdin is
    interactive and auto_apply is False, asks before committing. Returns
    whether a commit was made.
    """
    from llm_light import git_manager
    files = sorted(new_files)
    if not files:
        return False

    print()
    # Render the diff straight from git so we don't have to track old content
    from llm_light.ui import show_diff, show_unified_diff
    import subprocess as _sub
    for f in files:
        try:
            diff_out = _sub.run(
                [*git_manager._GIT, *git_manager.DIFF, "--", f],
                capture_output=True, text=True,
                encoding="utf-8", errors="replace",
                stdin=_sub.DEVNULL,
            ).stdout
        except Exception:
            diff_out = ""
        if diff_out.strip():
            show_unified_diff(f"{f}  (agent edit)", diff_out)
        elif os.path.isfile(f):
            # git diff is silent for an untracked file: a new one the agent made.
            try:
                show_diff(f, Path(f).read_text(encoding="utf-8", errors="replace"), old_content="")
            except OSError:
                print(f"  {_T_EDIT}  {f}  {_ANSI_DIM}(agent edit){_ANSI_RESET}")
        else:
            print(f"  {_T_EDIT}  {f}  {_ANSI_DIM}(deleted by the agent){_ANSI_RESET}")

    if auto_apply or state.auto_commit_agent_edits or permissions.auto_edits():
        commit = True
    elif not sys.stdin.isatty():
        commit = True
    else:
        n = len(files)
        choice = choose(
            f"Commit the agent's change{'s' if n != 1 else ''} to {n} file{'s' if n != 1 else ''}?",
            [("yes", "Yes"),
             ("always", "Yes, and don't ask again this session"),
             ("no", "No, leave them uncommitted")],
        )
        if choice == "always":
            state.auto_commit_agent_edits = True
        commit = choice in ("yes", "always")

    if not commit:
        print(f"  {_T_EDIT}  Kept in working tree; not committed.\n")
        return False

    return git_manager.auto_commit(files, explanation)



def _apply_skeleton(new_skeleton):
    # last_interaction stays: it paces the warm of the entry the conversation uses, which
    # a change leaves in place (plan_skeleton).
    with state.lock:
        state.skeleton_context = new_skeleton
        state.skeleton_parts = {"text": new_skeleton, "paths": state._skeleton_paths,
                                "docs": dict(state._skeleton_md_parts)}


# A note may hold this share of the text a rewrite would write again. A rewrite writes the
# skeleton at 2x input and the history at 1.25x, once; the note is new input on every later
# turn, so at a quarter it would cost more within about five to eight turns.
_NOTE_SHARE = 4


def plan_skeleton() -> tuple:
    """(skeleton, note): the skeleton the next turn sends, and what changed since it was
    written, for the question.

    The skeleton comes before the messages in the cached prefix, so sending a new one
    rewrites its 1-hour entry and the whole history's (on a subscription, the resumed CLI
    session's). A conversation therefore keeps the one it started with and names the
    changes (#364). It takes the current one when there is nothing to protect: no history,
    an entry past its hour, a provider without a prompt cache, or a note so long that the
    rewrite costs less."""
    with state.lock:
        current, parts, frozen = state.skeleton_context, state.skeleton_parts, state.frozen_skeleton
        history = list(state.conversation_history)
    if (not frozen or not history or not parts or parts["text"] != current
            or time.time() - frozen["at"] >= config.CACHE_LIFETIME_SECS
            or not providers.active().has(CACHING)):
        return current, ""
    changes = changes_since(frozen, parts)
    if not changes:
        return frozen["text"], ""
    note = ("[Project changes since the directory structure and the docs in the system prompt "
            f"were written; these apply:\n{changes}]\n")
    rewritten = len(current) + sum(len(str(m.get("content", ""))) for m in history)
    if len(note) * _NOTE_SHARE > rewritten:
        return current, ""
    return frozen["text"], note


def _keep_skeleton(skeleton: str) -> None:
    """The turn about to run sends `skeleton`: later turns of the conversation keep it."""
    with state.lock:
        frozen, parts = state.frozen_skeleton, state.skeleton_parts
        if not frozen or frozen["text"] != skeleton:
            frozen = parts if parts and parts["text"] == skeleton else None
        state.frozen_skeleton = {**frozen, "at": time.time()} if frozen else None


def touch_skeleton() -> None:
    """A request just read or wrote the kept skeleton's cache entry: its hour starts again."""
    with state.lock:
        if state.frozen_skeleton:
            state.frozen_skeleton["at"] = time.time()

def _update_skeleton():
    _apply_skeleton(build_skeleton())

def warm_cache(quiet=False):
    # A warm is spend the user did not ask for: none at the /budget cap (#319).
    with state.lock:
        budget, spent = state.session_budget, state.session_cost
    if budget is not None and spent >= budget:
        return
    providers.active().warm(quiet=quiet)

def full_refresh(quiet=False):
    if quiet:
        _update_skeleton()
        index_files(quiet=True)
        if AUTH_MODE == "API_KEY":
            warm_cache(quiet=True)
    else:
        with _Spinner("Building skeleton") as spinner:
            _update_skeleton()
            spinner.update("Indexing source files")
            index_files(quiet=True)
            if AUTH_MODE == "API_KEY":
                spinner.update("Warming cache")
                warm_cache(quiet=True)

# Both run on the file watcher's thread: quiet, so nothing prints into a
# streaming reply or over the prompt. Neither warms the cache: the next turn
# writes the new skeleton's entry anyway, so a warm here only adds a read, and
# each further change before that turn (a new file, an editor's rename on
# save) was another full 1-hour write (benchmark_cache_warming.py --changes).
def refresh_skeleton_only():
    _apply_skeleton(_refresh_tree_only())

def refresh_md_files(paths: list) -> None:
    if not paths:
        return
    tracked = _tracked_md()
    changed = [p for p in paths if _refresh_single_md(p, tracked)]
    if changed:
        _apply_skeleton(_assemble_skeleton())
        what = changed[0] if len(changed) == 1 else f"{len(changed)} Markdown files"
        notify(f"{what} changed; your next question carries {'it' if len(changed) == 1 else 'them'}")


_CLARIFY_PHRASES = frozenset({
    "why", "how", "how come", "explain", "explain that", "elaborate",
    "more", "tell me more", "go on", "continue", "and", "and then",
    "what do you mean", "huh", "wait", "really", "ok", "okay",
    "that's it", "is that all", "anything else", "go ahead", "please",
})

_PRONOUN_REFS = frozenset({"that", "this", "it", "those", "these", "them"})


def _is_meta(query: str) -> bool:
    """A greeting, thanks or a request about the session ("hi", "help", "compact"), as a whole:
    routed to Haiku at low effort, and given no retrieved code (#324)."""
    q = query.lower()
    return ((len(q.split()) < 5 and q.strip(" ?!.") in _META_SIGNALS)
            or _PLEASANTRIES.fullmatch(q.strip().replace(chr(8217), "'")) is not None)  # a curly apostrophe


def _attached_files(context: str) -> set:
    """The paths of the files attached whole in `context` (@path), which retrieval skips."""
    return {path for path, _ in _FILE_BLOCK.findall(context)} if context else set()


def _is_followup_clarification(query: str) -> bool:
    """Detect short pronoun-reference follow-ups that don't need fresh RAG.

    Returns True only when there's prior conversation history AND the query
    is a short clarification ("why?", "explain that", "more"). Skipping
    retrieval on these saves the full retrieval token budget (1.5K-6K) per
    turn — they would have pulled chunks based on noise anyway, since
    pronouns don't embed meaningfully.
    """
    if not state.conversation_history:
        return False
    q = query.lower().strip().rstrip("?.! ")
    if not q:
        return False
    words = q.split()
    if len(words) > 6:
        return False
    if q in _CLARIFY_PHRASES:
        return True
    # Short queries dominated by pronoun refs: "explain that", "more on it"
    if len(words) <= 4 and any(w in _PRONOUN_REFS for w in words):
        return True
    return False


def _doc_excerpts_text(query: str) -> str:
    """The doc excerpts that go with `query` to a provider that cannot open files
    (skeleton.doc_excerpts, #180). A clarification ("why?") names no doc, so it gets those
    of the question it follows."""
    if _is_meta(query):
        return ""
    if _is_followup_clarification(query):
        from llm_light.commands import _history_text
        with state.lock:
            asked = [_history_text(m["content"]).split("\n\n", 1)[0]
                     for m in state.conversation_history if m["role"] == "user"]
        query = next((q for q in reversed(asked) if not _is_followup_clarification(q)), query)
    docs = doc_excerpts(query)
    return ("Project docs closest to the question (excerpts; the directory structure lists the others):\n"
            f"{docs}\n\n") if docs else ""


def _extra_dirs_note() -> str:
    """Names the directories /add-dir opened to the agent, which it would not look in
    unasked. Empty without them, or for a provider with no file tools, so the request is
    what it was. With an API key it also says how llm_light's own tools, whose descriptions
    speak of project paths only, reach them (tools._locate, tools._grep_base)."""
    from llm_light import config as _config
    if not _config.EXTRA_DIRS:
        return ""
    if _agent_oauth():
        return ("[Also readable, read-only, with Read, Grep and Glob: "
                + "; ".join(_config.EXTRA_DIRS) + "]\n")
    if not providers.active().has(AGENT):
        return ""
    dirs = [Path(d).as_posix() for d in _config.EXTRA_DIRS]
    return ("[Also readable, read-only: " + "; ".join(dirs) + ". Give read_file and list_files "
            "an absolute path there; grep searches one when its glob starts with it, "
            f"e.g. '{dirs[0]}/*'.]\n")


def _question_text(query, context):
    """The question block: the plan/bypass note (none in default mode), the
    question, then anything attached (@file contents, !command output)."""
    api_shell = not _agent_oauth() and providers.active().has(SHELL)
    note = permissions.question_note(api_shell=api_shell) + _extra_dirs_note()
    return f"Question:\n{note}{query}" + (f"\n\n{context}" if context else "")


_FILE_BLOCK = re.compile(r'<file path="([^"\n]*)">\n(.*?)\n</file>', re.S)


def _context_for_history(context: str) -> str:
    """What the history keeps of a turn's attachments (#322). They went with that turn in
    full; every later turn resends the history, and a 50,000-character file stayed in it
    for up to MAX_HISTORY_TURNS turns, as it was when attached even after an edit. Short
    attachments stay; an attached file becomes a note naming it, so the model can read
    it again; what is left keeps its start and its end, where a build prints its error."""
    from llm_light import config as _config
    limit = _config.HISTORY_CONTEXT_CHARS
    if len(context) <= limit:
        return context

    def note(match):
        lines = len(match.group(2).splitlines())
        return (f'<file path="{match.group(1)}">[{lines:,} lines, sent with this question and left '
                "out of the history: read the file again if it is needed]</file>")

    text = _FILE_BLOCK.sub(note, context)
    if len(text) <= limit:
        return text
    half = limit // 2
    return (text[:half] + f"\n[... {len(text) - 2 * half:,} characters sent with this question and "
            "left out of the history ...]\n" + text[-half:])


def _images_note(images) -> str:
    """Naming attached images: for the agent, which reads them itself, and for the history,
    which keeps the path and not the bytes."""
    return "Attached image" + ("s" if len(images) > 1 else "") + ": " + ", ".join(i["path"] for i in images)


def _with_images(context, images):
    """On the subscription the prompt is text, so the agent opens the image itself."""
    if not (images and _agent_oauth()):
        return context
    note = f"{_images_note(images)}. Open each with your Read tool before answering."
    return f"{context}\n\n{note}" if context else note


def _image_blocks(images) -> list:
    """API-key turns carry the image itself, after the question."""
    if not images or _agent_oauth():
        return []
    return [{"type": "image", "source": {"type": "base64", "media_type": i["media_type"], "data": i["data"]}}
            for i in images]


def _extra(context):
    """`context` as a keyword only when there is some, so a turn without
    attachments calls exactly as it did before they existed."""
    return {"context": context} if context else {}


def _plan_split(edits):
    """In plan mode, (edits proposed, []): nothing is applied. Else ([], edits)."""
    return (edits, []) if edits and permissions.plan() else ([], edits)


def _report_plan(planned, file=None):
    if planned:
        n = len(planned)
        print(f"  {_T_EDIT}  Plan mode: {n} proposed change{'s' if n != 1 else ''} not applied. "
              "shift+tab or /permissions leaves plan mode.", file=file)


def chat(query, auto_apply=False, use_index=True, context="", images=(), no_retrieval=""):
    """One interactive turn. `context` (attached files, !command output) goes
    after the question; routing and retrieval see the typed question only, so
    an attached file cannot push a short question to the top tier. `no_retrieval` says why
    this question gets no retrieved code, for /why; empty, it is retrieved for as usual.

    Returns True when the turn completed, False when it was interrupted or failed.
    Both of those are reported here and swallowed, so a caller that goes on to
    another turn (/loop) can only learn of them from the result."""
    # With an API key llm_light runs the user's UserPromptSubmit hooks itself; the
    # claude CLI agent runs them on a subscription (#226).
    if not _agent_oauth():
        from llm_light import hooks
        if hooks.configured().get("UserPromptSubmit"):
            submitted = hooks.run_event("UserPromptSubmit", Path.cwd(), prompt=query)
            if submitted["blocked"]:
                print(f"  {_T_ERR}  A UserPromptSubmit hook refused this question: {submitted['text']}")
                return False
            if submitted["context"]:
                context = (context + "\n\n" if context else "") + f"UserPromptSubmit hook:\n{submitted['context']}"
    routed_model, effort, max_tok = _finalize_route(*route_query(query))
    token_budget = _RETRIEVAL_BUDGET[effort]

    from llm_light.indexer import _chunk_label
    skipped_reason = None
    if no_retrieval:
        retrieved_ctx, hits = "", []
        skipped_reason = no_retrieval
    elif not use_index:
        retrieved_ctx, hits = "", []
        skipped_reason = "index still building"
        print(
            f"  {_T_RAG}  {_ANSI_DIM}index still building — Claude will search the code itself{_ANSI_RESET}"
        )
    elif _is_followup_clarification(query):
        retrieved_ctx, hits = "", []
        skipped_reason = "clarification follow-up"
        print(
            f"  {_T_RAG}  {_ANSI_DIM}skipping retrieval — clarification follow-up{_ANSI_RESET}"
        )
    elif _is_meta(query):
        retrieved_ctx, hits = "", []
        skipped_reason = "greeting or meta request"
    else:
        attached = _attached_files(context)
        retrieved_ctx, hits = retrieve(query, token_budget=token_budget, effort=effort,
                                       **({"exclude_files": attached} if attached else {}))

    compression_info = None
    if retrieved_ctx and config.LLMLINGUA_ENABLED:
        retrieved_ctx, compression_info = compress_context(retrieved_ctx)
        _accumulate_compression_stats(compression_info, routed_model)
        if compression_info and not compression_info.get("skipped"):
            pct = compression_info["ratio"] * 100
            tag = "cached" if compression_info.get("cached") else f"{compression_info['elapsed_ms']:.0f} ms"
            print(
                f"  {_T_RAG}  {_ANSI_DIM}LLMLingua "
                f"{compression_info['tokens_before']:,}→{compression_info['tokens_after']:,} "
                f"({pct:.0f}%, {tag}){_ANSI_RESET}"
            )

    if hits:
        names = "  ".join(_chunk_label(p) for p, _ in hits)
        print(f"  {_T_RAG}  {_ANSI_DIM}{names}{_ANSI_RESET}")

    record_retrieval(query, routed_model, effort, token_budget, hits,
                     compression=compression_info, skipped_reason=skipped_reason,
                     routing=_last_route_info.copy() if _last_route_info else None,
                     retrieved_tokens=len(retrieved_ctx) // 4)

    _maybe_compress_history()
    skeleton, skeleton_note = plan_skeleton()
    _keep_skeleton(skeleton)
    # After compressing: it shortens the history and clears the checkpoints,
    # and /rewind cuts the history at this length (#274).
    from llm_light.commands import checkpoint
    turn_checkpoint = checkpoint(query)
    trimmed = state.conversation_history[-(MAX_HISTORY_TURNS * 2):]

    if trimmed:
        last_msg = trimmed[-1]
        if isinstance(last_msg["content"], str):
            trimmed[-1] = {
                "role": last_msg["role"],
                "content": [{"type": "text", "text": last_msg["content"], "cache_control": {"type": "ephemeral"}}]
            }

    current_blocks = []
    if retrieved_ctx:
        current_blocks.append({
            "type": "text",
            "text": f"Retrieved Codebase Context:\n{retrieved_ctx}\n\n",
            "cache_control": {"type": "ephemeral"},
        })
    current_blocks.append({"type": "text",
                           "text": (skeleton_note + ("" if no_retrieval else _doc_excerpts_text(query))
                                    + _question_text(query, _with_images(context, images)))})
    current_blocks.extend(_image_blocks(images))
    messages = trimmed + [{"role": "user", "content": current_blocks}]

    system = _build_system_blocks(skeleton)

    create_kwargs = dict(
        model=routed_model,
        max_tokens=max_tok,
        system=system,
        messages=messages,
        extra_headers=_EXTENDED_CACHE_HEADERS,
    )
    _apply_effort(create_kwargs, effort)

    # Snapshot dirty files BEFORE the API call so we can distinguish agent
    # edits (OAUTH mode: the CLI's own Read/Edit/Bash tools aren't actually
    # blocked by --tools "") from changes the user had pending.
    pre_modified = _git_modified_snapshot() if _agent_oauth() else set()

    corrections = _Corrections()
    try:
        for attempt in range(3):
            # Esc stops the turn like Ctrl+C, only while the model answers (esc_key.py).
            with esc_key.listening():
                state.last_stop_reason = None
                reply, usage, was_streamed = providers.active().complete(create_kwargs)

            planned, edits = _plan_split(parse_edit_blocks(reply))
            edits = corrections.merged(_drop_cut_off_edits(edits))

            if edits:
                lint_errs = apply_edits(edits, check_only=True)
                if lint_errs:
                    _record_usage(usage, routed_model)

                    outcome = f"requesting correction (attempt {attempt+1}/3)…" if attempt < 2 \
                        else "Gave up after 3 attempts; no edit was applied"
                    print(f"\n  {_T_ERR}  {_ANSI_RED}Syntax errors detected — {outcome}{_ANSI_RESET}")
                    for err in lint_errs:
                        print(f"    {_ANSI_DIM}{err.strip().replace(chr(10), ' ')}{_ANSI_RESET}")

                    err_msg = corrections.request(lint_errs, edits)

                    create_kwargs["messages"].append({"role": "assistant", "content": reply})
                    create_kwargs["messages"].append({"role": "user", "content": [{"type": "text", "text": err_msg}]})

                    # The breakpoints stay: the retry reads the history and the
                    # retrieved chunks this attempt just wrote, instead of paying
                    # full input for them again.
                    continue

            state.conversation_history.append(
                {"role": "user", "content": query + (f"\n\n{_context_for_history(context)}" if context else "")
                 + (f"\n\n[{_images_note(images)}]" if images else "")})

            if edits:
                labels = ", ".join(e["path"] for e in edits)
                clean_reply = strip_edit_blocks(reply).strip()
                clean_reply = (clean_reply + f"\n[Files edited: {labels}]").strip()
            else:
                clean_reply = reply if reply.strip() else _NO_TEXT
            state.conversation_history.append({"role": "assistant", "content": clean_reply})
            from llm_light.commands import record_reply
            record_reply(reply)

            has_usage = _record_usage(usage, routed_model)
            with state.lock:
                state.last_interaction = time.time()
            touch_skeleton()

            state.turn_count += 1
            turns = state.turn_count
            state.checkpoints.append(turn_checkpoint)

            explanation = strip_edit_blocks(reply).strip() if edits else reply
            if explanation and not was_streamed:
                print(f"\n{_ANSI_CYAN}{_ANSI_BOLD}{_SYM_RESP}{_ANSI_RESET} ", end="", flush=True)
                _print_reply(explanation)
                sys.stdout.flush()
            _no_answer(reply, edits or planned)
            _report_plan(planned)
            if corrections.missing(planned, edits):
                print(f"  {_T_ERR}  {corrections.missing(planned, edits)}")
            if edits:
                apply_edits(edits, explanation=explanation, auto_apply=auto_apply)
            elif _agent_oauth():
                # No SEARCH/REPLACE block but the CLI agent may have edited
                # files itself. Diff against the pre-call snapshot; commit
                # anything new so /undo can revert it. Use the user's
                # original query as the commit message — the agent's reply
                # is narration ("Let me first check…") and makes for a
                # noisy commit log.
                _handle_agent_edits(pre_modified, query, auto_apply=auto_apply)

            providers.active().turn_done()
            _run_stop_hooks()
            print()
            if has_usage:
                print_stats(usage, label=f"Turn {turns}", model=routed_model)
            else:
                print(f"  {_ANSI_DIM}{usage_unavailable(providers.active().name)}{_ANSI_RESET}")
            return True
        state.cli_session = None  # every attempt failed, so no turn went in the history
        return False

    except KeyboardInterrupt:
        state.cli_session = None  # the session may hold a turn the history does not
        note = (" The agent was stopped; files it already changed are left"
                " uncommitted in the working tree.") if _agent_oauth() else ""
        print(f"\n  {_T_ERR}  Interrupted.{note}")
        return False
    except NotLoggedIn:
        # Re-raise so main.py can handle the interactive login trigger
        raise
    except Exception as e:
        state.cli_session = None  # as above
        print(f"\n[Error] API call failed: {e}")
        return False

# How long a one-shot OAuth run waits for the index before asking without it.
# A warm cache loads in a few seconds; a cold build takes minutes.
_ONE_SHOT_INDEX_WAIT_SECS = 20


def one_shot(prompt, auto_apply=False, context="", images=()):
    extra = {**_extra(context), **({"images": images} if images else {})}
    return _with_index(lambda use_index: _one_shot_turn(prompt, auto_apply, use_index=use_index, **extra))


def continue_turn(prompt, auto_apply=False, context="", images=()):
    """`-c -p`: one turn on this project's saved conversation, saved again afterwards.
    Returns whether the turn completed."""
    from llm_light import session
    print(f"{_T_SYS} {session.restore()}", file=sys.stderr)
    extra = {**_extra(context), **({"images": images} if images else {})}
    done = _with_index(lambda use_index: chat(prompt, auto_apply=auto_apply, use_index=use_index, **extra))
    session.save()
    return done


def _with_index(turn):
    """Prepare the skeleton and index for a process that runs one turn, then run it."""
    print(f"{_T_SYS} Building context...", file=sys.stderr)
    _update_skeleton()

    if not _agent_oauth():
        # Retrieval is the model's starting point here, so wait for the index.
        # dense="skip": one-shot exits before a background pass could finish;
        # dense vectors already cached are still used.
        index_files(dense="skip")
        return turn(True)

    # The CLI agent can Read/Grep the repo itself, so a cold build (minutes
    # of CPU embedding) must not hold up the answer. It keeps running and is
    # joined before exit, so the next run starts from a full cache.
    import threading as _threading
    index_error = []

    def _build_index():
        try:
            index_files(quiet=True, dense="skip")
        except Exception as e:  # reported below; the turn goes on without it
            index_error.append(e)

    index_thread = _threading.Thread(target=_build_index, daemon=True, name="llm-light-index")
    index_thread.start()
    index_thread.join(_ONE_SHOT_INDEX_WAIT_SECS)
    use_index = not index_thread.is_alive() and not index_error
    if index_thread.is_alive():
        print(f"  {_T_RAG}  {_ANSI_DIM}index still building — Claude will search the code itself{_ANSI_RESET}",
              file=sys.stderr)
    elif index_error:
        print(f"  {_T_ERR}  Indexing failed ({index_error[0]}); continuing without retrieval", file=sys.stderr)
    try:
        return turn(use_index)
    finally:
        if index_thread.is_alive():
            print(f"  {_T_RAG}  {_ANSI_DIM}finishing the index so the next run can use it…{_ANSI_RESET}",
                  file=sys.stderr, flush=True)
            index_thread.join()


def _one_shot_turn(prompt, auto_apply, use_index, context="", images=()):
    routed_model, effort, max_tok = _finalize_route(*route_query(prompt))
    if use_index and not _is_meta(prompt):
        attached = _attached_files(context)
        retrieved_ctx, hits = retrieve(prompt, token_budget=_RETRIEVAL_BUDGET[effort], effort=effort,
                                       **({"exclude_files": attached} if attached else {}))
    else:
        retrieved_ctx, hits = "", []

    if retrieved_ctx and config.LLMLINGUA_ENABLED:
        retrieved_ctx, info = compress_context(retrieved_ctx)
        _accumulate_compression_stats(info, routed_model)

    from llm_light.indexer import _chunk_label

    if hits:
        names = "  ".join(_chunk_label(p) for p, _ in hits)
        print(f"  {_T_RAG}  {_ANSI_DIM}{names}{_ANSI_RESET}", file=sys.stderr)

    with state.lock:
        skeleton = state.skeleton_context

    ctx_prefix = f"Retrieved Codebase Context:\n{retrieved_ctx}\n\n" if retrieved_ctx else ""
    question = ctx_prefix + _doc_excerpts_text(prompt) + _question_text(prompt, _with_images(context, images))
    image_blocks = _image_blocks(images)
    create_kwargs = dict(
        model=routed_model,
        max_tokens=max_tok,
        system=_build_system_blocks(skeleton, ttl=None),
        messages=[{"role": "user", "content": [{"type": "text", "text": question}, *image_blocks]
                   if image_blocks else question}],
        extra_headers=_EXTENDED_CACHE_HEADERS,
    )
    _apply_effort(create_kwargs, effort)

    # See chat() for rationale — snapshot to detect agent edits in OAUTH mode.
    pre_modified = _git_modified_snapshot() if _agent_oauth() else set()

    corrections = _Corrections()
    try:
        for attempt in range(3):
            state.last_stop_reason = None
            reply, usage, was_streamed = providers.active().complete(create_kwargs)

            planned, edits = _plan_split(parse_edit_blocks(reply))
            edits = corrections.merged(_drop_cut_off_edits(edits))

            if edits:
                lint_errs = apply_edits(edits, check_only=True)
                if lint_errs:
                    _record_usage(usage, routed_model)

                    if attempt < 2:
                        print(f"  {_T_ERR}  Syntax errors — correcting (attempt {attempt+1}/3)…", file=sys.stderr)
                    for err in lint_errs:
                        print(f"    {err.strip().replace(chr(10), ' ')}", file=sys.stderr)

                    err_msg = corrections.request(lint_errs, edits)
                    create_kwargs["messages"].append({"role": "assistant", "content": reply})
                    create_kwargs["messages"].append({"role": "user", "content": [{"type": "text", "text": err_msg}]})

                    # The breakpoints stay: the retry reads the history and the
                    # retrieved chunks this attempt just wrote, instead of paying
                    # full input for them again.
                    continue

            from llm_light.commands import record_reply
            record_reply(reply)

            explanation = strip_edit_blocks(reply).strip() if edits else reply
            if explanation and not was_streamed:
                print(f"\n{_ANSI_CYAN}{_ANSI_BOLD}{_SYM_RESP}{_ANSI_RESET} ", end="", flush=True)
                print(explanation)
                sys.stdout.flush()
            unanswered = _no_answer(reply, edits or planned, file=sys.stderr)
            _report_plan(planned, file=sys.stderr)
            if corrections.missing(planned, edits):
                print(f"  {_T_ERR}  {corrections.missing(planned, edits)}", file=sys.stderr)
            if edits:
                apply_edits(edits, explanation=explanation, auto_apply=auto_apply)
            elif _agent_oauth():
                # See chat() — use the prompt, not the agent's narration.
                _handle_agent_edits(pre_modified, prompt, auto_apply=auto_apply)

            if _record_usage(usage, routed_model):
                print_stats(usage, label="Stats", file=sys.stderr, model=routed_model)
            else:
                print(f"  {_ANSI_DIM}{usage_unavailable(providers.active().name)}{_ANSI_RESET}",
                      file=sys.stderr)
            return not unanswered

        # A script must be able to tell: this used to exit 0 with no edit applied.
        raise SystemExit(f"{_T_ERR} Gave up after 3 attempts with syntax errors: " + "; ".join(lint_errs))

    except Exception as e:
        raise SystemExit(f"{_T_ERR} API call failed: {e}")
