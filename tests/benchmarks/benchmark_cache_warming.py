#!/usr/bin/env python3
"""
Cache warming cost: what the startup warm and the idle heartbeat spend.

Runs the real warm_cache() and heartbeat() against a fake API client and a
fake clock. The fake client keeps a prompt cache per model for the prefix
(tools, system prompt and skeleton, measured from this repo at 4 characters
per token, 1-hour TTL, refreshed by every read) and prices each request with
MODEL_PRICES: a read when the model's entry is alive, a 1-hour write when it
is not. Turns are modelled as one prefix read or write on their model, so a
warm that a turn never reads shows up as extra cost, and an entry the heartbeat
let expire shows up as a turn that writes again.

Scenario per row: start the session (startup warm), ask one question on the
opening model at minute 1, let the file watcher rebuild the skeleton
--changes times (a file added, deleted or renamed; each is a new prefix), stay
idle for --idle hours with the heartbeat running, then ask a second question on
the same model (or, with --no-return, never ask it: a forgotten terminal).
--turns asks more questions after that, a minute apart. What a turn sends comes from
llm.plan_skeleton(): the conversation's own skeleton, and the note on what changed
since, priced as new input on each turn (#364). Rows:

  routed, opens on <model>   ROUTE_ONCE session, first question routes there
  pinned <model>             --model pins it; no routing

Only the prefix is priced: retrieved chunks and output are the same under every
warming policy, so they cancel out of the comparison. --history adds a conversation
of that many tokens, cached for 5 minutes after the prefix: a changed prefix writes it
again. This is a cost model of the warming policy, not a live measurement.

    python tests/benchmarks/benchmark_cache_warming.py
    python tests/benchmarks/benchmark_cache_warming.py --idle 8
    python tests/benchmarks/benchmark_cache_warming.py --idle 0 --changes 3
    python tests/benchmarks/benchmark_cache_warming.py --idle 0 --changes 1 --history 5000 --turns 6
    python tests/benchmarks/benchmark_cache_warming.py --idle 60 --no-return

Not collected by pytest. Run from the repo root. No API key, no network.
"""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# The mock key selects API-key mode with a client that sends nothing.
os.environ["ANTHROPIC_API_KEY"] = "sk-ant-test-mock-key"

import llm_light.state as state  # noqa: E402
from llm_light import config, llm, main  # noqa: E402
from llm_light.providers import claude  # noqa: E402

TTL = 3600
START = 1_000_000.0


def prefix_tokens():
    """Skeleton + tools + system prompt, at 4 characters per token."""
    from llm_light import tools
    from llm_light.skeleton import build_skeleton
    chars = len(build_skeleton()) + len(json.dumps(tools.TOOLS)) + len(config.SYSTEM_PROMPT)
    return chars // 4


class Clock:
    """time.time() and state.stop_event in one: wait() advances the clock."""

    def __init__(self):
        self.now = START
        self.end = START

    def time(self):
        return self.now

    def wait(self, timeout=None):
        self.now += timeout
        return self.is_set()

    def is_set(self):
        return self.now >= self.end


class FakeCache:
    """A per-model 1-hour prompt cache for the prefix, priced per request."""

    def __init__(self, clock, prefix, history=0):
        self.clock, self.prefix, self.history = clock, prefix, history
        self.history_used = {}    # (model, skeleton) -> time the history entry was last used
        self.used = {}            # model -> time of the last read or write
        self.cost = {"warm": 0.0, "turn": 0.0}
        self.calls = {"warm": 0, "turn": 0}

    def use(self, model, kind, skeleton, note=""):
        p = config.MODEL_PRICES[model]
        key = (model, skeleton)   # a changed skeleton is a new prefix
        alive = key in self.used and self.clock.now - self.used[key] < TTL
        rate = p["read"] if alive else p["write_1h"]
        self.cost[kind] += self.prefix * rate / 1e6
        self.calls[kind] += 1
        self.used[key] = self.clock.now
        if kind == "turn":
            self.cost[kind] += len(note) / 4 * p["input"] / 1e6
            if self.calls["turn"] > 1:        # the first question has no history
                last = self.history_used.get(key)
                rate = p["read"] if last is not None and self.clock.now - last < 300 else p["write"]
                self.cost[kind] += self.history * rate / 1e6
            self.history_used[key] = self.clock.now

    def create(self, **kwargs):           # client.messages.create, for warms
        self.use(kwargs["model"], "warm", kwargs["system"][1]["text"])
        return SimpleNamespace(usage=SimpleNamespace(
            input_tokens=0, output_tokens=0, cache_creation_input_tokens=0,
            cache_read_input_tokens=0, cache_creation={}))


def sent_skeleton():
    """(skeleton, note) the next turn sends, as chat() decides it. A commit from before
    #364 has no plan_skeleton() and sends the current one."""
    if not hasattr(llm, "plan_skeleton"):
        return state.skeleton_context, ""
    skeleton, note = llm.plan_skeleton()
    llm._keep_skeleton(skeleton)
    return skeleton, note


def run(opener, pinned, idle_hours, prefix, changes=0, turns=2, history=0):
    clock = Clock()
    cache = FakeCache(clock, prefix, history)
    client = SimpleNamespace(messages=SimpleNamespace(create=cache.create))
    saved = (state.stop_event, state.last_interaction, state.session_model, state.pinned_model,
             state.skeleton_context)
    saved_history, saved_paths = list(state.conversation_history), getattr(state, "_skeleton_paths", frozenset())
    body = "x" * (prefix * 4)     # as long as the real one: a note is weighed against it
    versions = iter(range(1, changes + 1))

    def new_file():
        i = next(versions)
        state._skeleton_paths = getattr(state, "_skeleton_paths", frozenset()) | {f"llm_light/new_module_{i}.py"}
        return f"{body} v{i}"

    try:
        state.conversation_history[:] = []
        state.frozen_skeleton = None
        llm._apply_skeleton(f"{body} v0")
        state.stop_event = clock
        state.session_model, state.pinned_model = None, pinned
        with patch("time.time", clock.time), \
             patch.object(claude, "client", client), \
             patch.object(claude, "_accumulate_usage", lambda *a, **k: None), \
             patch.object(claude, "calculate_cost", lambda *a, **k: 0.0), \
             patch("llm_light.config.ROUTE_ONCE", True), \
             patch.object(llm, "_refresh_tree_only", new_file):
            state.last_interaction = clock.now
            llm.warm_cache(quiet=True)                    # startup, as full_refresh()
            for turn in range(turns):
                clock.now += 60
                model = pinned or opener
                if not pinned:
                    state.session_model = model           # what _finalize_route() pins
                cache.use(model, "turn", *sent_skeleton())
                state.last_interaction = clock.now
                state.conversation_history[:] = [{"role": "user", "content": "x" * max(1, history * 4)}]
                if turn == 0:
                    for _ in range(changes):              # the file watcher, between questions
                        clock.now += 5
                        llm.refresh_skeleton_only()
                    clock.end = clock.now + idle_hours * 3600
                    main.heartbeat()
    finally:
        (state.stop_event, state.last_interaction, state.session_model, state.pinned_model,
         state.skeleton_context) = saved
        state.conversation_history[:] = saved_history
        state._skeleton_paths, state.frozen_skeleton = saved_paths, None
    return cache


def main_():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--idle", type=float, default=1.0, help="idle hours between the two questions (default 1)")
    ap.add_argument("--changes", type=int, default=0,
                    help="skeleton changes (files added, deleted or renamed) between the questions (default 0)")
    ap.add_argument("--no-return", action="store_true",
                    help="no second question: the session is left open and idle")
    ap.add_argument("--turns", type=int, default=2, help="questions in the session (default 2)")
    ap.add_argument("--history", type=int, default=0,
                    help="conversation tokens cached after the prefix (default 0: prefix only)")
    args = ap.parse_args()
    turns = 1 if args.no_return else args.turns
    prefix = prefix_tokens()
    after = "after one question, never returning" if args.no_return else "between two questions"
    print(f"prefix {prefix:,} tokens; idle {args.idle:g} h and {args.changes} skeleton changes {after}; "
          f"heartbeat every {config.HEARTBEAT_SECS} s, warm after {config.CACHE_TTL_SECS} s")
    print(f"  {'session':28} {'warms':>6} {'warm $':>9} {'turn $':>9} {'total $':>9}")
    rows = [(f"routed, opens on {m.split('-')[1]}", m, None)
            for m in (config.MODEL_HAIKU, config.MODEL_SONNET, config.MODEL_OPUS)]
    rows += [(f"pinned {m.split('-')[1]}", None, m) for m in (config.MODEL_HAIKU, config.MODEL_OPUS)]
    for label, opener, pinned in rows:
        c = run(opener, pinned, args.idle, prefix, args.changes, turns, args.history)
        total = c.cost["warm"] + c.cost["turn"]
        print(f"  {label:28} {c.calls['warm']:>6} {c.cost['warm']:>9.4f} {c.cost['turn']:>9.4f} {total:>9.4f}")


if __name__ == "__main__":
    main_()
