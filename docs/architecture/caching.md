# Three-Tier Caching Strategy

> Part of the [architecture index](ARCHITECTURE.md). Source: the original `docs/architecture.md`, split by topic.


Prompt caching is a Claude capability. Gemini and Codex have none: they get the same skeleton and chunks as text on standard input, `warm_cache()` does nothing for them, and both apply their own server-side prefix caching, which llm_light does not control; their turn stats show the cached tokens they report (agy's `cache_read_tokens`, codex's `cached_input_tokens`), with no dollar figure. The rest of this page is about Claude.

LLM Light uses Anthropic's ephemeral caching with three strategic breakpoints to minimize costs.

![Caching Diagram](../plantuml/LLM_Light_Caching_Diagram.png)

### Cache Breakpoints

| Breakpoint | Location | Stable Across | Savings |
|------------|----------|---------------|---------|
| 1 | End of skeleton | Entire session | 90% off skeleton re-reads |
| 2 | End of history | All but newest turn | 90% off conversation history |
| 3 | End of chunks | Tool rounds and lint retries of the same turn | 90% off retrieved context on each extra round |

### On the subscription

An OAuth turn goes through the `claude` CLI, which sets its own breakpoints, so the table above is API-key mode. What llm_light controls there is what the prompt holds. Flattened by `transcript()`, the history is one text block, and no cache boundary falls inside a block, so every turn wrote all of it again. The files the agent read were gone too, since each turn is a new process and the history keeps only the replies.

So turns continue one CLI session (`claude._session_to_resume`): the first turn sends the whole prompt, and later ones `--resume` it with only the new message and `--system-prompt-snapshot off`, without which the CLI resends the first turn's system prompt and a rebuilt skeleton never arrives. Measured live: 25% lower cost per session, 42% fewer cache writes, 63% more cache reads (`docs/BENCHMARKS.md`, section 2h). A pause within the CLI's 1-hour cache entry costs nothing: a resumed turn after 6.5 minutes read 54,154 tokens and wrote 19. Past it a resume writes the whole session again, so a turn more than `CACHE_TTL_SECS` (55 minutes) after the last one starts over instead, on the history llm_light keeps: after 65 minutes a one-word resumed turn wrote 51,583 tokens and cost $0.2066, and on the whole prompt 4,680 and $0.0188. The agent then reads again what it needs.

What makes this safe:

- **The session ends whenever the conversation stops matching it.** `state.cli_session` is set to `None` by `/clear`, `/compact`, `/rewind`, `/undo`, `/resume`, history compression, and a failed or interrupted turn, and a turn on another model or after the cache entry expires starts over. The next turn sends the history as llm_light keeps it. Compression ending it is also what bounds its growth, since the session keeps every file it read.
- **A resumed turn names the files that changed since the last one** (`claude._changed_files_note`, `git_manager.changed_since`). The session remembers what it read, and the CLI says nothing on a `-p` resume. `turn_done()` takes the snapshot after the turn's own edits and commits, so those are not reported. Outside a git repository nothing can tell, so nothing resumes.
- **A resume that fails before showing or doing anything** runs the turn on the whole prompt and stops resuming for the run. One that fails later is not repeated, since it may have edited files.
- **The kept home** (`state.cli_home`) holds the CLI's transcripts for the run. The credentials copy is removed after every call, and the directory at exit. Hidden calls such as the history summary keep their own home and stay out of the session.

`total_cost_usd` is the whole session's on a resume, so `_remember_session` charges a turn the difference. `usage` is per run.

### What the skeleton holds

`skeleton.build_skeleton()` renders the compressed directory tree, then the `.md` files `skeleton._in_prompt()` lets in: `CLAUDE.md` and `AGENTS.md` in full, other docs compacted to about 1,200 characters when long and structured.

Which docs depends on the provider. One whose agent can open files (Claude, the `AGENT` capability) gets only `CLAUDE.md` and `AGENTS.md` at any depth and the root `README`; the tree lists the rest, and the model opens what it needs. Most excerpts are little more than headings and every turn pays for them: on this repo the skeleton goes from 15,952 to 3,564 tokens. Gemini and Codex have no tool to open a file, so they keep every excerpt: without them they lost 7 of 10 doc questions. With `LLM_LIGHT_DOC_EXCERPTS=<n>` they get the instruction files and the root `README` in the skeleton, and the n excerpts closest to the question with it (`skeleton.doc_excerpts()`: shared words, BM25, no model; #180). That is off by default until a live run has compared the answers. The excerpts then differ per question, so the provider's own prefix cache covers less of the prompt. The measurements are in `docs/BENCHMARKS.md` section 2f (#142). Editing a doc that is left out does not change the prompt, so it costs no cache write.

In a git work tree only the `.md` files `git ls-files` lists go in (`skeleton._tracked_md()`, the index included, so a staged file counts); outside one, all of them. An untracked draft is left out because every turn reads the skeleton and every 1-hour cache write pays twice for it: on this repo two local drafts were 699 of 16,448 skeleton tokens. The tree still names the file, so the model can ask to read it. The file watcher applies the same rule (`_refresh_single_md`), and a file staged later comes in at the next full rebuild.

### When the project changes during a conversation

The skeleton comes before the messages in the prefix, so sending a new one writes its 1-hour entry again (2x input) and the whole history's (1.25x); on a subscription it is the resumed CLI session that is written again. So `chat()` keeps sending the skeleton the conversation started with (`state.frozen_skeleton`), and `llm.plan_skeleton()` puts what changed since in front of the question: files added and removed, and the changed lines of a doc the skeleton quotes (`skeleton.changes_since`). The history does not keep the note, so each turn carries all changes since that skeleton was written (#364).

A turn takes the current skeleton instead when nothing is lost by it: the first turn, after `/clear`, an entry past its hour (`CACHE_LIFETIME_SECS` since the last turn or warm), a provider without the `CACHING` capability, or a note longer than a quarter of what the rewrite would write. `warm_cache()` warms the kept one, and `/context` shows both.

The file watcher's rebuild goes into `state.skeleton_context`, `state.skeleton_parts` and `state._skeleton_tree`. None of them may be in `llm_light._SYNC_TARGETS`: the package's copy is older than the watcher's, and until #364 it was copied back before every turn, so a file added during a session never reached the model.

### Effort and model changes

- **Effort.** A top-level `output_config.effort` change invalidates the history cache, and on some models the skeleton cache too. Requests therefore always send `BASE_EFFORT` at the top level, and the routed effort goes in an effort-only system message after the history breakpoint (`_apply_effort()`, see [routing.md](routing.md)). `warm_cache()` (it calls `ClaudeProvider.warm()` in `providers/claude.py`) sends the same top-level effort, or it would warm an entry no turn reads.
- **Model.** The cache is scoped per model; nothing written on Sonnet is read by Haiku or Opus. `warm_cache()` warms the model the next turn reads: the `--model` or `/model` pin, else `state.session_model`. With neither (before the first routed turn, or with `LLM_LIGHT_ROUTE_ONCE=0`) it sends nothing, because a guess is a 1-hour write that a turn on another model never reads; the first turn writes its own entry. By default the first turn's model is kept for the session (`ROUTE_ONCE`), so a session writes one model's cache only. `LLM_LIGHT_ROUTE_ONCE=0` routes the model per turn. Keeping a session on its strongest model instead cost more in `tests/benchmarks/benchmark_session_cache.py` than the cache writes it saves.

### Pricing (USD per 1M tokens)

Every call is priced at the model that ran it (`MODEL_PRICES` in `config.py`, list prices checked 2026-10-24). The skeleton block uses the 1-hour cache TTL in a session, so its writes cost the 1 h rate. A `-p` or one-shot run uses the 5-minute TTL instead (`_build_system_blocks(skeleton, ttl=None)`, #367): it is one turn, so its tool rounds and retries follow within seconds, and a cold run writes the skeleton at 1.25x input instead of 2x. The exception is a script that asks again every 5 to 60 minutes, which now writes the entry each time instead of reading it. `-c -p` continues a conversation and keeps the hour. In OAuth mode the cost the Claude CLI reports for the turn is used as is.

| Model | Input | Cache write (5 m) | Cache write (1 h) | Cache read | Output |
|-------|-------|-------------------|-------------------|------------|--------|
| Haiku 5.5 | $0.10 | $0.125 | $0.20 | $0.01 | $0.50 |
| Sonnet 5.5 | $2.00 | $2.50 | $4.00 | $0.10 | $10.00 |
| Opus 5.5 | $4.00 | $5.00 | $8.00 | $0.20 | $20.00 |
| Fable 5.1 | $10.00 | $12.50 | $20.00 | $0.25 | $50.00 |

<details>
<summary>View PlantUML Source</summary>

```plantuml
@startuml LLM_Light_Caching_Diagram
title LLM Light - Three-Tier Prompt Caching Strategy

skinparam backgroundColor #FEFEFE

rectangle "1. SYSTEM PROMPT" as SystemPrompt
rectangle "2. SKELETON (cached)" as Skeleton
rectangle "3. HISTORY (cached)" as History
rectangle "4. CHUNKS (cached)" as Chunks
rectangle "5. QUERY" as Query

SystemPrompt --> Skeleton
Skeleton --> History
History --> Chunks
Chunks --> Query

note right of Skeleton
  Breakpoint 1: ephemeral cache
  Stable across entire session
end note

note right of History
  Breakpoint 2: cache_control
  Stable for all but newest turn
end note

note right of Chunks
  Breakpoint 3: cache_control
  Read by tool rounds and lint
  retries within the same turn
end note

rectangle "Full: $2.00 (Sonnet 5.5)" as FullPrice
rectangle "Cache Read: $0.10" as CacheRead

FullPrice ..> SystemPrompt
FullPrice ..> Query
CacheRead ..> Skeleton
CacheRead ..> History
CacheRead ..> Chunks

@enduml
```

</details>

---

