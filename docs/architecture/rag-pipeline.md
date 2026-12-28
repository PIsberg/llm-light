# RAG Pipeline

> Part of the [architecture index](ARCHITECTURE.md). Source: the original `docs/architecture.md`, split by topic.


The Retrieval-Augmented Generation pipeline finds and injects only relevant code into the context.

![RAG Pipeline](../plantuml/LLM_Light_RAG_Pipeline.png)

### Key Optimizations

1. **Hybrid Query Routing** - Keyword signals fused with embedding-based semantic scores against intent prototypes; cost-aware tier gating prevents over-spending on simple queries
2. **Effort-Based Budget** - Low effort = 1.5K tokens, High and max effort = 6K tokens (a provider without the EFFORT capability, such as Gemini or Codex, has no tool loop (agy runs as a custom agent with no tools) and so gets the medium render at low effort: summary plus the top chunk's body, see `_render_effort` in `retrieval.py`). The budget is charged what the render shows: the chunks shown in full (none at low, one at medium, two at high and max: `_detail_count`) their code, every other pick its summary line (#329)
3. **Two-Stage Filtering** - Absolute floor (0.35) + Relative floor (60% of top score)
4. **Deduplication** - Shared preamble emitted once for multi-method results, comment-stripped and cut at `PREAMBLE_MAX_LINES` (25) lines or `PREAMBLE_MAX_CHARS` (1,200) characters with a note of what was left out (`_compact_header` in `retrieval.py`, #323); selection charges a new file that capped size
4a. **Test-file exclusion** - In the hybrid path, chunks under a test directory are never selected for a question that does not mention tests (`_exclude_test_chunks` in `retrieval.py`). The relevance floors skip them too once the dense scores exist (`_sendable_chunks`), or a question only a test file resembles gets unrelated code (#315). Measured in docs/BENCHMARKS.md.
4b. **Working-tree boost** - In the hybrid path, chunks in files git reports as modified, staged or untracked get `WORKTREE_BOOST` (1.0) fused z-score units, after the test-file exclusion, so an excluded test chunk stays excluded (`_boost_modified_chunks` in `retrieval.py`; the git file list is cached for 5 s). Measured in docs/BENCHMARKS.md.
4c. **No call-graph expansion.** Retrieval sends only the chunks it selected. An opt-in expansion that added the best hit's callers and callees was removed (#86): it never sent an answering file retrieval had missed, and in a live answer-quality run it won 2 and lost 2 of 8 how-is-X-used questions for 92% more context. The model can ask for callers and callees with the `fetch_chunk` tool.
4d. **Attached files are not retrieved again** - A file attached with `@path` goes with the question whole, so `retrieve(exclude_files=...)` drops its chunks after selection (`_without_files` in `retrieval.py`, #324). They are dropped, not replaced: on six `@file` questions about this repository, letting other files take the freed slots added 15% more context, mostly the same few loosely related files. A greeting, thanks or meta request (`llm._is_meta`) retrieves nothing.
5. **Code Block Stripping** - Edit blocks removed from history to prevent bloat
6. **LLMLingua-2 Compression** *(on by default, no-op if `llmlingua` not installed)* - Post-retrieval token pruning of the retrieved-context block (see below)

### Effort Levels

| Effort | Model | Router Max Tokens | Sent Max Tokens | Retrieval Budget |
|--------|-------|-------------------|-----------------|------------------|
| low | Haiku 5.5 | 2,048 | 8,000 | 1,500 |
| medium | Sonnet 5.5 | 4,096 | 16,000 | 3,000 |
| high | Sonnet 5.5 | 8,192 | 32,000 | 6,000 |
| max | Opus 5.5, Fable 5.1 or Sonnet 5.5, asked | 16,000 | 64,000 | 6,000 |

The 5.5 models always think adaptively. The tier's effort is sent in an effort-only system message before the question, while the top-level `output_config.effort` stays at `BASE_EFFORT` so the cache survives effort changes (see [routing.md](routing.md)). A thinking budget is rejected with a 400. Because thinking tokens count against `max_tokens`, `_apply_effort()` raises the cap to the "Sent" column. The router's own figure is still what the cost gate below estimates with. In OAuth mode only the model is passed to the CLI.

