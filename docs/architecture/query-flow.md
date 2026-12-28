# Query Processing Sequence

> Part of the [architecture index](ARCHITECTURE.md). Source: the original `docs/architecture.md`, split by topic.


This sequence diagram illustrates the complete flow from user query to response, including background processes.

![Sequence Diagram](../plantuml/LLM_Light_Sequence_Diagram.png)

### Key Phases

1. **Session Initialization** - Build skeleton, index files, warm the cache when the model is already known (`--model`, `/model`, or a session model restored by `--continue`)
2. **Query Routing** - Weighted scoring of intent, complexity, and context to select the most efficient model.
3. **Chunk Retrieval** - Find relevant code via embedding similarity
4. **Context Assembly** - Build message with cache breakpoints
5. **API Call** - Stream response from Claude. `ui.ResponseView` renders the turn: a spinner with elapsed time until text arrives, then the reply as markdown. A block is printed once it is finished (a blank line outside a code fence, or a closed fence); only the block still arriving is redrawn, cropped to the screen height, so a reply taller than the terminal leaves no duplicated frames. Tool calls print on their own line. File-edit blocks (```` ```lang:path ````) are shown as one line (`✎ edit to path`), since the diff after the turn shows the change. With stdout redirected, the reply is written as plain text and all progress goes to stderr.
6. **Response Processing** - Parse edits, lint, apply changes

### Background Processes

- **Heartbeat Daemon** - Wakes every 30 seconds and warms the cache once `CACHE_TTL_SECS` (55 minutes) have passed since the last turn or warm, so one cache read per idle hour keeps the 1-hour skeleton entry alive. It stops after `MAX_IDLE_WARMS` (20) warms with no turn, at the `/budget` cap, and once the entry has expired (`CACHE_LIFETIME_SECS`, the machine slept), when a warm would be a full 1-hour write (#319)
- **File Watcher** - Re-indexes changed files automatically and rebuilds the skeleton when a file is added, deleted or renamed or a `.md` file changes. It sends no cache warm, and a conversation in progress keeps the skeleton it started with and names the change in its next question (`llm.plan_skeleton`, see [caching.md](caching.md#when-the-project-changes-during-a-conversation))

### Interactive Commands

| Command | Description |
|---------|-------------|
| `/clear` | Reset conversation history and the session model, so the next question routes it again; the saved conversation is moved aside for `/resume` (`session.clear()`) |
| `/resume` | Pick one of this project's saved conversations and continue it (`session.conversations()`, `session.resume()`); the one left becomes an earlier conversation |
| `/compact` | Replace the conversation with a summary of it (`llm.compact_history()`; Haiku, through the CLI in OAuth mode) |
| `/cost` | Show session spend and global lifetime savings |
| `/why` | Explain the last query's routing and retrieval |
| `/run <cmd>` | Run shell command and feed output to Claude |
| `/loop <n or interval> <question>` | Repeat a question, up to `LOOP_MAX` turns |
| `/allow [prefix]`, `/disallow <prefix>` | Change which commands the agent may run |
| `/rewind` | Go back to before an earlier turn of this run: picks the turn from a menu, truncates the conversation to before it and resets the files to the commit HEAD was at then (`git reset --keep`, with what you had staged staged again). Refuses, changing nothing, if a commit since is not a `Claude:` one or a file it would reset has local edits. Edits written into files with your own uncommitted changes are taken out of them; what an interrupted agent turn left behind is not. Compaction and `/clear` drop the earlier turns from the menu |
| `/<name> [args]` | Your own command: `~/.llm_light/commands/<name>.md` (or `$LLM_LIGHT_COMMANDS_DIR`). Its body is sent as the question, with `$ARGUMENTS` replaced by what you type after the name (without the placeholder, that text goes after the body). An optional `---` frontmatter `description:` shows in `/help` and the `/` menu. Names are lowercase letters, digits, `-` and `_`; a built-in name wins. A repository's own `.llm_light/commands/` is not read: it would be prompt text a cloned repo controls |
| `/undo` | Take back Claude's last edit: its `Claude:` commit, and what it wrote without committing (into a file that already held your uncommitted changes, an ignored file, or outside a git repository; this run only). Keeps your own work; refuses if the last commit is yours or the files changed since |
| `/help` | Display help menu |
| `exit` / `quit` | Quit the application |

<details>
<summary>View PlantUML Source</summary>

```plantuml
@startuml LLM_Light_Sequence_Diagram
title LLM Light - Query Processing Sequence

actor User
participant "main.py\n(Entry)" as Main
participant "llm.py\n(LLM Client)" as LLM
participant "retrieval.py\n(RAG)" as Retrieval
participant "state.py\n(Chunk Store)" as ChunkStore
participant "skeleton.py\n(Skeleton)" as Skeleton
participant "Anthropic API" as API
participant "editor.py\n(Editor)" as Editor
participant "linter.py\n(Linter)" as Linter

== Session Initialization ==
User -> Main : Start application
Main -> Skeleton : build_skeleton()
Skeleton --> Main : directory tree + .md files
Main -> LLM : warm_cache()
note right : only when the model is known\n(pinned, or restored on resume);\nelse the first turn writes it
LLM -> API : max_tokens=0 request with skeleton
API --> LLM : cache skeleton (1 h TTL)
Main -> Main : Start heartbeat daemon
Main -> Main : Start file watcher

== Query Processing ==
User -> Main : Enter query
Main -> LLM : chat(query)

activate LLM
LLM -> LLM : route_query()
note right : Classifies effort level\n(low/medium/high/max)\nSelects model & budget
LLM -> LLM : _finalize_route()
note right : Budget cap, top-tier prompt\n(Opus / Fable / Sonnet),\nsession model (ROUTE_ONCE)

LLM -> Retrieval : retrieve(query, budget)
activate Retrieval
Retrieval -> ChunkStore : Get all embeddings
ChunkStore --> Retrieval : embedding matrix
Retrieval -> Retrieval : Encode query
Retrieval -> Retrieval : Matrix multiplication\nscores = embs @ q_emb
Retrieval -> Retrieval : Filter by MIN_SCORE\nand relative floor
Retrieval --> LLM : ranked chunks
deactivate Retrieval

LLM -> LLM : _maybe_compress_history()
LLM -> Skeleton : Get cached skeleton
Skeleton --> LLM : skeleton_context

LLM -> API : messages.create()\n- system (skeleton cached)\n- history (last turn cached)\n- chunks (read by tool rounds)\n- new query
activate API
API --> LLM : Stream response\n(thinking + text)
deactivate API

LLM -> Editor : parse_edit_blocks(reply)
activate Editor
alt Has edits
  Editor --> LLM : list of edits
  LLM -> Linter : _lint_content()
  activate Linter
  alt Has errors
    Linter --> LLM : lint errors
    LLM -> API : Request correction (retry)
    API --> LLM : corrected code
  else No errors
    Linter --> LLM : OK
    LLM -> Editor : apply_edits()
    Editor -> User : Show diffs
    User --> Editor : Confirm y/n
    Editor --> Editor : Write files
    Editor --> LLM : Auto-commit if git
  end
  deactivate Linter
else No edits
  Editor --> LLM : empty list
  LLM -> User : Display answer
end
deactivate Editor

LLM -> LLM : Update conversation_history\n(strip edit blocks)
LLM -> LLM : Update session_tokens & cost
LLM -> LLM : Persist global_stats to HOME
LLM --> Main : Response complete
deactivate LLM

== Background Processes ==
note over Main : Heartbeat daemon (wakes every 30s)
loop Every HEARTBEAT_SECS
  Main -> Main : Time since last turn or warm
  alt > CACHE_TTL_SECS (55 min), < 1 h, fewer than MAX_IDLE_WARMS since the last turn, under /budget
    Main -> API : warm_cache()
    note right : One cache read resets the\n1 h TTL; the next turn avoids\na fresh 1 h write
  end
end

note over Main : File watcher (Watchdog)
loop 1.5 s after the last file change: apply_changes()
  opt .md files changed
    Main -> Skeleton : refresh_md_files()
    note right : no warm: the next turn\nwrites the new entry
  end
  opt a file added, deleted or moved
    Main -> Skeleton : refresh_skeleton_only()
    Skeleton -> Skeleton : List the files, rebuild the tree
  end
  opt source files changed
    Main -> Main : reindex_file() for each, one save
    note right : Re-chunk with tree-sitter\nEmbed the changed chunks
  end
end

@enduml
```

</details>

---


## Confirmation prompts

Every yes/no question (applying edits, committing the CLI agent's edits, `/undo`, token setup) goes through `ui.choose()`. It draws an inline prompt_toolkit menu under the diff and falls back to typed input without a console. "Don't ask again" sets `state.auto_approve_edits` (SEARCH/REPLACE writes) or `state.auto_commit_agent_edits` (agent commits), never both. `choose()` discards type-ahead before drawing and only numbers pick at once, so keys typed during a turn cannot answer it. Paths in diff titles are markup-escaped, because they come from the model.
