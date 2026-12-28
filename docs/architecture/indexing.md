# File Indexing Flow

> Part of the [architecture index](ARCHITECTURE.md). Source: the original `docs/architecture.md`, split by topic.


The indexing system builds and maintains an incremental cache of code embeddings.

![Indexing Flow](../plantuml/LLM_Light_Indexing_Flow.png)

### Hybrid index (default)

Every chunk gets two vectors (#61). `indexer._index_files_hybrid()` first embeds stale chunks with the static model `static-retrieval-mrl-en-v1` (no transformer; about 2 s for this repo), saves the cache and returns, so retrieval works from the first question. A background thread (`_complete_dense_index()`) then adds `all-mpnet-base-v2` vectors a batch at a time (about 380 s cold on a CPU) and sets `state.dense_ready`. One-shot runs pass `dense="skip"` and use only dense vectors already cached. Until the dense pass finishes, retrieval uses the static scores alone; after it, each model's scores are z-scored and averaged (see [rag-pipeline.md](rag-pipeline.md)). `LLM_LIGHT_HYBRID=0` switches to the single auto-tuned model below.

A model that is on the disk is loaded with `local_files_only`, by `executor._load_embedding_model()` and, for the compression model, `compressor.get_compressor()`. Without it the libraries ask huggingface.co about the files at every load: 1 to 4 requests per embedding model and 6 for the compression model. Where the site did not answer (a firewall that drops the packets), the cached static model took 21 s, the dense model failed after about 3 minutes and the compression model was not loaded after 200 s; from the disk they take 0.2, 2 and 5 s. It also keeps the weights the cached vectors were made with. A load that fails that way (half a download) goes to the network. `HF_HOME` and `HF_HUB_CACHE` move the model cache.

### Auto-Tuned Models (`LLM_LIGHT_HYBRID=0`)

| Repo Size | Model | Size | Use Case |
|-----------|-------|------|----------|
| < 50 files | all-MiniLM-L6-v2 | 22 MB | Fast startup |
| 50+ files | all-mpnet-base-v2 | 420 MB | Better depth; nomic-embed-text-v1.5 was picked above 200 files until it stopped loading with transformers 5 (#306) |

### Method-Level Chunking

Instead of whole files, tree-sitter parses the AST and extracts individual methods:

```
chunk_id: filepath::methodName
text: // filepath
      package com.example;
      import java.util.*;
      
      public class Service {
          // ...
      }
      
      public ReturnType methodName(Args) {
          // method body
      }
```

**Benefits:**
- Self-contained: each chunk has full context
- Precise retrieval: fetch only relevant methods
- Deduplication: shared preamble emitted once, comment-stripped and capped at 25 lines (#323)
- Token efficiency: 5-10x reduction vs whole files

### Incremental Indexing

- Only changed files are re-chunked, and only their changed chunks are embedded again (`indexer._entry()`). The dense vector stands for the path and the body, so a new import keeps it. A one-line edit in `llm.py` (67 chunks) took 28 s to reach the index when the whole file was embedded, and takes 1.8 s now, 1.5 s of it the wait below
- The cache is loaded on startup, avoiding redundant work
- The dense pass saves every `DENSE_SAVE_SECS` (30 s). A quit does not wait for it, and it needs minutes on a project of any size, so without this every shorter session began it from nothing
- The file watcher (`SourceHandler`) only notes the changed paths. One daemon thread applies them together (`apply_changes()`) once no event has come for `WATCH_QUIET_SECS` (1.5 s), or `WATCH_MAX_SECS` (10 s) after the first. A branch switch is then one `git ls-files` and one or two writes of the index
- Each path is taken as it is on disk at that point, not by the kind of event. A file has to be in the project's own listing (`skeleton._get_cached_paths()`), so what `.gitignore` excludes stays out of the index; a listed file the index does not have is added, and an indexed one that is no longer listed is removed
- Changes made while the first index pass runs wait for it to finish

<details>
<summary>View PlantUML Source</summary>

```plantuml
@startuml LLM_Light_Indexing_Flow
title LLM Light - File Indexing (hybrid index)

start

:Scan project directory;
:Filter by INDEXABLE_EXTENSIONS;
:Skip directories (.git, build, etc.);

if (HYBRID_RETRIEVAL?\n(default on; LLM_LIGHT_HYBRID=0 turns it off)) then (yes)

  partition "Cache Lookup" {
    :Load manifest.json + index.npz\n(allow_pickle=False);
    :Compare file hashes;
    :Unchanged files: reuse chunks\nand cached vectors;
    :Changed or new files: stale;
  }

  partition "Chunking (stale files)" {
    :Process each file in a thread pool;
    if (tree-sitter?) then (yes)
      :Parse AST;
      :Extract methods;
      :Create chunks with preamble;
    else (no)
      :Whole file chunk;
    endif
  }

  partition "Static pass (blocking, ~2 s)" {
    :static-retrieval-mrl-en-v1\nencodes chunks with no emb_fast;
    :Store emb_fast in chunk_store;
    :Save index.npz + manifest.json;
    :Index ready: retrieval works now\nwith static vectors alone;
  }

  partition "Dense pass (background thread)" {
    if (Chunks still missing dense vectors?) then (yes)
      if (dense mode) then (background)
        :all-mpnet-base-v2 encodes\na batch at a time (~380 s cold);
        :Store emb, save the cache\nevery 30 s and at the end;
      elseif (sync) then
        :Same, but wait for it;
      else (skip: one-shot run)
        :Use only cached dense vectors;
      endif
    else (no)
      :Load the dense model\nfor query encoding only;
    endif
    :Set dense_ready;
  }

else (no: single model)

  partition "Auto-Tune Model" {
    if (Files < 50) then (small)
      :all-MiniLM-L6-v2 (22 MB);
    else (50+)
      :all-mpnet-base-v2 (420 MB);
    endif
  }

  partition "Cache Lookup" {
    :Load manifest.json;
    if (model matches?) then (yes)
      :Compare file hashes;
      if (hash matches) then (hit)
        :Load from index.npz;
      else (miss)
        :Mark for re-indexing;
      endif
    else (changed)
      :Full re-index;
    endif
  }

  partition "Chunking + Embedding" {
    :Chunk stale files (tree-sitter);
    :Add document prefix;
    :Batch encode chunks;
    :Store in chunk_store;
    :Save index.npz + manifest.json;
  }

endif

stop

note right
  Incremental Indexing:
  - Only changed files re-chunked,
    only changed chunks embedded
  - File watcher: one pass 1.5 s
    after the last change
  - Never loads index.pkl
    (deleted if found)
end note

@enduml
```

</details>

---


## Disk cache

Embeddings persist to `.llm_light_cache/index.npz` between runs. Ids and texts are stored as JSON and vectors as float32 arrays. Each distinct chunk header (the path line and the file preamble every chunk of a file repeats) is stored once, with the bodies apart, and the texts are rebuilt exactly on load (`indexer._split_texts`, `_joined_texts`, #343): on this repository the file went from 19.8 to 14.9 MB and its load from 69 to 39 ms. An index written in the older form, with whole texts, still loads. The file is loaded with `allow_pickle=False`: the directory may come from a cloned repo, and the old `index.pkl` ran whatever a repo shipped in it. An old `index.pkl` is deleted, never read. A `manifest.json` tracks per-file MD5 hashes, the embedding model used and the chunk format (`indexer.CHUNK_FORMAT`), so only changed or new files are re-embedded on restart, and a cache written by a version that chunked differently is rebuilt once. Chunk bodies are sliced from the file's UTF-8 bytes, since tree-sitter's offsets count bytes, not characters. Besides one chunk per function or method, each run of top-level code after a file's first symbol (constants, a class header and its attributes, a class without methods) is a chunk named after its first identifier, split at blank lines into pieces of at most 40 lines; a piece needs two non-blank lines, one of them code (#270). A JavaScript or TypeScript `const` bound to an arrow function is a symbol that covers the whole declaration, and `.jsx`, `.mjs` and `.cjs` use the JavaScript grammar. The dense model embeds each chunk's path line and body (`parsing.embed_text`), not the file preamble the chunk text carries: it reads only the start of its input, and a long import block gave every function of a file the same vector (#264). The static model embeds the full chunk text. Command history (prompt_toolkit) is stored here too. The conversation is not: `session.py` saves it for `--continue` under `~/.llm_light_sessions/`, outside the project, so a cloned repo cannot supply one.
