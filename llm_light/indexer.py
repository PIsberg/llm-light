import os
import io
import json
import threading
import time
import concurrent.futures
from pathlib import Path
from watchdog.events import FileSystemEventHandler

import llm_light.config as config
from llm_light.config import (
    CACHE_DIR, CACHE_INDEX, CACHE_MANIFEST, INDEXABLE_EXTENSIONS, _DOC_PREFIX
)
from llm_light.ui import _T_RAG, _T_CACHE, _T_ERR, _ANSI_GREEN, _ANSI_YELLOW, _ANSI_BOLD, _ANSI_RESET, _ANSI_CYAN, notify
import llm_light.state as state

from llm_light.skeleton import _file_hash, _file_hash_parallel, _get_cached_paths, _stat_tuple, _visible_key
from llm_light.parsing import chunk_file, embed_text
from llm_light.executor import (
    auto_tune, start_embedder_background_load, set_top_k, _load_embedding_model,
)

def _is_skipped(p):
    from llm_light.skeleton import _is_skipped
    return _is_skipped(p)


def _project_path(src) -> str:
    """The key the index uses for a file: project-relative, no './' prefix.

    Watchdog reports './a.py' (with a backslash on Windows) while the index keys
    files as 'a.py'; with the raw path a re-index added a second copy of the
    file's chunks instead of replacing the old ones.
    """
    s = str(src)
    if os.path.isabs(s):
        try:
            return str(Path(s).relative_to(Path.cwd()))
        except ValueError:
            return s
    # Only the prefix goes: the separators must stay as the caller wrote them.
    while s.startswith(("./", ".\\")):
        s = s[2:]
    return s

# Bumped when chunking changes what a chunk's text is, so an unchanged file
# cached by an older version is chunked again. 2: chunk bodies sliced by byte
# offset (#262); before that, a non-ASCII character shifted every chunk after it.
# 3: vectors embed the path and body, not the file preamble (#264).
# 4: top-level code between symbols and bound arrow functions are chunks (#270).
CHUNK_FORMAT = 4


def _load_cache(source_files: list, embed_model: str, file_hashes: dict, quiet=False) -> tuple:
    try:
        manifest      = json.loads(CACHE_MANIFEST.read_text(encoding="utf-8"))
        if manifest.get("chunk_format") != CHUNK_FORMAT:
            if not quiet:
                print(f"{_T_CACHE} Miss (chunk format changed); re-indexing everything.")
            return {}, list(source_files)
        cached_model  = manifest.get("embed_model")
        old_hashes    = manifest["files"]
        cached_index  = _decode_index(CACHE_INDEX.read_bytes())
        
        # Check if model changed - if so, all files are stale
        # If embed_model is None/empty, use cached model (first startup with existing cache)
        if embed_model and cached_model and cached_model != embed_model:
            if (CACHE_MANIFEST.exists() or CACHE_INDEX.exists()) and not quiet:
                print(f"{_T_CACHE} Miss (embed model changed); re-indexing everything.")
            return {}, list(source_files)
    except Exception as exc:
        if (CACHE_MANIFEST.exists() or CACHE_INDEX.exists()) and not quiet:
            print(f"{_T_CACHE} Miss ({exc}); re-indexing everything.")
        return {}, list(source_files)

    cached_store: dict = {}
    stale: list        = []
    for f in source_files:
        key    = str(f)
        f_hash = file_hashes.get(key) or _file_hash(f)
        if f_hash == old_hashes.get(key):
            prefix = key + "::"
            for cid, val in cached_index.items():
                if cid == key or cid.startswith(prefix):
                    cached_store[cid] = val
        else:
            stale.append(f)

    hit  = len(source_files) - len(stale)
    miss = len(stale)
    if not quiet:
        print(f"{_T_CACHE} {_ANSI_GREEN}{hit}{_ANSI_RESET} files hit, "
              f"{_ANSI_YELLOW}{miss}{_ANSI_RESET} stale/new.")
    return cached_store, stale


_LEGACY_INDEX = CACHE_DIR / "index.pkl"
_VECTOR_FIELDS = ("emb", "emb_fast")


def _encode_index(store: dict) -> bytes:
    """The chunk store as .npz bytes: ids and texts as JSON, each vector kind
    as one float32 matrix plus the rows that have it.

    Not a pickle: the cache lives in the project directory, and a cloned repo
    could ship its own. Unpickling it ran whatever code it contained.
    """
    import numpy as np
    ids = list(store)
    meta = json.dumps(_split_texts(ids, store)).encode("utf-8")
    arrays = {"meta": np.frombuffer(meta, dtype=np.uint8)}
    for field in _VECTOR_FIELDS:
        rows = [n for n, cid in enumerate(ids) if store[cid].get(field) is not None]
        if rows:
            arrays[field] = np.stack([np.asarray(store[ids[n]][field], dtype=np.float32) for n in rows])
            arrays[f"{field}_rows"] = np.array(rows, dtype=np.int64)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


_HEADER_SEP = "\n    // ...\n"   # parsing's mark between a chunk's header and its body


def _split_texts(ids, store) -> dict:
    """The chunk texts for the index, each distinct header (path line and file preamble)
    stored once (#343). Every chunk of a file repeats its header: 68% of the chunk text
    on this repository, 86% on one of 20,000 chunks."""
    heads, head_of, bodies, seen = [], [], [], {}
    for cid in ids:
        text = store[cid]["text"]
        head, sep, body = text.partition(_HEADER_SEP)
        if not sep:
            head_of.append(-1)
            bodies.append(text)
            continue
        if head not in seen:
            seen[head] = len(heads)
            heads.append(head)
        head_of.append(seen[head])
        bodies.append(body)
    return {"ids": ids, "heads": heads, "head_of": head_of, "bodies": bodies}


def _joined_texts(meta: dict) -> list:
    """The chunk texts back from _split_texts' form, or from the older one with "texts"."""
    if "texts" in meta:
        return meta["texts"]
    heads = meta["heads"]
    return [body if n < 0 else heads[n] + _HEADER_SEP + body
            for n, body in zip(meta["head_of"], meta["bodies"])]


def _decode_index(data: bytes) -> dict:
    """Inverse of _encode_index. allow_pickle=False: object arrays raise."""
    import numpy as np
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        meta = json.loads(z["meta"].tobytes().decode("utf-8"))
        ids = meta["ids"]
        store = {cid: {"text": text} for cid, text in zip(ids, _joined_texts(meta))}
        for field in _VECTOR_FIELDS:
            if field in z.files:
                for row, vec in zip(z[f"{field}_rows"], z[field]):
                    store[ids[int(row)]][field] = vec
    return store


def _atomic_write(path: Path, data) -> None:
    """Write bytes/str to a sibling temp file then os.replace() into place.

    os.replace is atomic on POSIX and Windows, so a crash mid-write leaves the
    previous cache intact instead of a truncated/corrupt file.
    """
    import os
    tmp = path.with_name(path.name + ".tmp")
    if isinstance(data, bytes):
        tmp.write_bytes(data)
    else:
        tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, path)


def _save_cache(embed_model: str) -> None:
    # cache_io_lock serializes concurrent writers (the watcher and the dense pass);
    # combined with _atomic_write the on-disk cache can never be left partial.
    with state.cache_io_lock:
        try:
            config.ensure_cache_dir(CACHE_DIR)
            manifest = {
                "chunk_format": CHUNK_FORMAT,
                "embed_model": embed_model,
                "fast_model": config.FAST_EMBED_MODEL if config.HYBRID_RETRIEVAL else None,
                "files": dict(state._file_hashes),
                "file_stats": dict(state._file_stats),
            }
            with state.lock:
                store_snapshot = dict(state.chunk_store)
            _atomic_write(CACHE_INDEX, _encode_index(store_snapshot))
            _LEGACY_INDEX.unlink(missing_ok=True)  # never read: see _decode_index
            _atomic_write(CACHE_MANIFEST, json.dumps(manifest))
        except Exception as e:
            if threading.current_thread() is threading.main_thread():  # a one-shot run has no toolbar
                print(f"[Cache] Failed to save: {e}")
            else:
                notify(f"could not save the index cache: {e}", error=True)

def index_files(quiet=False, dense="background"):
    """Build or refresh the index. With config.HYBRID_RETRIEVAL it returns as
    soon as the static index is ready; `dense` says what happens to the dense
    vectors: "background" (a thread fills them in), "skip" (only those already
    cached are used: one-shot runs, which exit before a pass would finish), or
    "sync" (wait for them)."""
    if config.HYBRID_RETRIEVAL:
        return _index_files_hybrid(quiet, dense)
    if not quiet:
        print(f"{_T_RAG} Scanning project files...", flush=True)

    # Use cached paths from skeleton module to avoid duplicate rglob
    all_paths = _get_cached_paths()
    source_files = [
        p for p in all_paths
        if p.is_file() and p.suffix.lower() in INDEXABLE_EXTENSIONS
    ]
    if not source_files:
        if not quiet:
            print(f"{_T_RAG} No supported source files found.")
        return
    if not quiet:
        print(f"{_T_RAG} Found {_ANSI_BOLD}{len(source_files)}{_ANSI_RESET} source files.")

    state._source_files = source_files
    # Parallel hash computation — read previous manifest first so we can skip
    # re-hashing files whose (mtime, size) hasn't changed since last run.
    try:
        prev_manifest = json.loads(CACHE_MANIFEST.read_text(encoding="utf-8"))
    except Exception:
        prev_manifest = {}
    prev_hashes = prev_manifest.get("files", {})
    prev_stats  = prev_manifest.get("file_stats", {})
    if source_files:
        state._file_hashes, state._file_stats = _file_hash_parallel(
            source_files, prev_hashes, prev_stats
        )
    else:
        state._file_hashes, state._file_stats = {}, {}

    # Check cache status BEFORE loading model - pass hashes so auto_tune can check
    cached_store, stale_files = _load_cache(source_files, state.EMBED_MODEL, state._file_hashes, quiet=quiet)

    if stale_files:
        # Must load model synchronously — we're about to embed new chunks.
        auto_tune(source_files, quiet=quiet, load_model=True)
    else:
        # Full cache hit. Pick the model + set TOP_K synchronously, then
        # defer the actual model load to a background thread. Query encoding
        # (state.embedder.encode in retrieve()) will wait on embedder_ready.
        auto_tune(source_files, quiet=quiet, load_model=False)
        start_embedder_background_load(quiet=quiet)

    new_chunks: list = []

    def process_file_chunks(f):
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
            return chunk_file(str(f), text)
        except OSError:
            return []

    if stale_files:
        if not quiet:
            print(f"{_T_RAG} Chunking {len(stale_files)} file(s)...", flush=True)
        with concurrent.futures.ThreadPoolExecutor() as executor:
            for chunks in executor.map(process_file_chunks, stale_files):
                new_chunks.extend(chunks)
        if not quiet:
            print(f"{_T_RAG} Chunked → {len(new_chunks)} chunks.")

    if new_chunks:
        # Model must be loaded at this point since we have new chunks to embed
        doc_prefix = _DOC_PREFIX.get(state.EMBED_MODEL, "")
        show_bar   = (len(new_chunks) > 100) and not quiet
        if not show_bar and not quiet:
            print(f"{_T_RAG} Embedding {len(new_chunks)} chunk(s)...", flush=True)
        with state.embedder_lock:
            embeddings = state.embedder.encode(
                [doc_prefix + embed_text(c["text"]) for c in new_chunks],
                normalize_embeddings=True,
                show_progress_bar=show_bar,
                batch_size=256,
            )
        if not show_bar and not quiet:
            print(f"{_T_RAG} Embedded  {len(new_chunks)} chunk(s).")
        new_store = {
            c["id"]: {"text": c["text"], "emb": emb}
            for c, emb in zip(new_chunks, embeddings)
        }
    else:
        new_store = {}

    merged = {**cached_store, **new_store}

    all_chunk_texts = [{"text": v["text"]} for v in merged.values()]
    # Model already loaded above if needed; just update TOP_K based on final chunk count
    auto_tune(source_files, chunks=all_chunk_texts, quiet=quiet, load_model=False)

    with state.lock:
        state.chunk_store.clear()
        state.chunk_store.update(merged)

    if new_store:
        _save_cache(state.EMBED_MODEL)

    cached_n = len(source_files) - len(stale_files)
    if not quiet:
        print(
            f"{_T_RAG} {_ANSI_GREEN}Index ready{_ANSI_RESET} — "
            f"{_ANSI_BOLD}{len(source_files)}{_ANSI_RESET} files → "
            f"{_ANSI_BOLD}{len(merged)}{_ANSI_RESET} chunks "
            f"({_ANSI_GREEN}{cached_n} cached{_ANSI_RESET}, {len(stale_files)} re-embedded)"
        )


# ---------------------------------------------------------------------------
# Hybrid index (#61): static vectors first ("emb_fast"), dense ones ("emb")
# filled in afterwards. See config.HYBRID_RETRIEVAL.
# ---------------------------------------------------------------------------

_DENSE_BATCH = 64  # chunks per locked encode: queries wait at most one batch


def _scan_sources(quiet):
    all_paths = _get_cached_paths()
    source_files = [p for p in all_paths if p.is_file() and p.suffix.lower() in INDEXABLE_EXTENSIONS]
    state._source_files = source_files
    try:
        prev = json.loads(CACHE_MANIFEST.read_text(encoding="utf-8"))
    except Exception:
        prev = {}
    if source_files:
        state._file_hashes, state._file_stats = _file_hash_parallel(
            source_files, prev.get("files", {}), prev.get("file_stats", {}))
    else:
        state._file_hashes, state._file_stats = {}, {}
    return source_files


def _load_hybrid_cache(source_files, quiet):
    """(cached entries for unchanged files, stale files, the entries the stale files had).
    Vectors from a model that is no longer configured are dropped, not the whole entry: a new
    dense model re-embeds in the background without re-chunking anything."""
    try:
        manifest = json.loads(CACHE_MANIFEST.read_text(encoding="utf-8"))
        cached_index = _decode_index(CACHE_INDEX.read_bytes())
        old_hashes = manifest["files"]
    except Exception:
        return {}, list(source_files), {}
    if manifest.get("chunk_format") != CHUNK_FORMAT:
        return {}, list(source_files), {}
    keep_fast = manifest.get("fast_model") == config.FAST_EMBED_MODEL
    keep_dense = manifest.get("embed_model") == config.DENSE_EMBED_MODEL
    by_file: dict = {}
    for cid, entry in cached_index.items():
        by_file.setdefault(cid.split("::", 1)[0], []).append((cid, entry))
    cached, stale, before = {}, [], {}
    for f in source_files:
        key = str(f)
        into = cached
        if (state._file_hashes.get(key) or _file_hash(f)) != old_hashes.get(key) or key not in by_file:
            stale.append(f)
            into = before
        for cid, entry in by_file.get(key, ()):
            into[cid] = {"text": entry["text"],
                         **({"emb_fast": entry["emb_fast"]} if keep_fast and "emb_fast" in entry else {}),
                         **({"emb": entry["emb"]} if keep_dense and "emb" in entry else {})}
    if not quiet:
        print(f"{_T_CACHE} {_ANSI_GREEN}{len(source_files) - len(stale)}{_ANSI_RESET} files hit, "
              f"{_ANSI_YELLOW}{len(stale)}{_ANSI_RESET} stale/new.")
    return cached, stale, before


def _entry(text, before):
    """The index entry for a chunk of a changed file, with the vectors its earlier version
    `before` had where what they were made from is the same: one line changed in a file of
    67 chunks embedded all 67 again, 28 s of CPU for the dense model."""
    entry = {"text": text}
    if before is not None:
        if "emb_fast" in before and before["text"] == text:
            entry["emb_fast"] = before["emb_fast"]
        if "emb" in before and embed_text(before["text"]) == embed_text(text):
            entry["emb"] = before["emb"]
    return entry


def _ensure_fast_embedder(quiet):
    try:
        if state.fast_embedder is None:
            state.fast_embedder = _load_embedding_model(config.FAST_EMBED_MODEL, quiet=quiet)
        return state.fast_embedder
    finally:
        state.fast_ready.set()


def _index_files_hybrid(quiet, dense):
    if not quiet:
        print(f"{_T_RAG} Scanning project files...", flush=True)
    source_files = _scan_sources(quiet)
    if not source_files:
        if not quiet:
            print(f"{_T_RAG} No supported source files found.")
        return
    state.EMBED_MODEL = config.DENSE_EMBED_MODEL
    store, stale, before = _load_hybrid_cache(source_files, quiet)

    def _chunks(f):
        try:
            return chunk_file(str(f), f.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            return []

    with concurrent.futures.ThreadPoolExecutor() as pool:
        for chunks in pool.map(_chunks, stale):
            for c in chunks:
                store[c["id"]] = _entry(c["text"], before.get(c["id"]))

    missing = [cid for cid, e in store.items() if "emb_fast" not in e]
    if missing:
        fast = _ensure_fast_embedder(quiet)
        # The static model keeps the full text: body-first made it send context
        # for off-topic questions (benchmark_models: 1 of 6 got none, from 5).
        vecs = fast.encode([store[cid]["text"] for cid in missing], normalize_embeddings=True, batch_size=256)
        for cid, v in zip(missing, vecs):
            store[cid]["emb_fast"] = v
    elif state.fast_embedder is None:
        # Everything came from the cache: only queries need the model, and
        # loading it (with the sentence-transformers import) takes ~10 s.
        # retrieve() waits on state.fast_ready if a query beats it.
        state.fast_ready.clear()
        threading.Thread(target=_ensure_fast_embedder, args=(True,), daemon=True,
                         name="llm-light-fast-embedder").start()

    set_top_k(sum(len(e["text"]) for e in store.values()), len(store))
    with state.lock:
        state.chunk_store.clear()
        state.chunk_store.update(store)
        state.hybrid_index = True
    if missing or stale:
        _save_cache(state.EMBED_MODEL)

    need_dense = sum(1 for e in store.values() if "emb" not in e)
    if not quiet:
        print(f"{_T_RAG} {_ANSI_GREEN}Index ready{_ANSI_RESET} — {_ANSI_BOLD}{len(source_files)}{_ANSI_RESET} "
              f"files → {_ANSI_BOLD}{len(store)}{_ANSI_RESET} chunks ({len(missing)} embedded with the "
              f"static model; {need_dense} still need dense vectors)")

    state.dense_ready.clear()
    if need_dense == 0:
        if state.embedder is None:  # /clear comes here with the model loaded
            global _embedder_load
            _embedder_load = start_embedder_background_load(quiet=True)  # only query encoding needs it
        state.dense_ready.set()
    elif dense == "sync":
        _complete_dense_index()
    elif dense == "background":
        threading.Thread(target=_complete_dense_index, daemon=True, name="llm-light-dense").start()


_embedder_load = None    # the thread start_embedder_background_load() started, if any
DENSE_SAVE_SECS = 30.0  # the most a quit can lose of the dense pass: 380 s for 1,400 chunks


def _complete_dense_index(announce=True):
    """Give every chunk its dense vector, a batch at a time, then set
    state.dense_ready. Runs in the background; retrieval uses the static
    vectors alone until it finishes. It saves as it goes: a quit ends the
    process without waiting for this thread, and until it saved on the way,
    sessions shorter than the pass started it from nothing every time."""
    try:
        if _embedder_load is not None:
            _embedder_load.join()  # a file saved right after a warm start: do not load it twice
        if state.embedder is None or not state.embedder_ready.is_set():
            state.embedder = _load_embedding_model(state.EMBED_MODEL, quiet=True)
            state.embedder_ready.set()
        prefix = _DOC_PREFIX.get(state.EMBED_MODEL, "")
        saved_at, unsaved = time.monotonic(), False
        while True:
            with state.lock:
                todo = [(cid, e["text"]) for cid, e in state.chunk_store.items() if "emb" not in e][:_DENSE_BATCH]
                if not todo:
                    # Under the lock: a re-index that adds chunks after this sees that no
                    # pass is running and starts one (reindex_file).
                    state.dense_ready.set()
                    break
            if state.stop_event.is_set():
                break  # the next run goes on from what is saved
            with state.embedder_lock:
                vecs = state.embedder.encode([prefix + embed_text(t) for _, t in todo], normalize_embeddings=True)
            with state.lock:
                for (cid, text), v in zip(todo, vecs):
                    entry = state.chunk_store.get(cid)
                    if entry is not None and entry["text"] == text:  # not re-chunked meanwhile
                        entry["emb"] = v
            unsaved = True
            if time.monotonic() - saved_at >= DENSE_SAVE_SECS:
                _save_cache(state.EMBED_MODEL)
                saved_at, unsaved = time.monotonic(), False
        if unsaved:
            _save_cache(state.EMBED_MODEL)
        if announce and state.dense_ready.is_set():
            notify("dense index ready")
    except Exception as e:
        notify(f"dense index failed ({e}); using the static model only", error=True)


def _chunks_for_file(filepath):
    prefix = filepath + "::"
    return [k for k in state.chunk_store if k == filepath or k.startswith(prefix)]

def reindex_file(path):
    """Chunk and embed one file again and swap its chunks in. Returns how many it has now,
    None when nothing was done. In hybrid mode chunks may be left without a dense vector:
    state.dense_ready is then cleared, and apply_changes() starts the pass that adds them."""
    hybrid = config.HYBRID_RETRIEVAL and state.hybrid_index
    if hybrid:
        state.fast_ready.wait()
    if state.embedder is None and not hybrid:
        return None
    path = _project_path(path)
    try:
        p = Path(path)
        # Both before the text: a write in between then shows as a change next time.
        stat, digest = _stat_tuple(p), _file_hash(p)
        chunks = chunk_file(path, p.read_text(encoding="utf-8", errors="ignore"))
        with state.lock:
            before = {k: state.chunk_store[k] for k in _chunks_for_file(path)}
        entries = [_entry(c["text"], before.get(c["id"])) for c in chunks]

        todo = [e for e in entries if "emb_fast" not in e]
        if todo and hybrid and state.fast_embedder is not None:
            fast = state.fast_embedder.encode([e["text"] for e in todo], normalize_embeddings=True)
            for entry, v in zip(todo, fast):
                entry["emb_fast"] = v
        todo = [e for e in entries if "emb" not in e]
        if todo and not hybrid:
            doc_prefix = _DOC_PREFIX.get(state.EMBED_MODEL, "")
            with state.embedder_lock:
                embeddings = state.embedder.encode(
                    [doc_prefix + embed_text(e["text"]) for e in todo],
                    normalize_embeddings=True,
                    batch_size=256,
                )
            for entry, emb in zip(todo, embeddings):
                entry["emb"] = emb

        with state.lock:
            for k in _chunks_for_file(path):
                del state.chunk_store[k]
            for chunk, entry in zip(chunks, entries):
                state.chunk_store[chunk["id"]] = entry

        state._file_hashes[path] = digest
        if stat is not None:
            state._file_stats[path] = list(stat)
        return len(chunks)
    except Exception as e:
        notify(f"could not re-index {path}: {e}", error=True)
        return None

def _chunk_label(chunk_id):
    if "::" in chunk_id:
        path, method = chunk_id.rsplit("::", 1)
        return f"{Path(path).name}::{method}"
    return Path(chunk_id).name


def _remove_file_from_index(path: str) -> None:
    path = _project_path(path)
    with state.lock:
        for k in _chunks_for_file(path):
            del state.chunk_store[k]
    state._file_hashes.pop(path, None)
    state._file_stats.pop(path, None)


# ---------------------------------------------------------------------------
# The file watcher. Events only note a path; one thread applies them together,
# so a branch switch is one listing of the files and one write of the index.
# ---------------------------------------------------------------------------

WATCH_QUIET_SECS = 1.5   # apply the changes once no event has come for this long,
WATCH_MAX_SECS = 10.0    # or this long after the first, however busy a file is

_changes: dict = {}      # project path -> True when a file may have come or gone
_changes_lock = threading.Lock()
_first_change = _last_change = 0.0
_applier = None          # the thread that will apply them


def _note_change(path: str, listing: bool) -> None:
    global _first_change, _last_change
    with _changes_lock:
        _last_change = time.monotonic()
        if not _changes:
            _first_change = _last_change
        _changes[path] = listing or _changes.get(path, False)
        _start_applier()


def _start_applier() -> None:
    """The thread that applies the noted changes, unless one is waiting to. Not a
    threading.Timer per file: those are not daemons, and an exit waited for each."""
    global _applier
    if _applier is None:
        _applier = threading.Thread(target=_apply_when_quiet, daemon=True, name="llm-light-reindex")
        _applier.start()


def _apply_when_quiet() -> None:
    global _applier
    while True:
        with _changes_lock:
            if not _changes or state.stop_event.is_set():
                _applier = None
                return
            wait = min(_last_change + WATCH_QUIET_SECS, _first_change + WATCH_MAX_SECS) - time.monotonic()
        if wait > 0:
            state.stop_event.wait(wait)
            continue
        state.indexing_done.wait()  # the first index pass reads the files itself, and replaces the store
        try:
            apply_changes()
        except Exception as e:
            notify(f"could not follow the file changes: {e}", error=True)


def apply_changes() -> None:
    """Bring the skeleton and the index up to date with the noted changes. Each path is
    taken as it is on disk now, whichever events named it: a file an editor replaced on
    save is one that changed."""
    with _changes_lock:
        changes = dict(_changes)
        _changes.clear()
    if not changes:
        return
    from llm_light.llm import refresh_md_files, refresh_skeleton_only
    refresh_md_files([p for p in changes if Path(p).suffix.lower() == ".md"])
    listing = any(changes.values())
    if listing:
        refresh_skeleton_only()  # lists the project's files again

    # The project's files as the first index took them: what .gitignore excludes is none of
    # them, so a build's output or a secrets file written during a session stays out.
    listed = {_visible_key(str(p)): str(p) for p in _get_cached_paths()}
    names = dict.fromkeys(listed.get(_visible_key(p)) for p in changes)
    gone = []
    if listing:
        # By name, not by event: a directory moved in or out names itself, not its files.
        present = set(listed.values())
        gone = [n for n in list(state._file_hashes) if n not in present]
        names.update(dict.fromkeys(n for n in listed.values() if n not in state._file_hashes))
    for name in gone:
        _remove_file_from_index(name)

    done = {}
    for name in names:
        if (name and Path(name).suffix.lower() in INDEXABLE_EXTENSIONS and not state.stop_event.is_set()
                and _content_changed(name)):
            count = reindex_file(name)
            if count is not None:
                done[name] = count
    if (gone or done) and state.EMBED_MODEL:
        _save_cache(state.EMBED_MODEL)
    if done:
        what = next(iter(done)) if len(done) == 1 else f"{len(done)} files"
        chunks = sum(done.values())
        notify(f"re-indexed {what} ({chunks} chunk{'' if chunks == 1 else 's'})")

    if done and state.hybrid_index:
        with state.lock:
            # A pass that is running (dense_ready unset) finds the new chunks itself.
            start = state.dense_ready.is_set() and any("emb" not in e for e in state.chunk_store.values())
            if start:
                state.dense_ready.clear()
        if start:
            threading.Thread(target=_complete_dense_index, args=(False,), daemon=True,
                             name="llm-light-dense").start()


def _content_changed(name: str) -> bool:
    """False for a file saved without a change, and for one that is gone."""
    try:
        return _file_hash(Path(name)) != state._file_hashes.get(name)
    except OSError:
        return False


class SourceHandler(FileSystemEventHandler):
    """Notes what changed for apply_changes(), on watchdog's thread."""

    @staticmethod
    def _note(src, listing):
        path = _project_path(src)
        # What the index skips: .git, .venv, node_modules, the cache directory, ...
        if not _is_skipped(Path(path)):
            _note_change(path, listing)

    def on_modified(self, event):
        # An image or a log is in neither the index nor the skeleton's text.
        if not event.is_directory and Path(event.src_path).suffix.lower() in (INDEXABLE_EXTENSIONS | {".md"}):
            self._note(event.src_path, False)

    def on_created(self, event):
        if not event.is_directory:
            self._note(event.src_path, True)

    def on_deleted(self, event):
        # A directory too: moving one out of the project is this one event on Windows.
        self._note(event.src_path, True)

    def on_moved(self, event):
        self._note(event.src_path, True)
        self._note(event.dest_path, True)
