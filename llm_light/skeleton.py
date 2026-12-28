import hashlib
import math
import os
import re
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from llm_light.config import SKIP_DIRS
import llm_light.state as state

_FULL_MD_NAMES = {"claude.md", "agents.md"}
_ROOT_README = "readme.md"
_FULL_MD_LIMIT = 5_000
_COMPACT_MD_LIMIT = 1_200
_SMALL_MD_LIMIT = 1_500

# Cached directory walk result to avoid duplicate rglob calls
_cached_paths = None
_cached_cwd = None


def _tracked_md():
    """The .md files git tracks (index included), as posix paths relative to
    the cwd; None outside a git work tree, where every .md file goes in.

    Untracked drafts (a local plan or spec) are left out of the prompt: every
    turn reads the skeleton and every cache write pays twice for it, and an
    uncommitted file is not project documentation. The tree still lists them.
    """
    import subprocess
    try:
        out = subprocess.run(["git", "-c", "core.fsmonitor=false", "ls-files", "-z", "--", "*.md"],
                             capture_output=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return {p for p in out.stdout.decode("utf-8", "replace").split("\0") if p}


def _agent_can_open_docs() -> bool:
    from llm_light import providers
    from llm_light.providers.base import AGENT
    return providers.active().has(AGENT)


def _in_prompt(path: Path, tracked) -> bool:
    """Whether this .md file's text goes into the skeleton. The tree lists every file.

    A provider whose agent can open files gets only the instruction files, at any
    depth, and the root README. Most other excerpts are compacted to their headings,
    and every turn pays for them: on doc-only questions through the real agent path the
    smaller skeleton won 6 of 10 and lost none, at 54% less total input, because the
    model opens the file rather than answer from an outline. With no tool to open a
    file it lost 7 of 10, so Gemini and Codex keep every excerpt (#142), or get the ones
    closest to each question with it (doc_excerpts, #180).
    """
    if tracked is not None and path.as_posix() not in tracked:
        return False
    return not _agent_can_open_docs() or _always_in_prompt(path)


def _always_in_prompt(path: Path) -> bool:
    name = path.name.lower()
    return name in _FULL_MD_NAMES or (name == _ROOT_README and len(path.parts) == 1)

def _file_hash(path: Path) -> str:
    """MD5 of file bytes — fast change detection, not cryptographic."""
    return hashlib.md5(path.read_bytes()).hexdigest()

def _stat_tuple(path: Path):
    """Return (mtime, size) or None if the file is unreadable."""
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime, st.st_size)

def _file_hash_parallel(
    paths: list[Path],
    prev_hashes: dict | None = None,
    prev_stats: dict | None = None,
) -> tuple[dict, dict]:
    """Compute file hashes in parallel, reusing cached hashes when (mtime, size) matches.

    Returns (hashes, stats) where stats is {path: [mtime, size]} for persistence.
    """
    prev_hashes = prev_hashes or {}
    prev_stats = prev_stats or {}

    def hash_one(p: Path):
        key = str(p)
        stat = _stat_tuple(p)
        if stat is None:
            return (key, None, None)
        prev_stat = prev_stats.get(key)
        if prev_stat and tuple(prev_stat) == stat and key in prev_hashes:
            return (key, prev_hashes[key], list(stat))
        return (key, _file_hash(p), list(stat))

    with ThreadPoolExecutor(max_workers=min(32, (os.cpu_count() or 4) * 2)) as executor:
        results = list(executor.map(hash_one, paths))

    hashes = {k: h for k, h, _ in results if h is not None}
    stats = {k: s for k, _, s in results if s is not None}
    return hashes, stats

def _is_skipped(path):
    return any(p in SKIP_DIRS or p.startswith(".") for p in path.parts)

def _get_cached_paths():
    """Get cached directory paths, computing them once per session if needed."""
    global _cached_paths, _cached_cwd
    
    current_cwd = os.getcwd()
    
    # Invalidate cache if working directory changed
    if _cached_cwd != current_cwd:
        _cached_paths = None
        _cached_cwd = current_cwd
    
    if _cached_paths is None:
        _cached_paths = _walk_paths()
    
    return _cached_paths


def _git_listed_files(cwd=None):
    """The files git would list under `cwd` (default: the cwd): tracked ones and untracked
    ones .gitignore does not exclude, relative to it. None outside a git work tree."""
    import subprocess
    try:
        # core.fsmonitor off: it names a command git would run to list changes.
        out = subprocess.run(["git", "-c", "core.fsmonitor=false", "ls-files", "-z", "--cached",
                              "--others", "--exclude-standard"],
                             capture_output=True, timeout=30, check=False, cwd=cwd)
    except Exception:  # no git, a timeout, or anything else: walk the directory instead
        return None
    if out.returncode != 0:
        return None
    return [p for p in out.stdout.decode("utf-8", "replace").split("\0") if p]


def _visible_key(rel: str) -> str:
    rel = rel.replace("\\", "/").strip("/")
    return rel.lower() if os.name == "nt" else rel


class GitVisible:
    """What git lists under a root, for the walkers that do not use _walk_paths(): API-key
    grep and list_files, @ completion and the affected-test search (#325). A directory
    with no listed file under it (a gitignored build folder) is pruned, not descended."""

    def __init__(self, listed):
        self.paths = sorted(p.replace("\\", "/") for p in listed)   # relative, posix, as git gives them
        self._files = {_visible_key(p) for p in listed}
        self._dirs = set()
        for f in self._files:
            parts = f.split("/")[:-1]
            for i in range(1, len(parts) + 1):
                self._dirs.add("/".join(parts[:i]))

    def has_file(self, rel) -> bool:
        return _visible_key(str(rel)) in self._files

    def has_dir(self, rel) -> bool:
        key = _visible_key(str(rel))
        return key in ("", ".") or key in self._dirs

    def unskipped(self):
        """`paths` without SKIP_DIRS and dot names, the rules the walks apply."""
        return [p for p in self.paths
                if not any(part in SKIP_DIRS or part.startswith(".") for part in p.split("/"))]


def git_visible(root):
    """A GitVisible for `root`, or None outside a git work tree: then nothing is
    filtered beyond SKIP_DIRS and dot names, as before."""
    listed = _git_listed_files(cwd=root)
    return None if listed is None else GitVisible(listed)


def _walk_paths():
    """The project's paths, sorted, without skipped names (#267).

    In a git work tree, git's own list: what .gitignore excludes (a venv, build
    output, generated code) never reaches the index or the skeleton, and nothing
    is walked. Elsewhere, os.walk prunes skipped directories instead of
    descending into them, as rglob did (46,102 paths visited in one Node project
    to keep 2,759).
    """
    listed = _git_listed_files()
    if listed is not None:
        return sorted({p for p in map(Path, listed) if not _is_skipped(p) and p.is_file()})
    found = []
    for dirpath, dirnames, filenames in os.walk("."):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        base = Path(dirpath)
        found.extend(base / d for d in dirnames)
        found.extend(p for p in (base / f for f in filenames) if not _is_skipped(p))
    return sorted(found)

def _invalidate_path_cache():
    """Invalidate the cached paths, forcing a fresh walk on next access."""
    global _cached_paths
    _cached_paths = None

def _build_compressed_tree(paths):
    """
    Build a compressed directory tree from an already-filtered list of Paths.
    """
    root_node = {}
    root = Path(".")
    for path in paths:
        try:
            parts = path.relative_to(root).parts
        except ValueError:
            # Path is not relative to root (e.g., "." or absolute paths)
            continue
        if not parts:
            # Skip empty paths (e.g., "." relative to ".")
            continue
        node  = root_node
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        last = parts[-1]
        if path.is_dir():
            node.setdefault(last, {})
        else:
            node.setdefault(last, None)

    dropped = _drop_sidecars(root_node)
    lines = []
    _render_compressed_node(root_node, lines, "")
    if dropped:
        lines.append(f"Not listed: {dropped:,} generated sidecar file{'' if dropped == 1 else 's'} "
                     f"({', '.join(_SIDECAR_SUFFIXES)}) beside the files and folders they belong to.")
    return "Directory structure:\n" + "\n".join(lines)


# Files an engine writes beside each file or folder, repeating its name: Godot 4's .uid
# (scripts, scenes) and .import (assets), Unity's .meta (files and folders).
_SIDECAR_SUFFIXES = (".uid", ".import", ".meta")


def _drop_sidecars(node) -> int:
    """Remove from the tree every sidecar whose own file or folder is listed beside it
    (#351); one with nothing beside it stays, or a file would vanish. Returns how many
    were removed. In one Godot game they were 40% of a ~15,000-token tree."""
    dropped = 0
    for name in [k for k, v in node.items() if v is None]:
        stem, suffix = os.path.splitext(name)
        if suffix.lower() in _SIDECAR_SUFFIXES and stem in node:
            del node[name]
            dropped += 1
    for child in node.values():
        if isinstance(child, dict):
            dropped += _drop_sidecars(child)
    return dropped

def _render_compressed_node(node, lines, indent):
    dirs  = {k: v for k, v in node.items() if isinstance(v, dict)}
    files = [k for k, v in node.items() if v is None]

    for dirname in sorted(dirs):
        children   = dirs[dirname]
        compressed = dirname
        current    = children
        while len(current) == 1:
            only_key, only_val = next(iter(current.items()))
            if isinstance(only_val, dict):
                compressed += "/" + only_key
                current = only_val
            else:
                break
        lines.append(f"{indent}{compressed}/")
        _render_compressed_node(current, lines, indent + "  ")

    by_ext = {}
    no_ext = []
    for fname in files:
        ext = Path(fname).suffix.lower()
        if ext:
            by_ext.setdefault(ext, []).append(Path(fname).stem)
        else:
            no_ext.append(fname)

    for fname in sorted(no_ext):
        lines.append(f"{indent}{fname}")
    for ext in sorted(by_ext):
        stems = sorted(by_ext[ext])
        if len(stems) == 1:
            lines.append(f"{indent}{stems[0]}{ext}")
        else:
            lines.append(f"{indent}{{{','.join(stems)}}}{ext}")

def _render_md_file(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if path.name.lower() in _FULL_MD_NAMES:
            pass
        elif len(text) > _FULL_MD_LIMIT and not _looks_structured_md(text):
            text = text[:_FULL_MD_LIMIT] + "\n\n... [TRUNCATED due to length]"
        elif len(text) > _SMALL_MD_LIMIT:
            text = _compact_md_text(text, limit=_COMPACT_MD_LIMIT)
        return f"<!-- {path} -->\n{text}" if text else ""
    except OSError:
        return ""


def _looks_structured_md(text: str) -> bool:
    return any(marker in text for marker in ("\n# ", "\n##", "\n###", "\n- ", "\n* ", "\n1. "))


def _compact_md_text(text: str, limit: int = _COMPACT_MD_LIMIT) -> str:
    lines = text.splitlines()
    kept = []
    saw_body = False
    blank_pending = False

    for raw_line in lines:
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            blank_pending = bool(kept)
            continue

        keep = False
        if stripped.startswith(("#", "##", "###")):
            keep = True
        elif stripped.startswith(("- ", "* ", "1. ", "2. ", "3. ")):
            keep = True
        elif stripped.startswith("```"):
            continue
        elif not saw_body:
            keep = True
            saw_body = True
        elif len(kept) < 18:
            keep = True

        if not keep:
            continue

        if blank_pending and kept:
            kept.append("")
            blank_pending = False
        kept.append(line)

        if len("\n".join(kept)) >= limit:
            break

    compact = "\n".join(kept).strip()
    if len(compact) < len(text):
        compact += "\n\n... [COMPACTED markdown excerpt]"
    return compact

def _path_names(paths) -> frozenset:
    """Paths as text with forward slashes. Not as_posix(): --test-mode's paths have none."""
    return frozenset(str(p).replace(os.sep, "/") for p in paths)

def changes_since(old: dict, new: dict) -> str:
    """What differs between two state.skeleton_parts, for the question of a turn that
    still sends the older one (#364): files added and removed, and the changed lines of
    the docs the skeleton quotes. Empty when nothing it shows has changed."""
    import difflib

    def named(paths, beside):
        kept = [p for p in sorted(paths)
                if not (p.lower().endswith(_SIDECAR_SUFFIXES) and os.path.splitext(p)[0] in beside)]
        # A new folder is named by the files in it.
        return [p for p in kept if not any(q.startswith(p + "/") for q in kept)]

    lines = []
    for label, paths, beside in (("Added", new["paths"] - old["paths"], new["paths"]),
                                 ("Removed", old["paths"] - new["paths"], old["paths"])):
        names = named(paths, beside)
        if names:
            lines.append(f"{label}: {', '.join(names)}")
    for path in sorted(old["docs"].keys() | new["docs"].keys()):
        was, now = old["docs"].get(path, ""), new["docs"].get(path, "")
        if was == now:
            continue
        if not now:
            lines.append(f"{path}: no longer applies")
        elif not was:
            lines.append(f"{path}, new:\n{now}")
        else:
            diff = list(difflib.unified_diff(was.splitlines(), now.splitlines(), n=0, lineterm=""))
            lines.append(f"{path}, changed lines:\n" + "\n".join(diff[2:]))  # without the --- and +++ names
    return "\n".join(lines)

def _docs_by_question() -> dict:
    """{path: excerpt} of the docs left out of the skeleton because each question brings the
    closest config.DOC_EXCERPTS of them. Empty when that is off, when no more docs than that
    exist, or when the agent can open them itself."""
    from llm_light import config
    if not config.DOC_EXCERPTS or _agent_can_open_docs():
        return {}
    docs = {p: text for p, text in dict(state._skeleton_md_parts).items()
            if text and not _always_in_prompt(Path(p))}
    return docs if len(docs) > config.DOC_EXCERPTS else {}


_doc_words = {}   # {path: (file hash, word counts)}


def _words_of(path: str) -> Counter:
    file_hash = state._skeleton_md_hashes.get(path)
    if path not in _doc_words or _doc_words[path][0] != file_hash:
        try:
            text = Path(path).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            text = ""
        _doc_words[path] = (file_hash, _count_words(f"{path}\n{text}"))
    return _doc_words[path][1]


def _count_words(text: str) -> Counter:
    return Counter(w for w in re.findall(r"[^\W_]+", text.lower()) if len(w) > 2)


def doc_excerpts(question: str) -> str:
    """The excerpts `question` brings (_docs_by_question), closest doc first.

    Ranked by the words the question shares with the whole file (BM25), not with the
    embedding models: those kept the answering doc for no more of 25 doc questions, and the
    dense one took two minutes to embed 33 docs (#180). A question that shares no word with
    any doc, for example one in another language, gets every excerpt."""
    from llm_light import config
    docs = _docs_by_question()
    if not docs:
        return ""
    counts = {p: _words_of(p) for p in docs}
    lengths = {p: sum(c.values()) for p, c in counts.items()}
    mean = sum(lengths.values()) / len(docs) or 1
    scores = dict.fromkeys(docs, 0.0)
    for word in _count_words(question):
        holding = sum(word in c for c in counts.values())
        weight = math.log(1 + (len(docs) - holding + 0.5) / (holding + 0.5))
        for p, c in counts.items():
            scores[p] += weight * c[word] * 2.2 / (c[word] + 1.2 * (0.25 + 0.75 * lengths[p] / mean))
    closest = sorted((p for p in docs if scores[p]), key=lambda p: -scores[p])[:config.DOC_EXCERPTS]
    return "\n\n".join(docs[p] for p in closest or docs)


def _assemble_skeleton() -> str:
    by_question = _docs_by_question()
    docs = "\n\n".join(v for p, v in state._skeleton_md_parts.items() if v and p not in by_question)
    return state._skeleton_tree + ("\n\n" + docs if docs else "")

def _refresh_single_md(path_str: str, tracked) -> bool:
    """Read one .md file again. `tracked` is _tracked_md()'s answer, asked once for many."""
    p = Path(path_str)
    if not p.exists() or not _in_prompt(p, tracked):
        changed = path_str in state._skeleton_md_parts
        state._skeleton_md_hashes.pop(path_str, None)
        state._skeleton_md_parts.pop(path_str, None)
        return changed
    h = _file_hash(p)
    if state._skeleton_md_hashes.get(path_str) == h:
        return False
    state._skeleton_md_hashes[path_str] = h
    state._skeleton_md_parts[path_str] = _render_md_file(p)
    return True

def _refresh_tree_only() -> str:
    # The watcher calls this on create, delete and move: walk again, or the tree
    # keeps the list taken at startup for the whole session (#268).
    _invalidate_path_cache()
    all_paths = _get_cached_paths()
    state._skeleton_tree = _build_compressed_tree(all_paths)
    state._skeleton_paths = _path_names(all_paths)
    return _assemble_skeleton()

def build_skeleton() -> str:
    _invalidate_path_cache()  # a rebuild reflects the disk now (#268)
    all_paths = _get_cached_paths()
    
    # Separate files by type for skeleton tree and markdown processing
    tracked = _tracked_md()
    md_files = [p for p in all_paths if p.suffix == ".md" and p.is_file() and _in_prompt(p, tracked)]

    state._skeleton_tree = _build_compressed_tree(all_paths)
    state._skeleton_paths = _path_names(all_paths)

    # Parallel hash computation for markdown files (skip re-read when stat matches)
    if md_files:
        new_hashes, new_stats = _file_hash_parallel(
            md_files, state._skeleton_md_hashes, state._skeleton_md_stats
        )
    else:
        new_hashes, new_stats = {}, {}

    new_parts = {}
    for path in md_files:
        path_str = str(path)
        h = new_hashes[path_str]
        if state._skeleton_md_hashes.get(path_str) == h and path_str in state._skeleton_md_parts:
            new_parts[path_str] = state._skeleton_md_parts[path_str]
        else:
            new_parts[path_str] = _render_md_file(path)

    state._skeleton_md_hashes = new_hashes
    state._skeleton_md_stats  = new_stats
    state._skeleton_md_parts  = new_parts

    return _assemble_skeleton()
