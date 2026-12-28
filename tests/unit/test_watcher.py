"""The file watcher: what an event does to the index and the skeleton.

Every test drives the handler main() schedules with watchdog's own events, on a real
project directory, and applies the queued changes as the watcher's thread does.
"""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from watchdog.events import (
    DirDeletedEvent, DirMovedEvent, FileCreatedEvent, FileDeletedEvent, FileModifiedEvent, FileMovedEvent,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import llm_light.state as state
from llm_light import config, indexer, llm, main, skeleton, ui
from tests.unit.test_hybrid import _BagOfWords


def _event_path(name):
    """As watchdog names a file under the scheduled path "."."""
    return os.path.join(".", *name.split("/"))


class Project:
    """A project directory with a built index, and the watcher's view of it."""

    def __init__(self, root):
        self.root = root
        self.handler = main.SourceHandler()
        self.fast, self.dense = _BagOfWords("fast"), _BagOfWords("dense")
        self.saves = 0
        self.listings = 0

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def created(self, name, text="def new():\n    return 1\n"):
        self.write(name, text)
        self.handler.on_created(FileCreatedEvent(_event_path(name)))

    def modified(self, name, text=None):
        if text is not None:
            self.write(name, text)
        self.handler.on_modified(FileModifiedEvent(_event_path(name)))

    def deleted(self, name):
        (self.root / name).unlink()
        self.handler.on_deleted(FileDeletedEvent(_event_path(name)))

    def moved(self, src, dest):
        (self.root / src).rename(self.root / dest)
        self.handler.on_moved(FileMovedEvent(_event_path(src), _event_path(dest)))

    def apply(self):
        """What the watcher's thread does once the files are quiet, dense vectors included."""
        self.saves = self.listings = 0
        indexer.apply_changes()
        for thread in threading.enumerate():
            if thread.name == "llm-light-dense":
                thread.join(10)

    def files(self):
        return sorted({cid.split("::")[0].replace("\\", "/") for cid in state.chunk_store})

    def text(self, name):
        return "".join(e["text"] for cid, e in state.chunk_store.items()
                       if cid.split("::")[0].replace("\\", "/") == name)


def _build(tmp_path, monkeypatch, git=True):
    monkeypatch.chdir(tmp_path)
    p = Project(tmp_path)
    p.write("a.py", "def alpha():\n    return 1\n\n\ndef beta():\n    return 2\n")
    p.write("pkg/b.py", "def gamma():\n    return 3\n")
    p.write("CLAUDE.md", "# Rules\n\nuse tabs\n")
    if git:
        p.write(".gitignore", "generated/\nsecrets.py\n")
        for args in (["init", "-q"], ["add", "."]):
            subprocess.run(["git", *args], check=True, capture_output=True)
    monkeypatch.setattr(config, "HYBRID_RETRIEVAL", True)
    models = {config.FAST_EMBED_MODEL: p.fast, config.DENSE_EMBED_MODEL: p.dense}
    monkeypatch.setattr(indexer, "_load_embedding_model", lambda name, quiet=False: models[name])
    monkeypatch.setattr("llm_light.executor._load_embedding_model", lambda name, quiet=False: models[name])
    for name in ("fast_embedder", "embedder", "EMBED_MODEL", "TOP_K", "_file_hashes", "_file_stats",
                 "_source_files", "hybrid_index", "notice", "_skeleton_md_hashes",
                 "_skeleton_md_parts", "_skeleton_md_stats"):
        monkeypatch.setattr(state, name, getattr(state, name))
    state._skeleton_md_hashes, state._skeleton_md_parts, state._skeleton_md_stats = {}, {}, {}
    state.fast_embedder = state.embedder = None
    state.notice = None
    skeleton._invalidate_path_cache()
    llm._update_skeleton()
    indexer.index_files(quiet=True, dense="sync")
    save, listing = indexer._save_cache, skeleton._git_listed_files

    def count_save(*args):
        p.saves += 1
        save(*args)

    def count_listing(cwd=None):
        p.listings += 1
        return listing(cwd)

    state.notice = None  # of the index just built
    monkeypatch.setattr(indexer, "_save_cache", count_save)
    monkeypatch.setattr(skeleton, "_git_listed_files", count_listing)
    return p


@pytest.fixture(autouse=True)
def _session_state():
    store = dict(state.chunk_store)
    events = (state.indexing_done, state.embedder_ready, state.dense_ready, state.fast_ready, state.stop_event)
    was = [e.is_set() for e in events]
    state.chunk_store.clear()
    state.stop_event.clear()
    state.indexing_done.set()
    yield
    state.chunk_store.clear()
    state.chunk_store.update(store)
    for event, on in zip(events, was):
        event.set() if on else event.clear()
    skeleton._invalidate_path_cache()


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(indexer, "_start_applier", lambda: None)  # the test says when
    yield _build(tmp_path, monkeypatch)
    indexer._changes.clear()


@pytest.fixture
def live(tmp_path, monkeypatch):
    """The same with the watcher's own thread, on short delays."""
    monkeypatch.setattr(indexer, "WATCH_QUIET_SECS", 0.1)
    monkeypatch.setattr(indexer, "WATCH_MAX_SECS", 0.6)
    yield _build(tmp_path, monkeypatch)
    indexer._changes.clear()


def _wait(condition, seconds=10):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


# ── What reaches the index ───────────────────────────────────────────────────

def test_a_saved_file_replaces_its_chunks(project):
    project.modified("a.py", "def alpha():\n    return 'changed'\n")
    project.apply()
    assert "changed" in project.text("a.py") and "beta" not in project.text("a.py")
    assert all("emb" in e and "emb_fast" in e for e in state.chunk_store.values())


def test_a_gitignored_file_never_enters_the_index(project):
    # A build that writes generated/ while a session runs put it in the index, and so did
    # a secrets.py: retrieval could then send it to the model.
    project.created("generated/bundle.js", "function a(){return 1}\n")
    project.created("secrets.py", "def token():\n    return 'hunter2'\n")
    project.modified("secrets.py", "def token():\n    return 'hunter3'\n")
    project.apply()
    assert project.files() == ["a.py", "pkg/b.py"]


def test_a_new_file_enters_the_index_and_the_tree(project):
    project.created("brand_new.py")
    project.apply()
    assert "brand_new.py" in project.files()
    assert "brand_new" in state.skeleton_context


def test_outside_git_every_source_file_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(indexer, "_start_applier", lambda: None)
    p = _build(tmp_path, monkeypatch, git=False)
    p.created("generated/bundle.js", "function a(){return 1}\n")
    p.apply()
    assert "generated/bundle.js" in p.files()


def test_a_deleted_file_leaves_the_index_and_the_tree(project):
    project.deleted("a.py")
    project.apply()
    assert project.files() == ["pkg/b.py"]
    assert "a.py" not in state._file_hashes
    assert "a.py" not in state.skeleton_context


def test_a_moved_file_is_indexed_under_its_new_name_only(project):
    project.moved("a.py", "c.py")
    project.apply()
    assert project.files() == ["c.py", "pkg/b.py"]


def test_a_directory_deleted_in_one_event_takes_its_files_along(project):
    # Windows reports a directory moved out of the project as one deleted path.
    (project.root / "pkg/b.py").unlink()
    (project.root / "pkg").rmdir()
    project.handler.on_deleted(DirDeletedEvent(_event_path("pkg")))
    project.apply()
    assert project.files() == ["a.py"]


def test_a_file_replaced_on_save_stays(project):
    # Many editors write a temporary file and rename it over the old one.
    project.deleted("a.py")
    project.created("a.py", "def alpha():\n    return 'replaced'\n")
    project.apply()
    assert "replaced" in project.text("a.py")
    assert project.files() == ["a.py", "pkg/b.py"]


def test_a_source_file_renamed_to_markdown_leaves_the_index(project):
    project.moved("a.py", "notes.md")
    project.apply()
    assert project.files() == ["pkg/b.py"]
    assert "{CLAUDE,notes}.md" in state.skeleton_context


def test_a_file_of_another_kind_changes_the_tree_only(project):
    project.created("logo.png", "x")
    project.apply()
    assert "logo.png" in state.skeleton_context and project.saves == 0
    project.moved("logo.png", "icon.png")
    project.apply()
    assert "icon.png" in state.skeleton_context and "logo.png" not in state.skeleton_context
    project.deleted("icon.png")
    project.apply()
    assert "icon.png" not in state.skeleton_context
    assert project.files() == ["a.py", "pkg/b.py"]


def test_a_directory_moved_in_brings_its_files(project):
    (project.root / "lib/deep").mkdir(parents=True)
    project.write("lib/deep/c.py", "def delta():\n    return 4\n")
    project.handler.on_moved(DirMovedEvent("", _event_path("lib")))
    project.apply()
    assert project.files() == ["a.py", "lib/deep/c.py", "pkg/b.py"]


def test_an_instruction_file_reaches_the_skeleton(project):
    project.modified("CLAUDE.md", "# Rules\n\nuse spaces\n")
    project.apply()
    assert "use spaces" in state.skeleton_context and "use tabs" not in state.skeleton_context


# ── What it costs ────────────────────────────────────────────────────────────

def test_a_branch_switch_lists_the_files_once_and_saves_once(project):
    # 80 files used to be 80 writes of the whole index and 20 runs of git ls-files.
    for i in range(20):
        project.created(f"n{i}.py", f"def n{i}():\n    return {i}\n")
    project.modified("a.py", "def alpha():\n    return 5\n")
    project.deleted("pkg/b.py")
    project.apply()
    assert len(project.files()) == 21
    assert project.listings == 1
    assert project.saves <= 2  # the new text, then the dense vectors


def test_only_changed_chunks_are_embedded_again(project):
    # One line changed in llm.py cost 28 s of embedding: all 67 chunks of it.
    project.fast.calls = project.dense.calls = 0
    project.modified("a.py", "def alpha():\n    return 1\n\n\ndef beta():\n    return 'two'\n")
    project.apply()
    assert (project.fast.calls, project.dense.calls) == (1, 1)
    assert "'two'" in project.text("a.py")


def test_a_new_import_keeps_the_dense_vectors(project):
    # The dense model reads the path and the body, not the imports above them.
    project.write("a.py", "import os\n\n\ndef alpha():\n    return 1\n\n\ndef beta():\n    return 2\n")
    project.modified("a.py")
    project.apply()
    project.dense.calls = 0
    project.modified("a.py", "import os\nimport re\n\n\ndef alpha():\n    return 1\n\n\ndef beta():\n    return 2\n")
    project.apply()
    assert project.dense.calls == 0
    assert "import re" in project.text("a.py")


def test_a_file_saved_without_a_change_costs_nothing(project):
    project.fast.calls = project.dense.calls = 0
    project.modified("a.py")
    project.apply()
    assert (project.fast.calls, project.dense.calls, project.saves, project.listings) == (0, 0, 0, 0)
    assert ui.current_notice() == ""


def test_the_next_start_embeds_only_the_changed_chunks(project):
    # A file edited while no session ran: its other chunks keep their cached vectors.
    project.write("a.py", "def alpha():\n    return 1\n\n\ndef beta():\n    return 'two'\n")
    state.chunk_store.clear()
    state.fast_embedder = state.embedder = None
    project.fast.calls = project.dense.calls = 0
    indexer.index_files(quiet=True, dense="sync")
    assert (project.fast.calls, project.dense.calls) == (1, 1)
    assert "'two'" in project.text("a.py")


# ── What it says ─────────────────────────────────────────────────────────────

def test_one_file_is_named_and_several_are_counted(project):
    project.modified("a.py", "def alpha():\n    return 9\n")
    project.apply()
    assert ui.current_notice() == "re-indexed a.py (1 chunk)"
    project.created("c.py")
    project.created("d.py")
    project.apply()
    assert ui.current_notice() == "re-indexed 2 files (2 chunks)"


def test_a_failed_save_is_a_notice_and_prints_nothing(live, capsys, monkeypatch):
    # A print from this thread lands inside a reply or over the prompt.
    monkeypatch.setattr(indexer, "_atomic_write", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    monkeypatch.setattr(indexer, "reindex_file", lambda name: 1)  # so its own notice comes once
    notices = []
    monkeypatch.setattr(indexer, "notify", lambda text, error=False: notices.append((text, error)))
    live.modified("a.py", "def alpha():\n    return 9\n")
    assert _wait(lambda: any("disk full" in text and error for text, error in notices))
    out = capsys.readouterr()
    assert out.out + out.err == ""


# ── When it runs ─────────────────────────────────────────────────────────────

def test_the_changes_are_applied_on_one_daemon_thread(live):
    # A threading.Timer per file was not a daemon: quitting right after a save waited
    # for it and for the embedding it then started.
    before = set(threading.enumerate())
    for i in range(10):
        live.created(f"n{i}.py", f"def n{i}():\n    return {i}\n")
    started = [t for t in threading.enumerate() if t not in before]
    assert len(started) == 1 and started[0].daemon
    assert _wait(lambda: len(live.files()) == 12)


def test_a_file_that_never_stops_changing_does_not_hold_up_the_others(live):
    live.modified("a.py", "def alpha():\n    return 'mine'\n")
    end = time.monotonic() + 10
    n = 0
    while "mine" not in live.text("a.py") and time.monotonic() < end:
        n += 1
        live.modified("pkg/b.py", f"def gamma():\n    return {n}\n")  # a generator, a log
        time.sleep(0.02)
    assert "mine" in live.text("a.py")


def test_a_change_during_the_first_index_is_applied_after_it(live):
    # Until the index existed the change was dropped, and the old code stayed in the index
    # for the whole session.
    embedder = state.embedder
    state.indexing_done.clear()
    state.hybrid_index, state.embedder = False, None
    live.modified("a.py", "def alpha():\n    return 'early'\n")
    time.sleep(0.4)
    assert "early" not in live.text("a.py")
    state.hybrid_index, state.embedder = True, embedder
    state.indexing_done.set()
    assert _wait(lambda: "early" in live.text("a.py"))


def test_the_next_change_after_a_pass_is_applied_too(live):
    live.modified("a.py", "def alpha():\n    return 'first'\n")
    assert _wait(lambda: "first" in live.text("a.py"))
    assert _wait(lambda: indexer._applier is None)
    live.modified("a.py", "def alpha():\n    return 'second'\n")
    assert _wait(lambda: "second" in live.text("a.py"))
