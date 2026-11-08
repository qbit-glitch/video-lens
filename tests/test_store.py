"""Tests for the content-addressed cache store."""
from __future__ import annotations

import os
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from factories import make_record
from video_lens.errors import InvalidArgument, NotFound
from video_lens.models import SCHEMA_VERSION
from video_lens.security import Source
from video_lens.store import Store, video_id_for


@pytest.fixture
def store(tmp_path: Path) -> Store:
    return Store(tmp_path / "cache")


def test_same_file_same_id_changed_file_new_id(tmp_path: Path) -> None:
    f = tmp_path / "a.mp4"
    f.write_bytes(b"x" * 5000)
    first = video_id_for(Source("file", str(f)))
    assert first == video_id_for(Source("file", str(f)))
    assert len(first) == 12
    f.write_bytes(b"x" * 5000 + b"more")
    assert video_id_for(Source("file", str(f))) != first
    g = tmp_path / "b.mp4"
    g.write_bytes(b"x" * 5000)
    assert video_id_for(Source("file", str(g))) != first


def test_same_size_different_middle_bytes_still_new_id_via_mtime(tmp_path: Path) -> None:
    f = tmp_path / "a.mp4"
    f.write_bytes(b"a" * 10_000)
    first = video_id_for(Source("file", str(f)))
    f.write_bytes(b"b" * 10_000)
    os.utime(f, ns=(1, 2_000_000_000))
    assert video_id_for(Source("file", str(f))) != first


def test_url_tracking_params_and_fragment_ignored() -> None:
    base = video_id_for(Source("url", "https://www.youtube.com/watch?v=abc123"))
    noisy = "https://WWW.youtube.com/watch?utm_source=x&v=abc123&si=zzz&fbclid=1#t=30"
    assert video_id_for(Source("url", noisy)) == base
    assert video_id_for(Source("url", "https://www.youtube.com/watch?v=other")) != base


def test_save_load_round_trip(store: Store) -> None:
    rec = make_record()
    store.save_record(rec)
    assert store.load_record(rec.video_id) == rec
    assert [r.video_id for r in store.list_records()] == [rec.video_id]


def test_save_is_atomic_on_crash(store: Store, monkeypatch: pytest.MonkeyPatch) -> None:
    rec = make_record()
    store.save_record(rec)

    def boom(*_a: object, **_k: object) -> None:
        raise OSError("disk exploded")

    monkeypatch.setattr("video_lens.store.os.replace", boom)
    with pytest.raises(OSError):
        store.save_record(replace(rec, warnings=("changed",)))
    monkeypatch.undo()
    assert store.load_record(rec.video_id).warnings == rec.warnings
    assert not list(store.video_dir(rec.video_id).glob("*.tmp*"))


def test_corrupt_record_is_treated_as_missing(store: Store) -> None:
    rec = make_record()
    store.save_record(rec)
    (store.video_dir(rec.video_id) / "record.json").write_text("{not json")
    with pytest.raises(NotFound):
        store.load_record(rec.video_id)
    assert store.list_records() == []
    assert list(store.root.glob(f"{rec.video_id}.stale-*"))


def test_schema_mismatch_is_treated_as_missing(store: Store) -> None:
    rec = make_record(schema=SCHEMA_VERSION + 1)
    store.save_record(rec)
    with pytest.raises(NotFound):
        store.load_record(rec.video_id)


def test_malformed_ids_are_rejected(store: Store) -> None:
    for bad in ("../etc", "short", "ZZZZZZZZZZZZ", "abc123abc123/../x", ""):
        with pytest.raises(NotFound):
            store.load_record(bad)
        with pytest.raises(NotFound):
            store.video_dir(bad)


def test_unknown_id_raises_not_found(store: Store) -> None:
    with pytest.raises(NotFound):
        store.load_record("0123456789ab")


def test_lock_serializes_threads(store: Store) -> None:
    active = 0
    peak = 0
    guard = threading.Lock()

    def work() -> None:
        nonlocal active, peak
        with store.lock("abc123abc123"):
            with guard:
                active += 1
                peak = max(peak, active)
            time.sleep(0.05)
            with guard:
                active -= 1

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak == 1


def test_delete_removes_directory_and_reports(store: Store) -> None:
    rec = make_record()
    store.save_record(rec)
    assert store.delete(rec.video_id) is True
    assert store.delete(rec.video_id) is False
    assert store.list_records() == []


def test_evict_removes_oldest_until_under_budget_but_keeps_pinned(store: Store) -> None:
    ids = ["aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc"]
    for i, vid in enumerate(ids):
        store.save_record(make_record(vid))
        (store.video_dir(vid) / "source.mp4").write_bytes(b"0" * 1000)
        marker = store.video_dir(vid) / ".last_used"
        marker.touch()
        os.utime(marker, (1000 + i, 1000 + i))
    removed = store.evict(max_bytes=1500, keep=frozenset({"aaaaaaaaaaaa"}))
    assert removed == ["bbbbbbbbbbbb", "cccccccccccc"]
    assert [r.video_id for r in store.list_records()] == ["aaaaaaaaaaaa"]


def test_evict_is_a_noop_under_budget_and_clears_stale_dirs(store: Store) -> None:
    store.save_record(make_record())
    (store.root / "abc123abc123.stale-1").mkdir()
    (store.root / "abc123abc123.stale-1" / "junk").write_bytes(b"x" * 10)
    assert store.evict(max_bytes=10**9) == []
    assert not (store.root / "abc123abc123.stale-1").exists()
    assert len(store.list_records()) == 1


def test_named_lock_is_independent_of_default_lock(tmp_path: Path) -> None:
    store = Store(tmp_path)
    got = threading.Event()
    with store.lock("abc123abc123"):
        def other() -> None:
            with store.lock("abc123abc123", "index"):
                got.set()

        t = threading.Thread(target=other)
        t.start()
        assert got.wait(2.0)
        t.join()


def test_named_lock_rejects_bad_name(tmp_path: Path) -> None:
    with pytest.raises(InvalidArgument), Store(tmp_path).lock("abc123abc123", "../x"):
        pass


def test_delete_removes_named_locks(tmp_path: Path) -> None:
    store = Store(tmp_path)
    with store.lock("abc123abc123", "index"):
        pass
    assert (tmp_path / "abc123abc123.index.lock").exists()
    store.delete("abc123abc123")
    assert not list(tmp_path.glob("abc123abc123*.lock"))
