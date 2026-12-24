"""Permanent storage. The tests with a real Postgres run only when VISFORGE_TEST_DATABASE_URL is set."""

import os

import pytest

from factory.cloud_store import CloudStore
from factory.db import load_api_keys, save_api_keys

URL = os.getenv("VISFORGE_TEST_DATABASE_URL", "")
needs_postgres = pytest.mark.skipif(not URL, reason="needs a Postgres database")


def server(tmp_path, name, url=URL):
    """A server that starts with an empty disk, as Render does after every restart."""
    root = tmp_path / name / "outputs" / "batches"
    root.mkdir(parents=True)
    return CloudStore(url, root, root.parent / "visforge.db"), root


@pytest.fixture
def clean():
    import psycopg
    with psycopg.connect(URL) as db:
        db.execute("DROP TABLE IF EXISTS visforge_files")


def test_nothing_happens_without_a_database(tmp_path):
    store, _ = server(tmp_path, "a", url="")
    store.restore()
    store.start()
    store.close()
    assert store.state == "off" and store.save() is False


def test_an_unreachable_database_never_stops_the_app_or_saves(tmp_path, monkeypatch):
    monkeypatch.setattr("factory.cloud_store.time.sleep", lambda _: None)
    store, _ = server(tmp_path, "a", url="postgresql://nobody@127.0.0.1:1/none")
    store.restore(attempts=2)
    assert store.state == "error" and store.save() is False


@needs_postgres
def test_everything_survives_a_restart(tmp_path, clean, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    first, root = server(tmp_path, "first")
    first.restore()
    save_api_keys({"gemini": "key-one"}, {"gemini": "GEMINI_API_KEY"}, db_path=first.db_path)
    (root / "batch_1" / "task").mkdir(parents=True)
    (root / "batch_1" / "task" / "image.png").write_bytes(b"\x89PNG picture")
    (root.parent / "agent_runs" / "missions").mkdir(parents=True)
    (root.parent / "agent_runs" / "missions" / "m1.json").write_text("{}")
    assert first.save()

    second, root2 = server(tmp_path, "second")
    second.restore()
    assert second.state == "permanent"
    assert load_api_keys(db_path=second.db_path) == {"gemini": "key-one"}
    assert (root2 / "batch_1" / "task" / "image.png").read_bytes() == b"\x89PNG picture"
    assert (root2.parent / "agent_runs" / "missions" / "m1.json").exists()

    # A new key replaces only its own provider, and a deleted file stays deleted.
    save_api_keys({"gemini": "key-two", "nvidia": "other"}, {}, db_path=second.db_path)
    (root2 / "batch_1" / "task" / "image.png").unlink()
    assert second.save()
    third, root3 = server(tmp_path, "third")
    third.restore()
    assert load_api_keys(db_path=third.db_path) == {"gemini": "key-two", "nvidia": "other"}
    assert not (root3 / "batch_1" / "task" / "image.png").exists()


@needs_postgres
def test_unchanged_data_is_not_sent_again(tmp_path, clean, monkeypatch):
    store, _ = server(tmp_path, "a")
    store.restore()
    save_api_keys({"gemini": "k"}, {}, db_path=store.db_path)
    assert store.save()
    monkeypatch.setattr(store, "_connect", lambda: pytest.fail("connected although nothing changed"))
    assert store.save()


@needs_postgres
def test_limits_remove_and_skip_only_the_oldest_batches(tmp_path, clean, monkeypatch):
    store, root = server(tmp_path, "a")
    store.restore()
    for number in range(4):
        file = root / f"batch_{number}" / "t" / "image.png"
        file.parent.mkdir(parents=True)
        file.write_bytes(b"x" * 100)
        os.utime(file, ns=(number * 10**9 + 1, number * 10**9 + 1))
    monkeypatch.setattr("factory.cloud_store.STORE_LIMIT", 300)
    assert store.save()
    monkeypatch.setattr("factory.cloud_store.RESTORE_LIMIT", 200)
    later, root2 = server(tmp_path, "b")
    later.restore()
    assert sorted(p.name for p in root2.iterdir()) == ["batch_2", "batch_3"]
    # Batches that were not brought back are still in the database.
    assert later.save()
    monkeypatch.setattr("factory.cloud_store.RESTORE_LIMIT", 10**9)
    last, root3 = server(tmp_path, "c")
    last.restore()
    assert sorted(p.name for p in root3.iterdir()) == ["batch_1", "batch_2", "batch_3"]
