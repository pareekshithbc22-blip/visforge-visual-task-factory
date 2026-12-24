"""Keeps everything VisForge saves (keys, tasks, images, rankings, reports) when the server restarts.

Free hosts such as Render erase local files on every restart. When DATABASE_URL points to a Postgres
database, the outputs folder is copied there after each change and brought back at startup. Without
DATABASE_URL nothing happens and VisForge works from local files only, as before.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
import tempfile
import threading
import time
from pathlib import Path

log = logging.getLogger("visforge.cloud_store")

SYNC_SECONDS = 15
MB = 1024 * 1024
RESTORE_LIMIT = 150 * MB  # newest batches brought back at startup, to keep starting quick
STORE_LIMIT = 800 * MB  # above this the oldest batches are removed (Neon's free plan holds 1 GB)

TABLE = """CREATE TABLE IF NOT EXISTS visforge_files (
    path TEXT PRIMARY KEY, data BYTEA NOT NULL, size BIGINT NOT NULL, mtime_ns BIGINT NOT NULL)"""
UPSERT = """INSERT INTO visforge_files (path, data, size, mtime_ns) VALUES (%s, %s, %s, %s)
    ON CONFLICT (path) DO UPDATE SET data = excluded.data, size = excluded.size, mtime_ns = excluded.mtime_ns"""


class CloudStore:
    def __init__(self, url: str, output_root: Path, db_path: Path):
        self.url = url
        output_root = Path(output_root)
        self.root = output_root.parent if output_root.name == "batches" else output_root  # the whole outputs folder
        self.db_path = Path(db_path)
        self.state = "off"  # off, permanent or error
        self._known: dict[str, tuple[int, int]] = {}
        self._db_digest = ""
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ---------- helpers ----------

    def _connect(self):
        import psycopg

        return psycopg.connect(self.url, connect_timeout=15, prepare_threshold=None)

    @staticmethod
    def _group(path: str) -> str:
        """Pictures and answers of one batch belong together: batches/<id>/... Small reports have no group."""
        parts = path.split("/")
        return "/".join(parts[:2]) if len(parts) > 2 and parts[1] != "missions" else ""

    def _target(self, path: str) -> Path | None:
        if path == "visforge.db":
            return self.db_path
        target = (self.root / path).resolve()
        return target if target.is_relative_to(self.root.resolve()) else None

    def _local_files(self) -> dict[str, tuple[int, int]]:
        found = {}
        for file in self.root.rglob("*"):
            try:
                if file.is_file() and file.suffix not in {".db", ".db-wal", ".db-shm", ".tmp"}:
                    info = file.stat()
                    found[file.relative_to(self.root).as_posix()] = (info.st_mtime_ns, info.st_size)
            except FileNotFoundError:
                continue
        return found

    def _database_copy(self) -> bytes:
        """A complete copy, even while another request is writing."""
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "copy.db"
            source, copy = sqlite3.connect(str(self.db_path), timeout=15), sqlite3.connect(str(target))
            try:
                source.backup(copy)
            finally:
                copy.close()
                source.close()
            return target.read_bytes()

    # ---------- start: bring everything back ----------

    def restore(self, attempts: int = 4) -> None:
        if not self.url:
            return
        for attempt in range(1, attempts + 1):
            try:
                count = self._restore_once()
                self.state = "permanent"
                log.warning("Permanent storage is on. %s saved file(s) brought back.", count)
                return
            except Exception as exc:  # the driver has many error types
                log.warning("Permanent storage did not answer (try %s): %s", attempt, type(exc).__name__)
                if attempt < attempts:
                    time.sleep(3 * attempt)
        # Saving now could overwrite the good copy with an empty one, so nothing is saved until the next start.
        self.state = "error"
        log.error("Permanent storage is unavailable. This run uses temporary files. Saved data was not touched.")

    def _restore_once(self) -> int:
        with self._connect() as db:
            db.execute(TABLE)
            rows = db.execute("SELECT path, size, mtime_ns FROM visforge_files").fetchall()
            newest: dict[str, int] = {}
            total: dict[str, int] = {}
            for path, size, mtime in rows:
                group = self._group(path)
                newest[group] = max(newest.get(group, 0), mtime)
                total[group] = total.get(group, 0) + size
            wanted, used = {""}, 0
            for group in sorted((g for g in newest if g), key=lambda g: newest[g], reverse=True):
                used += total[group]
                if used > RESTORE_LIMIT and len(wanted) > 1:
                    break
                wanted.add(group)
            count = 0
            for path, _, mtime in rows:
                target = self._target(path)
                if target is None or self._group(path) not in wanted:
                    continue
                data = bytes(db.execute("SELECT data FROM visforge_files WHERE path = %s", (path,)).fetchone()[0])
                target.parent.mkdir(parents=True, exist_ok=True)
                if path == "visforge.db":
                    for extra in ("-wal", "-shm"):
                        Path(f"{target}{extra}").unlink(missing_ok=True)
                    self._db_digest = hashlib.sha256(data).hexdigest()
                target.write_bytes(data)
                os.utime(target, ns=(mtime, mtime))
                if path != "visforge.db":
                    info = target.stat()
                    self._known[path] = (info.st_mtime_ns, info.st_size)
                count += 1
        return count

    # ---------- while running: save changes ----------

    def save(self) -> bool:
        """Copy whatever changed. Returns False if it could not be saved."""
        if self.state != "permanent":
            return False
        with self._lock:
            try:
                return self._save_changes()
            except Exception as exc:
                log.warning("Saving to permanent storage failed and will be tried again: %s", type(exc).__name__)
                return False

    def _save_changes(self) -> bool:
        local = self._local_files()
        changed = [path for path, stamp in local.items() if self._known.get(path) != stamp]
        gone = [path for path in self._known if path not in local]
        data = self._database_copy() if self.db_path.exists() else b""
        digest = hashlib.sha256(data).hexdigest()
        if not changed and not gone and (not data or digest == self._db_digest):
            return True
        with self._connect() as db:
            for path in changed:
                try:
                    content = self._target(path).read_bytes()
                except FileNotFoundError:
                    continue
                db.execute(UPSERT, (path, content, len(content), local[path][0]))
            for path in gone:
                db.execute("DELETE FROM visforge_files WHERE path = %s", (path,))
            if data and digest != self._db_digest:
                db.execute(UPSERT, ("visforge.db", data, len(data), time.time_ns()))
            if changed:
                self._drop_oldest(db)
        # Remembered only now, after the database has confirmed the whole change.
        for path in changed:
            self._known[path] = local[path]
        for path in gone:
            self._known.pop(path, None)
        self._db_digest = digest
        return True

    def _drop_oldest(self, db) -> None:
        groups: dict[str, list] = {}
        for path, size, mtime in db.execute("SELECT path, size, mtime_ns FROM visforge_files").fetchall():
            entry = groups.setdefault(self._group(path), [0, 0, []])
            entry[0] += size
            entry[1] = max(entry[1], mtime)
            entry[2].append(path)
        used = sum(entry[0] for entry in groups.values())
        oldest = sorted((name for name in groups if name), key=lambda name: groups[name][1])
        for batch in oldest[:-1]:
            if used <= STORE_LIMIT:
                break
            for path in groups[batch][2]:
                db.execute("DELETE FROM visforge_files WHERE path = %s", (path,))
            used -= groups[batch][0]
            log.warning("Permanent storage is nearly full. The oldest batch, %s, was removed from it.", batch)

    def start(self) -> None:
        if self.state != "permanent":
            return

        def loop() -> None:
            while not self._stop.wait(SYNC_SECONDS):
                self.save()

        self._thread = threading.Thread(target=loop, name="cloud-store", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=10)
        self.save()
