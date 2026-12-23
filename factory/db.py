"""Persistent SQLite storage vault for VisForge API keys, tasks, evaluations, and rankings."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

DEFAULT_DB_PATH = Path("outputs/visforge.db")


def resolve_db_path(output_root: Path | str | None = None, db_path: Path | str | None = None) -> Path:
    """Resolve the SQLite database path cleanly for production and isolated tests."""
    if db_path is not None:
        return Path(db_path)
    env_db = os.getenv("VISFORGE_DB_PATH", "").strip()
    if env_db:
        return Path(env_db)
    if output_root is not None:
        root_p = Path(output_root)
        if root_p.name == "batches":
            return root_p.parent / "visforge.db"
        return root_p / "visforge.db"
    return DEFAULT_DB_PATH


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(output_root: Path | str | None = None, db_path: Path | str | None = None) -> Path:
    """Create SQLite tables if they do not exist and return the resolved DB path."""
    path = resolve_db_path(output_root=output_root, db_path=db_path)
    with _connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS api_keys (
                provider TEXT PRIMARY KEY,
                env_var TEXT NOT NULL DEFAULT '',
                api_key TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tasks (
                batch_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                family TEXT NOT NULL,
                difficulty TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                validation_passed INTEGER NOT NULL,
                image_path TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (batch_id, task_id)
            );

            CREATE TABLE IF NOT EXISTS eval_results (
                batch_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                model_id TEXT NOT NULL,
                provider TEXT NOT NULL DEFAULT '',
                model_answer TEXT NOT NULL,
                is_correct INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'ok',
                latency_ms REAL NOT NULL,
                evaluated_at TEXT NOT NULL,
                PRIMARY KEY (batch_id, task_id, model_id)
            );

            CREATE TABLE IF NOT EXISTS ranking_snapshots (
                batch_id TEXT NOT NULL,
                cycle INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                trigger TEXT NOT NULL,
                total_tasks INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (batch_id, cycle)
            );

            CREATE TABLE IF NOT EXISTS mode_ranking_snapshots (
                batch_id TEXT NOT NULL,
                mode TEXT NOT NULL,
                cycle INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                trigger TEXT NOT NULL,
                total_tasks INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (batch_id, mode, cycle)
            );

            CREATE TABLE IF NOT EXISTS verified_models (
                provider TEXT NOT NULL,
                model_id TEXT NOT NULL,
                ready INTEGER NOT NULL,
                status_reason TEXT NOT NULL DEFAULT '',
                probed_at TEXT NOT NULL,
                PRIMARY KEY (provider, model_id)
            );

            CREATE TABLE IF NOT EXISTS app_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS app_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS discovery_windows (
                batch_id TEXT NOT NULL,
                window_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (batch_id, window_id)
            );
            """
        )
        conn.commit()
    return path


def save_api_keys(
    keys: dict[str, str],
    env_var_map: dict[str, str],
    openai_base_url: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, str]:
    """Persist provider API keys to SQLite and synchronize process environment variables."""
    path = init_db(db_path=db_path)
    now = datetime.now(timezone.utc).isoformat()
    with _connect(path) as conn:
        for provider, raw_val in (keys or {}).items():
            clean_val = (raw_val or "").strip()
            env_var = env_var_map.get(provider, "")
            if clean_val:
                conn.execute(
                    """
                    INSERT INTO api_keys (provider, env_var, api_key, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(provider) DO UPDATE SET
                        env_var = excluded.env_var,
                        api_key = excluded.api_key,
                        updated_at = excluded.updated_at
                    """,
                    (provider, env_var, clean_val, now),
                )
                if env_var:
                    os.environ[env_var] = clean_val
            else:
                conn.execute("DELETE FROM api_keys WHERE provider = ?", (provider,))
                if env_var and env_var in os.environ:
                    del os.environ[env_var]

        if openai_base_url is not None:
            clean_url = openai_base_url.strip()
            if clean_url:
                conn.execute(
                    """
                    INSERT INTO api_keys (provider, env_var, api_key, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(provider) DO UPDATE SET
                        env_var = excluded.env_var,
                        api_key = excluded.api_key,
                        updated_at = excluded.updated_at
                    """,
                    ("__openai_base_url__", "OPENAI_BASE_URL", clean_url, now),
                )
                os.environ["OPENAI_BASE_URL"] = clean_url
            else:
                conn.execute("DELETE FROM api_keys WHERE provider = '__openai_base_url__'")
                os.environ.pop("OPENAI_BASE_URL", None)
        conn.commit()

    return load_api_keys(db_path=path)


def load_api_keys(db_path: Path | str | None = None) -> dict[str, str]:
    """Read stored provider -> api_key map from SQLite."""
    path = init_db(db_path=db_path)
    with _connect(path) as conn:
        rows = conn.execute("SELECT provider, api_key FROM api_keys").fetchall()
    return {str(r["provider"]): str(r["api_key"]) for r in rows if r["api_key"]}


def hydrate_env_from_db(
    env_var_map: dict[str, str],
    db_path: Path | str | None = None,
) -> int:
    """Populate os.environ from persisted SQLite keys on server startup."""
    path = init_db(db_path=db_path)
    count = 0
    with _connect(path) as conn:
        rows = conn.execute("SELECT provider, env_var, api_key FROM api_keys").fetchall()
    for row in rows:
        prov = str(row["provider"])
        val = str(row["api_key"]).strip()
        if not val:
            continue
        env_var = str(row["env_var"] or env_var_map.get(prov, "")).strip()
        if env_var:
            os.environ[env_var] = val
            count += 1
    return count


def record_batch_tasks(
    batch_id: str,
    summaries: Iterable[Any],
    output_root: Path | str,
    created_at: str | None = None,
    db_path: Path | str | None = None,
) -> None:
    """Persist generated tasks and Q&As to SQLite."""
    path = init_db(output_root=output_root, db_path=db_path)
    now = created_at or datetime.now(timezone.utc).isoformat()
    root = Path(output_root)
    with _connect(path) as conn:
        for s in summaries:
            fam = s.family.value if hasattr(s.family, "value") else str(s.family)
            diff = s.difficulty.value if hasattr(s.difficulty, "value") else str(s.difficulty)
            img_path = str(root / batch_id / s.task_id / "image.png")
            conn.execute(
                """
                INSERT INTO tasks (
                    batch_id, task_id, family, difficulty, question, answer,
                    validation_passed, image_path, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(batch_id, task_id) DO UPDATE SET
                    family = excluded.family,
                    difficulty = excluded.difficulty,
                    question = excluded.question,
                    answer = excluded.answer,
                    validation_passed = excluded.validation_passed,
                    image_path = excluded.image_path
                """,
                (batch_id, s.task_id, fam, diff, s.question, s.answer, 1 if s.passed else 0, img_path, now),
            )
        conn.commit()


def record_eval_results(
    batch_id: str,
    results: Iterable[Any],
    evaluated_at: str,
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
) -> None:
    """Persist Green/Red per-question evaluation verdicts to SQLite."""
    path = init_db(output_root=output_root, db_path=db_path)
    with _connect(path) as conn:
        for r in results:
            conn.execute(
                """
                INSERT INTO eval_results (
                    batch_id, task_id, model_id, provider, model_answer,
                    is_correct, status, latency_ms, evaluated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(batch_id, task_id, model_id) DO UPDATE SET
                    provider = excluded.provider,
                    model_answer = excluded.model_answer,
                    is_correct = excluded.is_correct,
                    status = excluded.status,
                    latency_ms = excluded.latency_ms,
                    evaluated_at = excluded.evaluated_at
                """,
                (
                    batch_id,
                    r.task_id,
                    r.model,
                    getattr(r, "provider", ""),
                    r.model_answer,
                    1 if r.is_correct else 0,
                    getattr(r, "status", "ok"),
                    float(getattr(r, "latency_ms", 0.0)),
                    evaluated_at,
                ),
            )
        conn.commit()


def record_ranking_snapshot(
    batch_id: str,
    snapshot: dict[str, Any],
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
    mode: str = "live",
) -> None:
    """Persist cumulative model ranking snapshot to SQLite (mode-isolated)."""
    clean_mode = "manual" if str(mode).lower() == "manual" else "live"
    path = init_db(output_root=output_root, db_path=db_path)
    with _connect(path) as conn:
        conn.execute(
            """
            INSERT INTO mode_ranking_snapshots (
                batch_id, mode, cycle, timestamp, trigger, total_tasks, payload_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(batch_id, mode, cycle) DO UPDATE SET
                timestamp = excluded.timestamp,
                trigger = excluded.trigger,
                total_tasks = excluded.total_tasks,
                payload_json = excluded.payload_json
            """,
            (
                batch_id,
                clean_mode,
                int(snapshot["cycle"]),
                str(snapshot.get("timestamp", "")),
                str(snapshot.get("trigger", "")),
                int(snapshot.get("total_tasks", 0)),
                json.dumps(snapshot),
            ),
        )
        if clean_mode == "live":
            conn.execute(
                """
                INSERT INTO ranking_snapshots (
                    batch_id, cycle, timestamp, trigger, total_tasks, payload_json
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(batch_id, cycle) DO UPDATE SET
                    timestamp = excluded.timestamp,
                    trigger = excluded.trigger,
                    total_tasks = excluded.total_tasks,
                    payload_json = excluded.payload_json
                """,
                (
                    batch_id,
                    int(snapshot["cycle"]),
                    str(snapshot.get("timestamp", "")),
                    str(snapshot.get("trigger", "")),
                    int(snapshot.get("total_tasks", 0)),
                    json.dumps(snapshot),
                ),
            )
        conn.commit()


def get_ranking_snapshots(
    batch_id: str,
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
    mode: str | None = None,
) -> list[dict[str, Any]]:
    path = init_db(output_root=output_root, db_path=db_path)
    with _connect(path) as conn:
        if mode is not None:
            clean_mode = "manual" if str(mode).lower() == "manual" else "live"
            rows = conn.execute(
                "SELECT payload_json FROM mode_ranking_snapshots WHERE batch_id = ? AND mode = ? ORDER BY cycle ASC",
                (batch_id, clean_mode),
            ).fetchall()
            if not rows and clean_mode == "live":
                rows = conn.execute(
                    "SELECT payload_json FROM ranking_snapshots WHERE batch_id = ? ORDER BY cycle ASC",
                    (batch_id,),
                ).fetchall()
        else:
            rows = conn.execute(
                "SELECT payload_json FROM mode_ranking_snapshots WHERE batch_id = ? ORDER BY mode ASC, cycle ASC",
                (batch_id,),
            ).fetchall()
            if not rows:
                rows = conn.execute(
                    "SELECT payload_json FROM ranking_snapshots WHERE batch_id = ? ORDER BY cycle ASC",
                    (batch_id,),
                ).fetchall()
    out = []
    for row in rows:
        try:
            out.append(json.loads(row["payload_json"]))
        except Exception:
            continue
    return out


def get_verified_models(
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Return cached silent health-probe verdicts keyed by (provider, model_id)."""
    path = init_db(output_root=output_root, db_path=db_path)
    with _connect(path) as conn:
        rows = conn.execute(
            "SELECT provider, model_id, ready, status_reason, probed_at FROM verified_models"
        ).fetchall()
    return {
        (str(r["provider"]), str(r["model_id"])): {
            "provider": str(r["provider"]),
            "model_id": str(r["model_id"]),
            "ready": bool(r["ready"]),
            "status_reason": str(r["status_reason"] or ""),
            "probed_at": str(r["probed_at"] or ""),
            "probed": True,
        }
        for r in rows
    }


def save_verified_models(
    entries: list[dict[str, Any]],
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
) -> None:
    """Persist health-probe status for discovered/static models into SQLite."""
    if not entries:
        return
    path = init_db(output_root=output_root, db_path=db_path)
    with _connect(path) as conn:
        for item in entries:
            provider = str(item.get("provider", "")).strip().lower()
            model_id = str(item.get("model_id", "")).strip()
            if not provider or not model_id:
                continue
            ready = 1 if item.get("ready") else 0
            reason = str(item.get("status_reason", ""))[:300]
            probed_at = str(item.get("probed_at", "")).strip()
            conn.execute(
                """
                INSERT INTO verified_models (provider, model_id, ready, status_reason, probed_at)
                VALUES (?, ?, ?, ?, COALESCE(NULLIF(?, ''), datetime('now')))
                ON CONFLICT(provider, model_id) DO UPDATE SET
                    ready = excluded.ready,
                    status_reason = excluded.status_reason,
                    probed_at = excluded.probed_at
                """,
                (provider, model_id, ready, reason, probed_at),
            )
        conn.commit()


def clear_verified_models(
    providers: list[str] | None = None,
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Invalidate cached health-probe statuses (all or for specific providers when keys change)."""
    path = init_db(output_root=output_root, db_path=db_path)
    with _connect(path) as conn:
        if providers:
            clean = [str(p).strip().lower() for p in providers if str(p).strip()]
            if not clean:
                return 0
            placeholders = ",".join("?" for _ in clean)
            cur = conn.execute(
                f"DELETE FROM verified_models WHERE provider IN ({placeholders})",
                tuple(clean),
            )
        else:
            cur = conn.execute("DELETE FROM verified_models")
        conn.commit()
    return int(cur.rowcount or 0)


def sync_probe_cache_version(
    version: str,
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """Clear stale verified_models cache if probe engine version changed; returns True if cleared."""
    path = init_db(output_root=output_root, db_path=db_path)
    with _connect(path) as conn:
        row = conn.execute("SELECT value FROM app_meta WHERE key = 'probe_cache_version'").fetchone()
        prev_ver = str(row["value"]) if row else ""
        if prev_ver == str(version):
            return False
        conn.execute("DELETE FROM verified_models")
        conn.execute(
            """
            INSERT INTO app_meta (key, value) VALUES ('probe_cache_version', ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (str(version),),
        )
        conn.commit()
    return True


def get_batch_tasks(
    batch_id: str,
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    path = init_db(output_root=output_root, db_path=db_path)
    with _connect(path) as conn:
        rows = conn.execute(
            "SELECT * FROM tasks WHERE batch_id = ? ORDER BY task_id ASC",
            (batch_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_batch_eval_results(
    batch_id: str,
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    path = init_db(output_root=output_root, db_path=db_path)
    with _connect(path) as conn:
        rows = conn.execute(
            "SELECT * FROM eval_results WHERE batch_id = ? ORDER BY task_id ASC, model_id ASC",
            (batch_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def record_discovery_window(
    batch_id: str,
    window: dict[str, Any],
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Persist a 15-minute Model Discovery Window snapshot to SQLite."""
    path = init_db(output_root=output_root, db_path=db_path)
    with _connect(path) as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(window_id), 0) AS max_id FROM discovery_windows WHERE batch_id = ?",
            (batch_id,),
        ).fetchone()
        win_id = int(window.get("window_id") or ((int(row["max_id"]) if row else 0) + 1))
        entry = {**window, "window_id": win_id}
        conn.execute(
            """
            INSERT INTO discovery_windows (batch_id, window_id, timestamp, payload_json)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(batch_id, window_id) DO UPDATE SET
                timestamp = excluded.timestamp,
                payload_json = excluded.payload_json
            """,
            (batch_id, win_id, str(entry.get("timestamp", "")), json.dumps(entry)),
        )
        conn.commit()
    return entry


def get_discovery_windows(
    batch_id: str,
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    path = init_db(output_root=output_root, db_path=db_path)
    with _connect(path) as conn:
        rows = conn.execute(
            "SELECT payload_json FROM discovery_windows WHERE batch_id = ? ORDER BY window_id ASC",
            (batch_id,),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        try:
            out.append(json.loads(row["payload_json"]))
        except Exception:
            continue
    return out


def clear_batch_eval_data(
    batch_id: str,
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
    scope: str = "all",
) -> dict[str, int]:
    """Delete persisted evaluation verdicts and ranking snapshots for a batch while preserving tasks & API keys."""
    clean_scope = str(scope or "all").lower()
    path = init_db(output_root=output_root, db_path=db_path)
    with _connect(path) as conn:
        eval_deleted = 0
        rank_deleted = 0
        if clean_scope in ("live", "manual"):
            cur_m = conn.execute(
                "DELETE FROM mode_ranking_snapshots WHERE batch_id = ? AND mode = ?",
                (batch_id, clean_scope),
            )
            rank_deleted += int(cur_m.rowcount or 0)
            if clean_scope == "live":
                cur_l = conn.execute("DELETE FROM ranking_snapshots WHERE batch_id = ?", (batch_id,))
                cur_w = conn.execute("DELETE FROM discovery_windows WHERE batch_id = ?", (batch_id,))
                rank_deleted += int(cur_l.rowcount or 0) + int(cur_w.rowcount or 0)
        else:
            eval_cur = conn.execute("DELETE FROM eval_results WHERE batch_id = ?", (batch_id,))
            rank_cur = conn.execute("DELETE FROM ranking_snapshots WHERE batch_id = ?", (batch_id,))
            mode_cur = conn.execute("DELETE FROM mode_ranking_snapshots WHERE batch_id = ?", (batch_id,))
            win_cur = conn.execute("DELETE FROM discovery_windows WHERE batch_id = ?", (batch_id,))
            eval_deleted = int(eval_cur.rowcount or 0)
            rank_deleted = int(rank_cur.rowcount or 0) + int(mode_cur.rowcount or 0) + int(win_cur.rowcount or 0)
        conn.commit()
    return {
        "deleted_eval_results": eval_deleted,
        "deleted_ranking_snapshots": rank_deleted,
    }


def get_vault_stats(
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, int]:
    """Return record counts across all 4 SQLite tables."""
    path = init_db(output_root=output_root, db_path=db_path)
    with _connect(path) as conn:
        keys_cnt = conn.execute("SELECT COUNT(*) FROM api_keys WHERE provider != '__openai_base_url__'").fetchone()[0]
        tasks_cnt = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
        evals_cnt = conn.execute("SELECT COUNT(*) FROM eval_results").fetchone()[0]
        ranks_cnt = conn.execute("SELECT COUNT(*) FROM ranking_snapshots").fetchone()[0]
    return {
        "api_keys": int(keys_cnt),
        "tasks": int(tasks_cnt),
        "eval_results": int(evals_cnt),
        "ranking_snapshots": int(ranks_cnt),
    }


def get_app_state(
    key: str,
    default: str | None = None,
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
) -> str | None:
    """Read a persistent key from the SQLite app_state table."""
    path = init_db(output_root=output_root, db_path=db_path)
    with _connect(path) as conn:
        row = conn.execute("SELECT value FROM app_state WHERE key = ?", (str(key),)).fetchone()
    return str(row["value"]) if row else default


def set_app_state(
    key: str,
    value: Any,
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
) -> None:
    """Persist an arbitrary string/JSON value into SQLite app_state."""
    path = init_db(output_root=output_root, db_path=db_path)
    now = datetime.now(timezone.utc).isoformat()
    val_str = value if isinstance(value, str) else json.dumps(value)
    with _connect(path) as conn:
        conn.execute(
            """
            INSERT INTO app_state (key, value, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = excluded.updated_at
            """,
            (str(key), val_str, now),
        )
        conn.commit()


def get_cycle_counter(
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Return the persistent autonomous Phase #N counter (defaults to 0)."""
    raw = get_app_state("cycle_counter", default="0", output_root=output_root, db_path=db_path)
    try:
        return max(0, int(raw or 0))
    except (TypeError, ValueError):
        return 0


def increment_cycle_counter(
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Atomically increment and persist cycle_counter in SQLite app_state."""
    path = init_db(output_root=output_root, db_path=db_path)
    now = datetime.now(timezone.utc).isoformat()
    with _connect(path) as conn:
        row = conn.execute("SELECT value FROM app_state WHERE key = 'cycle_counter'").fetchone()
        try:
            cur = max(0, int(row["value"])) if row else 0
        except (TypeError, ValueError):
            cur = 0
        nxt = cur + 1
        conn.execute(
            """
            INSERT INTO app_state (key, value, updated_at) VALUES ('cycle_counter', ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
            """,
            (str(nxt), now),
        )
        conn.commit()
    return nxt


def get_previous_cycle_ranking(
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Return the single immediately preceding cycle's ranking snapshot (Cycle N-1 ONLY)."""
    raw = get_app_state("previous_cycle_ranking", default=None, output_root=output_root, db_path=db_path)
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def get_current_cycle_ranking(
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Return the most recent completed current cycle ranking snapshot stored in app_state."""
    raw = get_app_state("current_cycle_ranking", default=None, output_root=output_root, db_path=db_path)
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def get_skill_rows(
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
    model_id: str | None = None,
    include_agent: bool = False,
) -> list[dict[str, Any]]:
    """Answered questions per model x family x difficulty across all cycles (validated images only).

    Agent missions aim at weak spots on purpose, so they are left out unless asked for.
    """
    path = init_db(output_root=output_root, db_path=db_path)
    query = """
        SELECT e.model_id, MAX(e.provider) AS provider, t.family, t.difficulty,
               COUNT(*) AS asked, SUM(e.is_correct) AS correct
        FROM eval_results e
        JOIN tasks t ON t.batch_id = e.batch_id AND t.task_id = e.task_id
        WHERE e.status = 'ok' AND t.validation_passed = 1 AND e.batch_id != 'manual_custom_tasks'
    """
    args: list[Any] = []
    if not include_agent:
        query += " AND e.batch_id NOT LIKE 'agent\\_%' ESCAPE '\\'"
    if model_id:
        query += " AND e.model_id = ?"
        args.append(model_id)
    query += " GROUP BY e.model_id, t.family, t.difficulty ORDER BY e.model_id, t.family, t.difficulty"
    with _connect(path) as conn:
        rows = conn.execute(query, args).fetchall()
    return [dict(r) for r in rows]


def list_extra_api_keys(
    known_providers: Iterable[str],
    output_root: Path | str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return user-added extra API key providers saved in SQLite."""
    known = {str(p).strip().lower() for p in known_providers}
    known.add("__openai_base_url__")
    known.add("cloudflare_account_id")
    path = init_db(output_root=output_root, db_path=db_path)
    with _connect(path) as conn:
        rows = conn.execute(
            "SELECT provider, env_var, api_key, updated_at FROM api_keys ORDER BY provider ASC"
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        prov = str(r["provider"]).strip()
        if prov.lower() in known or not str(r["api_key"] or "").strip():
            continue
        out.append(
            {
                "provider": prov,
                "env_var": str(r["env_var"] or ""),
                "configured": True,
                "updated_at": str(r["updated_at"] or ""),
            }
        )
    return out
