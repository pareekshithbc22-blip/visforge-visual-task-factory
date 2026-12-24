"""FastAPI server for VisForge — Adversarial Visual Task Factory & VLM Benchmark Studio."""

from __future__ import annotations

import csv
import io
import json
import os
import random
import tempfile
import threading
import time
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from PIL import Image
from pydantic import BaseModel, Field

from factory.cloud_store import CloudStore
from factory.agent import (
    current_run,
    list_missions,
    load_mission,
    mission_image,
    mission_markdown,
    start_run,
    wilson_interval,
)
from factory.db import (
    resolve_db_path,
    clear_batch_eval_data,
    clear_verified_models,
    get_app_state,
    get_batch_eval_results,
    get_current_cycle_ranking,
    get_cycle_counter,
    get_discovery_windows,
    get_previous_cycle_ranking,
    get_skill_rows,
    get_vault_stats,
    hydrate_env_from_db,
    increment_cycle_counter,
    init_db,
    list_extra_api_keys,
    record_discovery_window,
    save_api_keys,
    set_app_state,
    sync_probe_cache_version,
)
from factory.evaluator import (
    PROBE_ENGINE_VERSION,
    PROVIDER_INFO,
    answers_match,
    collect_and_rank_cycle,
    discover_live_models,
    discover_live_vision_models,
    dispatch_upload_all_models,
    evaluate_batch,
    evaluate_single_task_models,
    evaluate_task_chunk,
    get_active_ready_models,
    get_model_catalog,
    get_provider_key_status,
)
from factory.generators import GENERATOR_REGISTRY
from factory.pipeline import (
    DEFAULT_OUTPUT_ROOT,
    MANUAL_BATCH_ID,
    append_stream_tasks,
    create_manual_prompt_task,
    create_manual_upload_task,
    list_batches,
    load_batch_manifest,
    load_task_package,
    run_batch_pipeline,
)
from factory.schemas import (
    ApiKeysSaveRequest,
    AutonomousCollectRequest,
    AutonomousEvalStepRequest,
    AutonomousPrepRequest,
    AutonomousUploadRequest,
    BatchManifest,
    BenchmarkSummary,
    BoundingBox,
    Difficulty,
    DiscoveryWindowRequest,
    EvalRequest,
    HumanVerifyRequest,
    ManualPromptTaskRequest,
    ModelSpec,
    MutationAuditReport,
    MutationCaseResult,
    ResetEvalRequest,
    StreamAppendRequest,
    StreamEvalRequest,
    TaskConfig,
    TaskPackage,
    VisualFamily,
)
from factory.validator import validate_task

load_dotenv()

APP_ROOT = Path(__file__).resolve().parent
STATIC_DIR = APP_ROOT / "static"
OUTPUT_ROOT = Path(os.getenv("VISFORGE_OUTPUT_ROOT", str(DEFAULT_OUTPUT_ROOT)))
cloud_store = CloudStore(os.getenv("DATABASE_URL", "").strip(), OUTPUT_ROOT, resolve_db_path(output_root=OUTPUT_ROOT))
ENV_VAR_MAP = {k: v["env_var"] for k, v in PROVIDER_INFO.items() if v.get("env_var")}


def _sync_existing_batches_to_db() -> None:
    """Hydrate SQLite vault with any pre-existing batch manifests/rankings on startup."""
    from factory.db import record_batch_tasks, record_eval_results, record_ranking_snapshot
    from factory.schemas import BenchmarkSummary

    init_db(output_root=OUTPUT_ROOT)
    hydrate_env_from_db(ENV_VAR_MAP)
    sync_probe_cache_version(PROBE_ENGINE_VERSION, output_root=OUTPUT_ROOT)
    for manifest in list_batches(output_root=OUTPUT_ROOT):
        record_batch_tasks(
            batch_id=manifest.batch_id,
            summaries=manifest.tasks,
            output_root=OUTPUT_ROOT,
            created_at=manifest.created_at,
        )
        batch_dir = OUTPUT_ROOT / manifest.batch_id
        bench_path = batch_dir / "benchmark_report.json"
        if bench_path.exists():
            try:
                bench = BenchmarkSummary.model_validate_json(bench_path.read_text(encoding="utf-8"))
                record_eval_results(
                    batch_id=manifest.batch_id,
                    results=bench.results,
                    evaluated_at=bench.evaluated_at,
                    output_root=OUTPUT_ROOT,
                )
            except Exception:
                pass
        hist_path = batch_dir / "ranking_history.json"
        if hist_path.exists():
            try:
                hist = json.loads(hist_path.read_text(encoding="utf-8"))
                if isinstance(hist, list):
                    for snap in hist:
                        if isinstance(snap, dict) and "cycle" in snap:
                            record_ranking_snapshot(
                                batch_id=manifest.batch_id,
                                snapshot=snap,
                                output_root=OUTPUT_ROOT,
                            )
            except Exception:
                pass


def ensure_balanced_startup_batch() -> None:
    """Ensure a balanced 25-task batch (across all 11 families x 3 difficulties) exists on startup."""
    _hydrate_autonomous_from_db(OUTPUT_ROOT)
    existing = list_batches(output_root=OUTPUT_ROOT)
    has_balanced = any(
        b.batch_id != MANUAL_BATCH_ID
        and b.total_requested >= 22
        and len(b.family_counts) == len(VisualFamily)
        and len(b.difficulty_counts) == len(Difficulty)
        for b in existing
    )
    if not has_balanced:
        run_batch_pipeline(
            TaskConfig(seed=42, count=25, families=list(VisualFamily)),
            output_root=OUTPUT_ROOT,
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cloud_store.restore()
    _sync_existing_batches_to_db()
    ensure_balanced_startup_batch()
    cloud_store.start()
    yield
    cloud_store.close()


app = FastAPI(
    title="VisForge — Adversarial Visual Task Factory & VLM Benchmark Studio",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
def serve_index() -> HTMLResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found.")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "service": "visforge", "storage": cloud_store.state}


@app.get("/api/config")
def env_config() -> dict:
    status = get_provider_key_status()
    return {
        **status,
        "has_gemini_key": status["configured_map"].get("gemini", False),
        "has_openrouter_key": status["configured_map"].get("openrouter", False),
        "has_nvidia_key": status["configured_map"].get("nvidia", False),
        "has_siliconflow_key": status["configured_map"].get("siliconflow", False),
        "has_zhipu_key": status["configured_map"].get("zhipu", False),
        "extra_keys": list_extra_api_keys(PROVIDER_INFO.keys(), output_root=OUTPUT_ROOT),
        "cycle_counter": get_cycle_counter(output_root=OUTPUT_ROOT),
        "openai_base_url": os.getenv("OPENAI_BASE_URL", "").strip(),
        "vault_stats": get_vault_stats(output_root=OUTPUT_ROOT),
        "readiness_files": {
            "technical_explanation": (APP_ROOT / "TECHNICAL_EXPLANATION.md").exists(),
            "readme": (APP_ROOT / "README.md").exists(),
            "dockerfile": (APP_ROOT / "Dockerfile").exists(),
            "tests": (APP_ROOT / "tests" / "test_factory.py").exists(),
            "sample_outputs": OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir()),
        },
    }


@app.post("/api/config/keys")
def save_env_keys(req: ApiKeysSaveRequest) -> dict:
    """Persist API keys cleanly into local SQLite vault + runtime environment."""
    saved = save_api_keys(
        keys=req.api_keys,
        env_var_map=ENV_VAR_MAP,
        openai_base_url=req.openai_base_url,
    )
    cloud_store.save()
    changed_providers = [
        p.strip().lower()
        for p in (req.api_keys or {}).keys()
        if p and p.strip().lower() not in {"__openai_base_url__", "cloudflare_account_id"}
    ]
    if changed_providers:
        clear_verified_models(providers=changed_providers)
    config_payload = env_config()
    config_payload["saved_providers"] = sorted(
        p for p in saved.keys() if p not in {"__openai_base_url__", "cloudflare_account_id"}
    )
    return config_payload


@app.get("/api/models")
def api_list_models() -> dict:
    return get_model_catalog()


@app.get("/api/models/discover")
def api_discover_models(force: bool = False, force_reprobe: bool = False) -> dict:
    """Query free endpoints and run cached silent 1-image health probes without failing unready models."""
    return discover_live_models(force_reprobe=bool(force or force_reprobe))


@app.post("/api/generate", response_model=BatchManifest)
def api_generate(config: TaskConfig) -> BatchManifest:
    if not config.families:
        raise HTTPException(status_code=400, detail="Select at least one visual family.")
    if not config.difficulties:
        raise HTTPException(status_code=400, detail="Select at least one difficulty.")
    return run_batch_pipeline(config, output_root=OUTPUT_ROOT)


@app.get("/api/tasks/manual")
def api_get_manual_tasks() -> dict:
    """Return all user-created manual tasks (never modified by autonomous cycles)."""
    try:
        manifest = load_batch_manifest(MANUAL_BATCH_ID, output_root=OUTPUT_ROOT)
        return {"batch_id": MANUAL_BATCH_ID, "manifest": manifest.model_dump(mode="json")}
    except FileNotFoundError:
        return {"batch_id": MANUAL_BATCH_ID, "manifest": None}


@app.post("/api/tasks/manual-upload")
async def api_manual_upload_task(
    image: UploadFile = File(...),
    question: str = Form(...),
    expected_answer: str = Form(...),
    reasoning: str = Form(""),
    family: VisualFamily = Form(VisualFamily.spatial_grid),
    difficulty: Difficulty = Form(Difficulty.medium),
) -> dict:
    """Manual Task Creator (Option 1): Upload image + Question & Expected Answer for manual inspection/eval."""
    raw_bytes = await image.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if not (question or "").strip() or not (expected_answer or "").strip():
        raise HTTPException(status_code=400, detail="Question and Expected Answer are required.")
    try:
        manifest, pkg = create_manual_upload_task(
            image_bytes=raw_bytes,
            filename=image.filename or "upload.png",
            question=question,
            expected_answer=expected_answer,
            reasoning=reasoning,
            family=family,
            difficulty=difficulty,
            output_root=OUTPUT_ROOT,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image upload: {exc}") from exc
    return {
        "batch_id": MANUAL_BATCH_ID,
        "manifest": manifest.model_dump(mode="json"),
        "task": pkg.model_dump(mode="json"),
        "image_url": f"/api/batches/{MANUAL_BATCH_ID}/tasks/{pkg.task_id}/image",
    }


@app.post("/api/tasks/manual-prompt")
def api_manual_prompt_task(req: ManualPromptTaskRequest) -> dict:
    """Manual Task Creator (Option 2): Generate a visual + verified Q&A from a user prompt."""
    manifest, pkg = create_manual_prompt_task(
        prompt=req.prompt,
        family=req.family,
        difficulty=req.difficulty,
        seed=req.seed,
        output_root=OUTPUT_ROOT,
    )
    return {
        "batch_id": MANUAL_BATCH_ID,
        "manifest": manifest.model_dump(mode="json"),
        "task": pkg.model_dump(mode="json"),
        "image_url": f"/api/batches/{MANUAL_BATCH_ID}/tasks/{pkg.task_id}/image",
    }


@app.post("/api/batches/{batch_id}/stream")
def api_stream_append(batch_id: str, req: StreamAppendRequest) -> dict:
    try:
        manifest, new_tasks = append_stream_tasks(
            batch_id=batch_id,
            count=req.count,
            families=req.families,
            difficulties=req.difficulties,
            dense_mode=req.dense_mode,
            output_root=OUTPUT_ROOT,
        )
        return {
            "manifest": manifest.model_dump(mode="json"),
            "appended": [t.model_dump(mode="json") for t in new_tasks],
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/batches/{batch_id}/stream-eval")
def api_stream_eval(batch_id: str, req: StreamEvalRequest) -> dict:
    """Simultaneous real-time generate -> validate -> evaluate active Ready models."""
    try:
        prev_manifest = load_batch_manifest(batch_id, output_root=OUTPUT_ROOT)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    unique_seed = int(time.time() * 1000) % 2_000_000_000 + len(prev_manifest.tasks) * 7919
    manifest, new_tasks = append_stream_tasks(
        batch_id=batch_id,
        count=1,
        families=req.families,
        difficulties=req.difficulties,
        dense_mode=req.dense_mode,
        unique_seed=unique_seed,
        output_root=OUTPUT_ROOT,
    )
    new_task = new_tasks[0]
    pkg = load_task_package(batch_id, new_task.task_id, output_root=OUTPUT_ROOT)

    eval_results_out: list[dict] = []
    bench_summary_out: dict | None = None
    active_ready_out: list[dict] = []
    if req.auto_eval:
        if req.sync_to_ready or not req.models:
            active_specs = get_active_ready_models()
            eval_models: list = active_specs
            active_ready_out = [
                {"provider": s.provider, "model_id": s.model_id, "label": s.label}
                for s in active_specs
            ]
        else:
            eval_models = req.models
        task_results, updated_summary = evaluate_single_task_models(
            batch_id=batch_id,
            task_id=new_task.task_id,
            models=eval_models,
            output_root=OUTPUT_ROOT,
            api_keys=req.api_keys,
            openai_base_url=req.openai_base_url,
        )
        eval_results_out = [r.model_dump(mode="json") for r in task_results]
        bench_summary_out = updated_summary.model_dump(mode="json")

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "manifest": manifest.model_dump(mode="json"),
        "task_summary": new_task.model_dump(mode="json"),
        "image_url": f"/api/batches/{batch_id}/tasks/{new_task.task_id}/image",
        "question": pkg.qa.question,
        "expected_answer": pkg.qa.answer,
        "validation": pkg.validation.model_dump(mode="json"),
        "eval_results": eval_results_out,
        "benchmark_summary": bench_summary_out,
        "active_ready_models": active_ready_out,
    }


@app.post("/api/batches/{batch_id}/discovery-window")
def api_run_discovery_window(batch_id: str, req: DiscoveryWindowRequest | None = None) -> dict:
    """15-minute model refresh cycle: re-probe free providers, evaluate all newly Ready models, and record a window snapshot."""
    try:
        prev_manifest = load_batch_manifest(batch_id, output_root=OUTPUT_ROOT)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    r = req or DiscoveryWindowRequest()
    discovery = discover_live_models(
        api_keys=r.api_keys or None,
        force_reprobe=bool(r.force_reprobe),
    )
    active_specs = get_active_ready_models(extra_models=discovery.get("discovered_models"))

    unique_seed = int(time.time() * 1000) % 2_000_000_000 + len(prev_manifest.tasks) * 7919
    manifest, new_tasks = append_stream_tasks(
        batch_id=batch_id,
        count=1,
        families=r.families,
        difficulties=r.difficulties,
        dense_mode=r.dense_mode,
        unique_seed=unique_seed,
        output_root=OUTPUT_ROOT,
    )
    new_task = new_tasks[0]
    pkg = load_task_package(batch_id, new_task.task_id, output_root=OUTPUT_ROOT)

    task_results, updated_summary = evaluate_single_task_models(
        batch_id=batch_id,
        task_id=new_task.task_id,
        models=active_specs,
        output_root=OUTPUT_ROOT,
        api_keys=r.api_keys,
        openai_base_url=r.openai_base_url,
    )
    latest_snap = updated_summary.ranking_history[-1] if updated_summary.ranking_history else {}
    now_iso = datetime.now(timezone.utc).isoformat()
    window_payload = {
        "timestamp": now_iso,
        "task_id": new_task.task_id,
        "total_discovered": discovery.get("total_discovered", 0),
        "ready_count": len(active_specs),
        "active_ready_models": [
            {"provider": s.provider, "model_id": s.model_id, "label": s.label}
            for s in active_specs
        ],
        "rankings": latest_snap.get("models", []),
    }
    saved_window = record_discovery_window(batch_id=batch_id, window=window_payload, output_root=OUTPUT_ROOT)
    windows = get_discovery_windows(batch_id=batch_id, output_root=OUTPUT_ROOT)
    win_path = OUTPUT_ROOT / batch_id / "discovery_windows.json"
    win_path.write_text(json.dumps(windows[-50:], indent=2), encoding="utf-8")

    return {
        "timestamp": now_iso,
        "discovery": discovery,
        "window_snapshot": saved_window,
        "discovery_windows": windows,
        "manifest": manifest.model_dump(mode="json"),
        "task_summary": new_task.model_dump(mode="json"),
        "image_url": f"/api/batches/{batch_id}/tasks/{new_task.task_id}/image",
        "question": pkg.qa.question,
        "expected_answer": pkg.qa.answer,
        "validation": pkg.validation.model_dump(mode="json"),
        "eval_results": [res.model_dump(mode="json") for res in task_results],
        "benchmark_summary": updated_summary.model_dump(mode="json"),
    }


@app.get("/api/batches/{batch_id}/discovery-windows")
def api_get_discovery_windows(batch_id: str) -> dict:
    batch_dir = OUTPUT_ROOT / batch_id
    if not batch_dir.exists() or not (batch_dir / "batch_manifest.json").exists():
        raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' not found.")
    windows = get_discovery_windows(batch_id=batch_id, output_root=OUTPUT_ROOT)
    if not windows:
        loaded = _read_json_safe(batch_dir / "discovery_windows.json", [])
        if isinstance(loaded, list):
            windows = loaded
    return {"batch_id": batch_id, "windows": windows}


_STAGE_DURATIONS = {
    "generate": 180,
    "upload": 180,
    "collect": 420,
}

_AUTONOMOUS_LOCK = threading.Lock()
_AUTONOMOUS_STATE: dict[str, Any] = {
    "stage": "idle",  # idle | generate | upload | collect
    "phase": "prep",  # kept for backwards compatibility
    "phase_number": 0,
    "cycle_number": 0,
    "prep_status": "idle",
    "upload_status": "idle",
    "collect_status": "idle",
    "stage_started_at": None,
    "stage_duration_sec": 180,
    "paused": False,
    "paused_at": None,
    "batch_id": None,
    "tasks_generated": 0,
    "total_tasks": 25,
    "locked_models": [],
    "prev_cycle_models": [],
    "upload_progress": {},
    "evaluated_task_ids": [],
    "last_updated": None,
    "error": None,
    "previous_summary": None,
    "current_cycle_ranking": None,
    "previous_cycle_ranking": None,
    "cycle_trend_history": [],
}


def _load_cycle_trend_history(target_root: Path) -> list[dict[str, Any]]:
    raw = get_app_state("cycle_trend_history", default="[]", output_root=target_root)
    try:
        parsed = json.loads(raw or "[]")
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def _hydrate_autonomous_from_db(target_root: Path) -> None:
    db_counter = get_cycle_counter(output_root=target_root)
    prev_rank = get_previous_cycle_ranking(output_root=target_root)
    cur_rank = get_current_cycle_ranking(output_root=target_root)
    trends = _load_cycle_trend_history(target_root)
    with _AUTONOMOUS_LOCK:
        _AUTONOMOUS_STATE["phase_number"] = db_counter
        _AUTONOMOUS_STATE["cycle_number"] = db_counter
        _AUTONOMOUS_STATE["previous_cycle_ranking"] = prev_rank
        _AUTONOMOUS_STATE["current_cycle_ranking"] = cur_rank
        _AUTONOMOUS_STATE["cycle_trend_history"] = trends


def _build_status_snapshot(target_root: Path | None = None) -> dict[str, Any]:
    root = target_root or OUTPUT_ROOT
    with _AUTONOMOUS_LOCK:
        snap = dict(_AUTONOMOUS_STATE)
        snap["upload_progress"] = {k: dict(v) for k, v in (_AUTONOMOUS_STATE.get("upload_progress") or {}).items()}
    if snap.get("phase_number", 0) == 0:
        snap["phase_number"] = get_cycle_counter(output_root=root)
        snap["cycle_number"] = snap["phase_number"]
    if snap.get("previous_cycle_ranking") is None:
        snap["previous_cycle_ranking"] = get_previous_cycle_ranking(output_root=root)
    if snap.get("current_cycle_ranking") is None:
        snap["current_cycle_ranking"] = get_current_cycle_ranking(output_root=root)
    if not snap.get("cycle_trend_history"):
        snap["cycle_trend_history"] = _load_cycle_trend_history(root)

    dur = int(snap.get("stage_duration_sec") or 180)
    started = snap.get("stage_started_at")
    if started is not None:
        clock = float(snap["paused_at"]) if snap.get("paused") and snap.get("paused_at") else time.time()
        elapsed = max(0.0, clock - float(started))
        snap["stage_countdown_sec"] = max(0, int(round(dur - elapsed)))
    else:
        snap["stage_countdown_sec"] = dur
    snap["evaluated_count"] = len(snap.get("evaluated_task_ids") or [])
    return snap


def _execute_autonomous_prep(
    req: AutonomousPrepRequest,
    target_output_root: Path,
) -> dict[str, Any]:
    now_iso = datetime.now(timezone.utc).isoformat()
    next_phase = increment_cycle_counter(output_root=target_output_root)
    prev_rank = get_previous_cycle_ranking(output_root=target_output_root)
    cur_rank = get_current_cycle_ranking(output_root=target_output_root)
    trends = _load_cycle_trend_history(target_output_root)

    with _AUTONOMOUS_LOCK:
        prev_locked = list(_AUTONOMOUS_STATE.get("locked_models") or [])
        _AUTONOMOUS_STATE.update(
            {
                "stage": "generate",
                "phase": "prep",
                "phase_number": next_phase,
                "cycle_number": next_phase,
                "prep_status": "running",
                "upload_status": "idle",
                "collect_status": "idle",
                "stage_started_at": time.time(),
                "stage_duration_sec": _STAGE_DURATIONS["generate"],
                "tasks_generated": 0,
                "total_tasks": req.count,
                "prev_cycle_models": prev_locked,
                "upload_progress": {},
                "evaluated_task_ids": [],
                "error": None,
                "last_updated": now_iso,
                "previous_cycle_ranking": prev_rank,
                "current_cycle_ranking": cur_rank,
                "cycle_trend_history": trends,
            }
        )

    try:
        from concurrent.futures import ThreadPoolExecutor

        # Unique incremental seed across cycles so every 25-task batch has completely fresh images
        unique_cycle_seed = (
            req.seed
            if req.seed is not None
            else (next_phase * 10007 + (int(time.time()) % 9973))
        )
        families = req.families or list(VisualFamily)
        difficulties = req.difficulties or list(Difficulty)

        def _on_progress(done_n: int, total_n: int, _tid: str) -> None:
            with _AUTONOMOUS_LOCK:
                _AUTONOMOUS_STATE["tasks_generated"] = done_n
                _AUTONOMOUS_STATE["total_tasks"] = total_n

        # Run model discovery + 25-task stratified generation simultaneously in parallel
        with ThreadPoolExecutor(max_workers=2) as stage1_pool:
            disc_fut = stage1_pool.submit(discover_live_models, force_reprobe=bool(req.force_reprobe))
            gen_fut = stage1_pool.submit(
                run_batch_pipeline,
                TaskConfig(
                    seed=unique_cycle_seed,
                    count=req.count,
                    families=families,
                    difficulties=difficulties,
                    dense_mode=req.dense_mode,
                ),
                output_root=target_output_root,
                progress_cb=_on_progress,
            )
            discovery = disc_fut.result()
            manifest = gen_fut.result()

        active_specs = get_active_ready_models(extra_models=discovery.get("discovered_models"))
        locked = [
            {"provider": s.provider, "model_id": s.model_id, "label": s.label}
            for s in active_specs
        ]
        init_prog = {
            m["model_id"]: {
                "model_id": m["model_id"],
                "provider": m["provider"],
                "label": m["label"],
                "uploaded": 0,
                "total": manifest.total_requested,
                "status": "pending",
            }
            for m in locked
        }
        done_iso = datetime.now(timezone.utc).isoformat()
        with _AUTONOMOUS_LOCK:
            _AUTONOMOUS_STATE.update(
                {
                    "prep_status": "ready",
                    "batch_id": manifest.batch_id,
                    "tasks_generated": manifest.passed_count,
                    "total_tasks": manifest.total_requested,
                    "locked_models": locked,
                    "upload_progress": init_prog,
                    "last_updated": done_iso,
                }
            )
        snapshot = _build_status_snapshot(target_output_root)
        return {**snapshot, "discovery": discovery, "manifest": manifest.model_dump(mode="json")}
    except Exception as exc:
        with _AUTONOMOUS_LOCK:
            _AUTONOMOUS_STATE["prep_status"] = "error"
            _AUTONOMOUS_STATE["error"] = str(exc)
        return _build_status_snapshot(target_output_root)


def _execute_autonomous_upload(
    req: AutonomousUploadRequest,
    target_output_root: Path,
) -> dict[str, Any]:
    with _AUTONOMOUS_LOCK:
        bid = req.batch_id or _AUTONOMOUS_STATE.get("batch_id")
        locked = list(_AUTONOMOUS_STATE.get("locked_models") or [])
    if not bid:
        batches = list_batches(output_root=target_output_root)
        if not batches:
            raise HTTPException(status_code=404, detail="No batch found for Stage 2 upload.")
        bid = batches[0].batch_id

    manifest = load_batch_manifest(bid, output_root=target_output_root)
    total_tasks = len(manifest.tasks)
    eval_models: list = req.models if req.models else (locked if locked else get_active_ready_models())
    if not locked:
        locked = [
            {"provider": m["provider"], "model_id": m["model_id"], "label": m.get("label", m["model_id"])}
            if isinstance(m, dict)
            else {"provider": getattr(m, "provider", "offline"), "model_id": getattr(m, "model_id", str(m)), "label": getattr(m, "label", str(m))}
            for m in eval_models
        ]

    init_prog = {
        m["model_id"]: {
            "model_id": m["model_id"],
            "provider": m["provider"],
            "label": m.get("label", m["model_id"]),
            "uploaded": 0,
            "total": total_tasks,
            "status": "uploading",
        }
        for m in locked
    }
    with _AUTONOMOUS_LOCK:
        _AUTONOMOUS_STATE.update(
            {
                "stage": "upload",
                "phase": "eval",
                "upload_status": "running",
                "collect_status": "idle",
                "batch_id": bid,
                "locked_models": locked,
                "stage_started_at": time.time(),
                "stage_duration_sec": _STAGE_DURATIONS["upload"],
                "total_tasks": total_tasks,
                "upload_progress": init_prog,
                "last_updated": datetime.now(timezone.utc).isoformat(),
                "error": None,
            }
        )

    def _on_upload_prog(model_id: str, uploaded_n: int, total_n: int, st: str) -> None:
        with _AUTONOMOUS_LOCK:
            prog_map = _AUTONOMOUS_STATE.setdefault("upload_progress", {})
            entry = prog_map.setdefault(
                model_id,
                {"model_id": model_id, "provider": "", "label": model_id, "uploaded": 0, "total": total_n, "status": "uploading"},
            )
            entry["uploaded"] = uploaded_n
            entry["total"] = total_n
            entry["status"] = st

    try:
        dispatch_upload_all_models(
            batch_id=bid,
            models=eval_models,
            output_root=target_output_root,
            api_keys=req.api_keys,
            progress_cb=_on_upload_prog,
        )
        with _AUTONOMOUS_LOCK:
            _AUTONOMOUS_STATE["upload_status"] = "done"
            _AUTONOMOUS_STATE["last_updated"] = datetime.now(timezone.utc).isoformat()
    except Exception as exc:
        with _AUTONOMOUS_LOCK:
            _AUTONOMOUS_STATE["upload_status"] = "error"
            _AUTONOMOUS_STATE["error"] = str(exc)

    return _build_status_snapshot(target_output_root)


@app.post("/api/autonomous/prep")
def api_autonomous_prep(req: AutonomousPrepRequest | None = None) -> dict:
    """Stage 1 (3m Generate & Discover): Advance persistent Phase #N, lock Ready models, and build 25 stratified tasks."""
    r = req or AutonomousPrepRequest()
    target_root = OUTPUT_ROOT
    if r.background:
        with _AUTONOMOUS_LOCK:
            if _AUTONOMOUS_STATE.get("stage") == "generate" and _AUTONOMOUS_STATE.get("prep_status") == "running":
                return _build_status_snapshot(target_root)
        t = threading.Thread(target=_execute_autonomous_prep, args=(r, target_root), daemon=True)
        t.start()
        snap = _build_status_snapshot(target_root)
        snap.update({"started": True, "stage": "generate", "prep_status": "running", "total_tasks": r.count})
        return snap
    return _execute_autonomous_prep(r, target_root)


@app.post("/api/autonomous/upload")
def api_autonomous_upload(req: AutonomousUploadRequest | None = None) -> dict:
    """Stage 2 (3m Question Upload): Upload ALL 25 questions to EVERY active Ready model with live X/25 progress."""
    r = req or AutonomousUploadRequest()
    target_root = OUTPUT_ROOT
    if r.background:
        with _AUTONOMOUS_LOCK:
            if _AUTONOMOUS_STATE.get("stage") == "upload" and _AUTONOMOUS_STATE.get("upload_status") == "running":
                return _build_status_snapshot(target_root)
        t = threading.Thread(target=_execute_autonomous_upload, args=(r, target_root), daemon=True)
        t.start()
        snap = _build_status_snapshot(target_root)
        snap.update({"started": True, "stage": "upload", "upload_status": "running"})
        return snap
    return _execute_autonomous_upload(r, target_root)


@app.post("/api/autonomous/collect")
def api_autonomous_collect(req: AutonomousCollectRequest | None = None) -> dict:
    """Stage 3 (7m Collect & Rank): Grade all 25 responses per model, update charts & Cycle N vs Cycle N-1 ONLY rankings."""
    r = req or AutonomousCollectRequest()
    target_root = OUTPUT_ROOT
    with _AUTONOMOUS_LOCK:
        bid = r.batch_id or _AUTONOMOUS_STATE.get("batch_id")
        locked = list(_AUTONOMOUS_STATE.get("locked_models") or [])
        phase_num = int(_AUTONOMOUS_STATE.get("phase_number") or get_cycle_counter(output_root=target_root) or 1)
    if not bid:
        batches = list_batches(output_root=target_root)
        if not batches:
            raise HTTPException(status_code=404, detail="No active batch found for Stage 3 collection.")
        bid = batches[0].batch_id

    eval_models: list = r.models if r.models else (locked if locked else get_active_ready_models())
    if not locked:
        locked = [
            {"provider": m["provider"], "model_id": m["model_id"], "label": m.get("label", m["model_id"])}
            if isinstance(m, dict)
            else {"provider": getattr(m, "provider", "offline"), "model_id": getattr(m, "model_id", str(m)), "label": getattr(m, "label", str(m))}
            for m in eval_models
        ]

    with _AUTONOMOUS_LOCK:
        _AUTONOMOUS_STATE.update(
            {
                "stage": "collect",
                "phase": "eval",
                "collect_status": "running",
                "stage_started_at": time.time(),
                "stage_duration_sec": _STAGE_DURATIONS["collect"],
                "batch_id": bid,
            }
        )

    summary, current_snap, prev_snap = collect_and_rank_cycle(
        batch_id=bid,
        models=eval_models,
        cycle_number=phase_num,
        output_root=target_root,
        api_keys=r.api_keys,
    )

    trends = _load_cycle_trend_history(target_root)
    trend_entry = {
        "cycle": phase_num,
        "phase_number": phase_num,
        "batch_id": bid,
        "timestamp": current_snap.get("timestamp", summary.evaluated_at),
        "total_tasks": summary.total_tasks,
        "models": current_snap.get("models", []),
    }
    trends = [t for t in trends if not (t.get("phase_number") == phase_num and t.get("batch_id") == bid)]
    trends.append(trend_entry)
    trends = trends[-40:]
    set_app_state("cycle_trend_history", trends, output_root=target_root)

    all_ids = [row.task_id for row in summary.question_matrix]
    done_prog = {
        m["model_id"]: {
            "model_id": m["model_id"],
            "provider": m["provider"],
            "label": m.get("label", m["model_id"]),
            "uploaded": summary.total_tasks,
            "total": summary.total_tasks,
            "status": "uploaded",
        }
        for m in locked
    }

    with _AUTONOMOUS_LOCK:
        _AUTONOMOUS_STATE.update(
            {
                "stage": "collect",
                "collect_status": "done",
                "upload_status": "done",
                "batch_id": bid,
                "locked_models": locked,
                "upload_progress": done_prog,
                "evaluated_task_ids": all_ids,
                "total_tasks": summary.total_tasks,
                "previous_summary": summary.model_dump(mode="json"),
                "current_cycle_ranking": current_snap,
                "previous_cycle_ranking": prev_snap,
                "cycle_trend_history": trends,
                "last_updated": datetime.now(timezone.utc).isoformat(),
            }
        )

    snap = _build_status_snapshot(target_root)
    return {
        **snap,
        "benchmark_summary": summary.model_dump(mode="json"),
        "current_cycle_ranking": current_snap,
        "previous_cycle_ranking": prev_snap,
        "cycle_trend_history": trends,
    }


class PauseRequest(BaseModel):
    paused: bool


@app.post("/api/autonomous/pause")
def api_autonomous_pause(req: PauseRequest) -> dict:
    """Freeze or resume the stage countdown. A step that is already running finishes; no new one starts."""
    with _AUTONOMOUS_LOCK:
        now = time.time()
        was_paused = bool(_AUTONOMOUS_STATE.get("paused"))
        if req.paused and not was_paused:
            _AUTONOMOUS_STATE.update({"paused": True, "paused_at": now})
        elif not req.paused and was_paused:
            started, paused_at = _AUTONOMOUS_STATE.get("stage_started_at"), _AUTONOMOUS_STATE.get("paused_at")
            if started is not None and paused_at is not None:
                _AUTONOMOUS_STATE["stage_started_at"] = float(started) + (now - max(float(paused_at), float(started)))
            _AUTONOMOUS_STATE.update({"paused": False, "paused_at": None})
    return _build_status_snapshot(OUTPUT_ROOT)


@app.get("/api/autonomous/status")
def api_autonomous_status() -> dict:
    """Return persistent Phase #N, active 3-stage cycle progress, upload_progress X/25, and Cycle N vs N-1 rankings."""
    return _build_status_snapshot(OUTPUT_ROOT)


@app.post("/api/autonomous/eval-step")
def api_autonomous_eval_step(req: AutonomousEvalStepRequest | None = None) -> dict:
    """Phase 2 (15m Equal Eval): Evaluate next N tasks simultaneously across all locked Ready models."""
    r = req or AutonomousEvalStepRequest()
    with _AUTONOMOUS_LOCK:
        bid = r.batch_id or _AUTONOMOUS_STATE.get("batch_id")
        locked = list(_AUTONOMOUS_STATE.get("locked_models") or [])
        prev_models = list(_AUTONOMOUS_STATE.get("prev_cycle_models") or [])
        cycle_num = int(_AUTONOMOUS_STATE.get("cycle_number") or 1)
        state_done = set(_AUTONOMOUS_STATE.get("evaluated_task_ids") or [])

    if not bid:
        batches = list_batches(output_root=OUTPUT_ROOT)
        if not batches:
            raise HTTPException(status_code=404, detail="No prepared batch found. Run Phase 1 Prep first.")
        bid = batches[0].batch_id

    try:
        manifest = load_batch_manifest(bid, output_root=OUTPUT_ROOT)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    eval_models: list = r.models if r.models else (locked if locked else get_active_ready_models())
    if not locked:
        locked = [
            {"provider": m["provider"], "model_id": m["model_id"], "label": m.get("label", m["model_id"])}
            if isinstance(m, dict)
            else {"provider": getattr(m, "provider", "offline"), "model_id": getattr(m, "model_id", str(m)), "label": getattr(m, "label", str(m))}
            for m in eval_models
        ]

    # Sync done task IDs with live_benchmark_report.json on disk for restart resilience
    live_report_path = OUTPUT_ROOT / bid / "live_benchmark_report.json"
    if not state_done and live_report_path.exists():
        loaded_rep = _read_json_safe(live_report_path, None)
        if isinstance(loaded_rep, dict):
            state_done = {row["task_id"] for row in loaded_rep.get("question_matrix", []) if row.get("task_id")}

    all_task_ids = [t.task_id for t in manifest.tasks]
    next_slice = [tid for tid in all_task_ids if tid not in state_done][: r.chunk_size]

    summary_dict: dict | None = None
    if next_slice:
        _chunk_res, updated_summary = evaluate_task_chunk(
            batch_id=bid,
            task_ids=next_slice,
            models=eval_models,
            output_root=OUTPUT_ROOT,
            api_keys=r.api_keys,
            openai_base_url=r.openai_base_url,
            trigger="phase2_equal_eval",
        )
        summary_dict = updated_summary.model_dump(mode="json")
        state_done.update(next_slice)
    elif live_report_path.exists():
        summary_dict = _read_json_safe(live_report_path, None)

    done_sorted = [tid for tid in all_task_ids if tid in state_done]
    remaining = max(0, len(all_task_ids) - len(done_sorted))
    is_complete = remaining == 0 and len(all_task_ids) > 0

    with _AUTONOMOUS_LOCK:
        _AUTONOMOUS_STATE["phase"] = "eval"
        _AUTONOMOUS_STATE["batch_id"] = bid
        _AUTONOMOUS_STATE["locked_models"] = locked
        _AUTONOMOUS_STATE["evaluated_task_ids"] = done_sorted
        _AUTONOMOUS_STATE["last_updated"] = datetime.now(timezone.utc).isoformat()
        if is_complete and summary_dict is not None:
            _AUTONOMOUS_STATE["previous_summary"] = summary_dict

    return {
        "batch_id": bid,
        "phase": "eval",
        "cycle_number": cycle_num,
        "chunk_evaluated": next_slice,
        "evaluated_task_ids": done_sorted,
        "evaluated_count": len(done_sorted),
        "total_tasks": len(all_task_ids),
        "remaining_count": remaining,
        "is_complete": is_complete,
        "locked_models": locked,
        "prev_cycle_models": prev_models,
        "benchmark_summary": summary_dict,
    }


@app.get("/api/batches", response_model=list[BatchManifest])
def api_list_batches() -> list[BatchManifest]:
    return list_batches(output_root=OUTPUT_ROOT)


def _build_snapshot_from_report(bench: dict) -> list[dict]:
    diag_map = {d["model"]: d for d in bench.get("diagnostic_findings", [])}
    ranked = sorted(
        bench.get("model_summaries", []),
        key=lambda s: (
            0 if s.get("answered_count", s.get("total_count", 0) - s.get("error_count", 0)) > 0 else 1,
            -s.get("accuracy", 0),
            s.get("avg_latency_ms", 0),
        ),
    )
    if not ranked:
        return []
    return [
        {
            "cycle": 1,
            "timestamp": bench.get("evaluated_at", ""),
            "trigger": "snapshot",
            "total_tasks": bench.get("total_tasks", 0),
            "models": [
                {
                    "model": item["model"],
                    "provider": item.get("provider", ""),
                    "accuracy": item.get("accuracy", 0.0),
                    "accuracy_pct": item.get("accuracy", 0.0),
                    "correct_count": item.get("correct_count", 0),
                    "answered_count": item.get(
                        "answered_count",
                        max(0, item.get("total_count", 0) - item.get("error_count", 0)),
                    ),
                    "total_count": item.get("total_count", 0),
                    "error_count": item.get("error_count", 0),
                    "status": item.get(
                        "status",
                        "OK"
                        if item.get("answered_count", max(0, item.get("total_count", 0) - item.get("error_count", 0))) > 0
                        else "API_ERROR",
                    ),
                    "sample_error": item.get("sample_error"),
                    "avg_latency_ms": item.get("avg_latency_ms", 0.0),
                    "strongest_family": diag_map.get(item["model"], {}).get("strongest_family", "none"),
                    "weakest_family": diag_map.get(item["model"], {}).get("weakest_family", "none"),
                }
                for item in ranked
            ],
        }
    ]


def _read_json_safe(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


@app.get("/api/batches/{batch_id}")
def api_get_batch(batch_id: str) -> dict:
    try:
        manifest = load_batch_manifest(batch_id, output_root=OUTPUT_ROOT)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    batch_dir = OUTPUT_ROOT / batch_id
    manual_bench = _read_json_safe(batch_dir / "manual_benchmark_report.json", None)
    if manual_bench is None:
        manual_bench = _read_json_safe(batch_dir / "benchmark_report.json", None)
    live_bench = _read_json_safe(batch_dir / "live_benchmark_report.json", None)

    manual_hist = _read_json_safe(batch_dir / "manual_ranking_history.json", [])
    if not isinstance(manual_hist, list):
        manual_hist = []

    live_hist = _read_json_safe(batch_dir / "live_ranking_history.json", [])
    if not isinstance(live_hist, list) or not live_hist:
        fallback_live = _read_json_safe(batch_dir / "ranking_history.json", [])
        if isinstance(fallback_live, list) and any(h.get("trigger") == "stream_cycle" for h in fallback_live):
            live_hist = fallback_live
        elif not isinstance(live_hist, list):
            live_hist = []

    human_audit = _read_json_safe(batch_dir / "human_audit.json", {})
    if not isinstance(human_audit, dict):
        human_audit = {}

    windows = get_discovery_windows(batch_id=batch_id, output_root=OUTPUT_ROOT)
    if not windows:
        loaded_win = _read_json_safe(batch_dir / "discovery_windows.json", [])
        if isinstance(loaded_win, list):
            windows = loaded_win

    return {
        "manifest": manifest.model_dump(mode="json"),
        "benchmark": manual_bench or live_bench,
        "manual_benchmark": manual_bench,
        "manual_ranking_history": manual_hist,
        "live_benchmark": live_bench,
        "live_ranking_history": live_hist,
        "discovery_windows": windows,
        "ranking_history": live_hist,
        "previous_cycle_ranking": get_previous_cycle_ranking(output_root=OUTPUT_ROOT),
        "current_cycle_ranking": get_current_cycle_ranking(output_root=OUTPUT_ROOT),
        "cycle_trend_history": _load_cycle_trend_history(OUTPUT_ROOT),
        "cycle_counter": get_cycle_counter(output_root=OUTPUT_ROOT),
        "human_audit": human_audit,
    }


@app.get("/api/batches/{batch_id}/rankings")
def api_get_batch_rankings(batch_id: str, mode: str = "live") -> dict:
    batch_dir = OUTPUT_ROOT / batch_id
    if not batch_dir.exists() or not (batch_dir / "batch_manifest.json").exists():
        raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' not found.")

    clean_mode = "manual" if str(mode).lower() == "manual" else "live"
    if clean_mode == "manual":
        loaded = _read_json_safe(batch_dir / "manual_ranking_history.json", [])
        history = loaded if isinstance(loaded, list) else []
        if not history:
            bench = _read_json_safe(batch_dir / "manual_benchmark_report.json", None)
            if bench is None:
                bench = _read_json_safe(batch_dir / "benchmark_report.json", None)
            if isinstance(bench, dict):
                history = _build_snapshot_from_report(bench)
    else:
        loaded = _read_json_safe(batch_dir / "live_ranking_history.json", [])
        history = loaded if isinstance(loaded, list) else []
        if not history:
            fallback = _read_json_safe(batch_dir / "ranking_history.json", [])
            if isinstance(fallback, list):
                history = [h for h in fallback if h.get("trigger") == "stream_cycle" or h.get("mode") == "live"]
        if not history:
            bench = _read_json_safe(batch_dir / "live_benchmark_report.json", None)
            if isinstance(bench, dict):
                history = _build_snapshot_from_report(bench)

    return {
        "batch_id": batch_id,
        "mode": clean_mode,
        "history": history,
        "latest": history[-1] if history else None,
    }


@app.post("/api/batches/{batch_id}/tasks/{task_id}/verify")
def api_verify_task(batch_id: str, task_id: str, req: HumanVerifyRequest) -> dict:
    from datetime import datetime, timezone

    try:
        load_task_package(batch_id, task_id, output_root=OUTPUT_ROOT)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    audit_path = OUTPUT_ROOT / batch_id / "human_audit.json"
    audit: dict = {}
    if audit_path.exists():
        try:
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
        except Exception:
            audit = {}

    entry = {
        "verified": req.verified,
        "reviewer": req.reviewer,
        "notes": req.notes,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    audit[task_id] = entry
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    verified_count = sum(1 for v in audit.values() if isinstance(v, dict) and v.get("verified"))
    return {
        "batch_id": batch_id,
        "task_id": task_id,
        "entry": entry,
        "audit": audit,
        "verified_count": verified_count,
    }


@app.get("/api/batches/{batch_id}/tasks/{task_id}", response_model=TaskPackage)
def api_get_task(batch_id: str, task_id: str) -> TaskPackage:
    try:
        return load_task_package(batch_id, task_id, output_root=OUTPUT_ROOT)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/batches/{batch_id}/tasks/{task_id}/image")
def api_get_task_image(batch_id: str, task_id: str) -> FileResponse:
    img_path = OUTPUT_ROOT / batch_id / task_id / "image.png"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Task image not found.")
    return FileResponse(img_path, media_type="image/png")


@app.post("/api/evaluate", response_model=BenchmarkSummary)
def api_evaluate(req: EvalRequest) -> BenchmarkSummary:
    if not req.models:
        raise HTTPException(status_code=400, detail="Select at least one model to evaluate.")
    try:
        return evaluate_batch(
            batch_id=req.batch_id,
            models=req.models,
            output_root=OUTPUT_ROOT,
            api_keys=req.api_keys,
            gemini_api_key=req.gemini_api_key,
            openrouter_api_key=req.openrouter_api_key,
            groq_api_key=req.groq_api_key,
            openai_base_url=req.openai_base_url,
            openai_model=req.openai_model,
            max_tasks=req.max_tasks,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/batches/{batch_id}/reset-eval")
def api_reset_batch_eval(batch_id: str, req: ResetEvalRequest | None = None) -> dict:
    """Clear previous evaluations & ranking history (or spin up a fresh 11-task batch) so all models start at 0."""
    batch_dir = OUTPUT_ROOT / batch_id
    if not batch_dir.exists() or not (batch_dir / "batch_manifest.json").exists():
        raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' not found.")

    scope = (req.scope if req and getattr(req, "scope", None) else "all").strip().lower()
    if scope == "live":
        target_files = (
            "live_benchmark_report.json",
            "live_ranking_history.json",
            "ranking_history.json",
            "discovery_windows.json",
        )
    elif scope == "manual":
        target_files = (
            "manual_benchmark_report.json",
            "manual_ranking_history.json",
            "benchmark_report.json",
            "benchmark_report.csv",
            "evaluation_findings.md",
        )
    else:
        scope = "all"
        target_files = (
            "benchmark_report.json",
            "benchmark_report.csv",
            "evaluation_findings.md",
            "ranking_history.json",
            "live_benchmark_report.json",
            "live_ranking_history.json",
            "manual_benchmark_report.json",
            "manual_ranking_history.json",
            "discovery_windows.json",
        )

    removed_files: list[str] = []
    for fname in target_files:
        fpath = batch_dir / fname
        if fpath.exists():
            fpath.unlink()
            removed_files.append(fname)

    db_cleared = clear_batch_eval_data(batch_id, output_root=OUTPUT_ROOT, scope=scope)
    fresh_manifest = None
    if req and req.create_fresh_11:
        fresh_manifest = run_batch_pipeline(
            TaskConfig(seed=int(time.time()) % 100000, count=11, families=list(VisualFamily)),
            output_root=OUTPUT_ROOT,
        )

    return {
        "reset": True,
        "scope": scope,
        "batch_id": fresh_manifest.batch_id if fresh_manifest else batch_id,
        "cleared_batch_id": batch_id,
        "removed_files": removed_files,
        "db_cleared": db_cleared,
        "fresh_manifest": fresh_manifest.model_dump(mode="json") if fresh_manifest else None,
    }


@app.get("/api/batches/{batch_id}/export")
def api_export_batch(batch_id: str) -> StreamingResponse:
    batch_dir = OUTPUT_ROOT / batch_id
    if not batch_dir.exists() or not (batch_dir / "batch_manifest.json").exists():
        raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' not found.")

    mem_zip = io.BytesIO()
    with zipfile.ZipFile(mem_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(batch_dir.rglob("*")):
            if file_path.is_file():
                arcname = f"{batch_id}/{file_path.relative_to(batch_dir).as_posix()}"
                zf.write(file_path, arcname=arcname)
    mem_zip.seek(0)

    headers = {"Content-Disposition": f'attachment; filename="{batch_id}_export.zip"'}
    return StreamingResponse(mem_zip, media_type="application/zip", headers=headers)


@app.get("/api/batches/{batch_id}/export-tasks-pdf")
def api_export_tasks_pdf(batch_id: str) -> StreamingResponse:
    """Download a multi-page PDF of all tasks in the batch (image, question, truth answer, math proof)."""
    from factory.pdf_export import build_tasks_pdf

    batch_dir = OUTPUT_ROOT / batch_id
    if not batch_dir.exists() or not (batch_dir / "batch_manifest.json").exists():
        raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' not found.")

    manifest = load_batch_manifest(batch_id, output_root=OUTPUT_ROOT)
    packages = [load_task_package(batch_id, t.task_id, output_root=OUTPUT_ROOT) for t in manifest.tasks]
    pdf_bytes = build_tasks_pdf(batch_dir=batch_dir, manifest=manifest, packages=packages)
    headers = {"Content-Disposition": f'attachment; filename="{batch_id}_tasks.pdf"'}
    return StreamingResponse(io.BytesIO(pdf_bytes), media_type="application/pdf", headers=headers)


@app.get("/api/batches/{batch_id}/export-results-pdf")
def api_export_results_pdf(batch_id: str) -> StreamingResponse:
    """Download a multi-page PDF of Leaderboard Summary + Cycle Questions & Per-Model Verdicts."""
    from factory.pdf_export import build_results_pdf

    batch_dir = OUTPUT_ROOT / batch_id
    if not batch_dir.exists() or not (batch_dir / "batch_manifest.json").exists():
        raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' not found.")

    live_rep = _read_json_safe(batch_dir / "live_benchmark_report.json", None)
    manual_rep = _read_json_safe(batch_dir / "manual_benchmark_report.json", None) or _read_json_safe(
        batch_dir / "benchmark_report.json", None
    )
    report = live_rep or manual_rep
    if not report:
        raise HTTPException(status_code=404, detail=f"No evaluation results found yet for batch '{batch_id}'.")

    pdf_bytes = build_results_pdf(batch_dir=batch_dir, report=report)
    headers = {"Content-Disposition": f'attachment; filename="{batch_id}_results.pdf"'}
    return StreamingResponse(io.BytesIO(pdf_bytes), media_type="application/pdf", headers=headers)


@app.get("/api/batches/{batch_id}/cycle-export")
def api_export_cycle_results(batch_id: str, format: str = "json") -> StreamingResponse:
    """Download Cycle Questions, Ground-Truth Answers & Per-Model Verdicts as JSON or CSV."""
    batch_dir = OUTPUT_ROOT / batch_id
    if not batch_dir.exists() or not (batch_dir / "batch_manifest.json").exists():
        raise HTTPException(status_code=404, detail=f"Batch '{batch_id}' not found.")

    live_rep = _read_json_safe(batch_dir / "live_benchmark_report.json", None)
    manual_rep = _read_json_safe(batch_dir / "manual_benchmark_report.json", None) or _read_json_safe(
        batch_dir / "benchmark_report.json", None
    )
    report = live_rep or manual_rep
    if not report:
        raise HTTPException(status_code=404, detail=f"No evaluation results found yet for batch '{batch_id}'.")

    rows = report.get("question_matrix") or []
    fmt = (format or "json").strip().lower()
    if fmt == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "task_id",
                "family",
                "difficulty",
                "question",
                "expected_answer",
                "correct_models",
                "incorrect_models",
                "error_models",
            ]
        )
        for row in rows:
            res_map = row.get("results") or {}
            correct = [m for m, c in res_map.items() if c.get("status") == "ok" and c.get("is_correct")]
            incorrect = [
                f"{m} ({c.get('model_answer', '')})"
                for m, c in res_map.items()
                if c.get("status") == "ok" and not c.get("is_correct")
            ]
            errs = [m for m, c in res_map.items() if c.get("status") != "ok"]
            writer.writerow(
                [
                    row.get("task_id", ""),
                    row.get("family", ""),
                    row.get("difficulty", ""),
                    row.get("question", ""),
                    row.get("expected_answer", ""),
                    "; ".join(correct),
                    "; ".join(incorrect),
                    "; ".join(errs),
                ]
            )
        data_bytes = io.BytesIO(buf.getvalue().encode("utf-8"))
        headers = {"Content-Disposition": f'attachment; filename="{batch_id}_cycle_results.csv"'}
        return StreamingResponse(data_bytes, media_type="text/csv", headers=headers)

    payload = {
        "batch_id": batch_id,
        "evaluated_at": report.get("evaluated_at"),
        "cycle_counter": get_cycle_counter(output_root=OUTPUT_ROOT),
        "models": report.get("models", []),
        "model_summaries": report.get("model_summaries", []),
        "questions": rows,
    }
    data_bytes = io.BytesIO(json.dumps(payload, indent=2).encode("utf-8"))
    headers = {"Content-Disposition": f'attachment; filename="{batch_id}_cycle_results.json"'}
    return StreamingResponse(data_bytes, media_type="application/json", headers=headers)


@app.post("/api/validator/mutation-test", response_model=MutationAuditReport)
def api_validator_mutation_test() -> MutationAuditReport:
    """Live 5-case fault-injection audit proving validator.py catches overlap, clipping, blank, ungrounded, and empty answers."""
    gen_fn = GENERATOR_REGISTRY[VisualFamily.spatial_grid]
    base_gt, base_qa, base_img = gen_fn(seed=999, difficulty=Difficulty.easy, task_id="mutation_probe")

    cases: list[MutationCaseResult] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        valid_img_path = tmp_dir / "valid.png"
        base_img.save(valid_img_path, format="PNG")

        # Case 1: Overlapping bounding boxes
        gt_overlap = base_gt.model_copy(deep=True)
        gt_overlap.bounding_boxes.extend(
            [
                BoundingBox(label="mut_label_A", x0=140.0, y0=140.0, x1=320.0, y1=200.0, kind="text"),
                BoundingBox(label="mut_label_B", x0=210.0, y0=160.0, x1=380.0, y1=220.0, kind="text"),
            ]
        )
        rep_overlap = validate_task(valid_img_path, gt_overlap, base_qa)
        failed_a = [c.name for c in rep_overlap.checks if not c.passed]
        cases.append(
            MutationCaseResult(
                case_id="mut_overlap",
                title="1. Overlapping Label Bounding Boxes",
                injected_fault="Injected colliding boxes mut_label_A (140,140,320,200) & mut_label_B (210,160,380,220).",
                caught=(not rep_overlap.passed) and ("overlap_check" in failed_a),
                failed_checks=failed_a,
                failure_reasons=rep_overlap.failure_reasons,
            )
        )

        # Case 2: Off-canvas clipped bounding box (x1 > image_width)
        gt_clip = base_gt.model_copy(deep=True)
        gt_clip.bounding_boxes.append(
            BoundingBox(
                label="mut_clipped_edge",
                x0=float(base_gt.image_width - 30),
                y0=200.0,
                x1=float(base_gt.image_width + 180),
                y1=250.0,
                kind="text",
            )
        )
        rep_clip = validate_task(valid_img_path, gt_clip, base_qa)
        failed_clip = [c.name for c in rep_clip.checks if not c.passed]
        cases.append(
            MutationCaseResult(
                case_id="mut_clipped_bbox",
                title="2. Off-Canvas Clipped Bounding Box",
                injected_fault=f"Injected bounding box extending past image width (x1={base_gt.image_width + 180} > {base_gt.image_width}).",
                caught=(not rep_clip.passed) and ("overlap_check" in failed_clip),
                failed_checks=failed_clip,
                failure_reasons=rep_clip.failure_reasons,
            )
        )

        # Case 3: Low-contrast / blank image
        blank_img_path = tmp_dir / "blank.png"
        Image.new("RGB", (1200, 800), "#1e293b").save(blank_img_path, format="PNG")
        rep_blank = validate_task(blank_img_path, base_gt, base_qa)
        failed_b = [c.name for c in rep_blank.checks if not c.passed]
        cases.append(
            MutationCaseResult(
                case_id="mut_low_contrast",
                title="3. Blank / Low-Contrast Render",
                injected_fault="Replaced rendered scene with uniform flat #1e293b 1200x800 image (std=0.0).",
                caught=(not rep_blank.passed) and ("contrast_check" in failed_b),
                failed_checks=failed_b,
                failure_reasons=rep_blank.failure_reasons,
            )
        )

        # Case 4: Mismatched / ungrounded Q&A entity
        qa_ungrounded = base_qa.model_copy(deep=True)
        qa_ungrounded.referenced_entities = [*base_qa.referenced_entities, "PHANTOM-ENTITY-999"]
        rep_ground = validate_task(valid_img_path, base_gt, qa_ungrounded)
        failed_c = [c.name for c in rep_ground.checks if not c.passed]
        cases.append(
            MutationCaseResult(
                case_id="mut_ungrounded_qa",
                title="4. Hallucinated / Ungrounded Q&A Entity",
                injected_fault="Injected non-existent entity 'PHANTOM-ENTITY-999' into qa.referenced_entities.",
                caught=(not rep_ground.passed) and ("grounding_check" in failed_c),
                failed_checks=failed_c,
                failure_reasons=rep_ground.failure_reasons,
            )
        )

        # Case 5: Empty / invalid ground-truth answer
        qa_empty = base_qa.model_copy(deep=True)
        qa_empty.answer = "   "
        rep_empty = validate_task(valid_img_path, base_gt, qa_empty)
        failed_e = [c.name for c in rep_empty.checks if not c.passed]
        cases.append(
            MutationCaseResult(
                case_id="mut_empty_answer",
                title="5. Empty / Invalid Ground-Truth Answer",
                injected_fault="Mutated qa.answer to blank whitespace ('   ') to simulate uncomputable Q&A.",
                caught=(not rep_empty.passed) and ("grounding_check" in failed_e),
                failed_checks=failed_e,
                failure_reasons=rep_empty.failure_reasons,
            )
        )

    caught_count = sum(1 for c in cases if c.caught)
    return MutationAuditReport(
        all_caught=(caught_count == len(cases)),
        total_cases=len(cases),
        caught_count=caught_count,
        cases=cases,
    )


# ---------------------------------------------------------------- Red-Team Agent
class AgentStartRequest(BaseModel):
    goal: str = Field(default="Find the visual skill this model is weakest at.", min_length=3, max_length=400)
    model: ModelSpec
    rounds: int = Field(default=5, ge=2, le=10)
    tasks_per_round: int = Field(default=5, ge=3, le=8)
    use_llm: bool = True
    api_keys: dict[str, str] = Field(default_factory=dict)


@app.post("/api/agent/start")
def api_agent_start(req: AgentStartRequest) -> dict:
    """Start a mission. The agent plans, draws new tests, asks the model and adapts on its own."""
    ready = {(m.provider, m.model_id) for m in get_active_ready_models()}
    if (req.model.provider, req.model.model_id) not in ready:
        raise HTTPException(status_code=400, detail="That model is not ready. Add its API key in Model & API Hub first.")
    try:
        run = start_run(
            goal=req.goal.strip(),
            target=req.model,
            output_root=OUTPUT_ROOT,
            rounds=req.rounds,
            tasks_per_round=req.tasks_per_round,
            use_llm=req.use_llm,
            api_keys=req.api_keys,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return run.snapshot()


@app.post("/api/agent/stop")
def api_agent_stop() -> dict:
    run = current_run()
    if run is None:
        raise HTTPException(status_code=404, detail="No mission is running.")
    run.stop()
    return run.snapshot()


@app.get("/api/agent/status")
def api_agent_status() -> dict:
    run = current_run()
    return {"mission": run.snapshot() if run else None}


@app.get("/api/agent/missions")
def api_agent_missions() -> dict:
    return {"missions": list_missions(OUTPUT_ROOT)}


@app.get("/api/agent/missions/{run_id}")
def api_agent_mission(run_id: str) -> dict:
    mission = load_mission(run_id, OUTPUT_ROOT)
    if mission is None:
        raise HTTPException(status_code=404, detail="Mission not found.")
    return mission


@app.get("/api/agent/missions/{run_id}/report")
def api_agent_report(run_id: str) -> StreamingResponse:
    mission = api_agent_mission(run_id)
    headers = {"Content-Disposition": f'attachment; filename="visforge_agent_report_{run_id}.md"'}
    return StreamingResponse(io.BytesIO(mission_markdown(mission).encode("utf-8")), media_type="text/markdown", headers=headers)


@app.get("/api/agent/images/{batch_id}/{task_id}")
def api_agent_image(batch_id: str, task_id: str) -> FileResponse:
    path = mission_image(batch_id, task_id, OUTPUT_ROOT)
    if path is None:
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(path, media_type="image/png")


# ---------------------------------------------------------------- Skill map
@app.get("/api/insights/skills")
def api_skill_map() -> dict:
    """Accuracy per model and visual family over every cycle, with a 95% range for each cell."""
    models: dict[str, dict[str, Any]] = {}
    for row in get_skill_rows(output_root=OUTPUT_ROOT):
        m = models.setdefault(row["model_id"], {"model": row["model_id"], "provider": row["provider"], "asked": 0, "correct": 0, "families": {}})
        cell = m["families"].setdefault(row["family"], {"asked": 0, "correct": 0})
        for target in (m, cell):
            target["asked"] += row["asked"]
            target["correct"] += row["correct"]
    for m in models.values():
        m["simulated"] = m["provider"] == "offline"
        for item in [m, *m["families"].values()]:
            item["accuracy"] = round(item["correct"] / item["asked"] * 100, 1)
            item["low"], item["high"] = wilson_interval(item["correct"], item["asked"])
    ordered = sorted(models.values(), key=lambda m: (m["simulated"], -m["accuracy"]))
    return {"families": [f.value for f in VisualFamily], "models": ordered}


# ---------------------------------------------------------------- Beat the AI
class HumanAnswerRequest(BaseModel):
    batch_id: str
    task_id: str
    answer: str = Field(min_length=1, max_length=200)


def _human_score() -> dict[str, int]:
    try:
        raw = json.loads(get_app_state("human_score", default="{}", output_root=OUTPUT_ROOT) or "{}")
        return {"asked": int(raw.get("asked", 0)), "correct": int(raw.get("correct", 0))}
    except Exception:
        return {"asked": 0, "correct": 0}


@app.get("/api/human/round")
def api_human_round(count: int = 5) -> dict:
    """Questions for a person to answer, taken from the newest batch the models have already answered."""
    count = max(1, min(count, 15))
    batches = [b for b in list_batches(output_root=OUTPUT_ROOT) if b.batch_id != MANUAL_BATCH_ID]
    for batch in batches:
        answered = {r["task_id"] for r in get_batch_eval_results(batch.batch_id, output_root=OUTPUT_ROOT) if r["status"] == "ok"}
        tasks = [t for t in batch.tasks if t.passed and t.task_id in answered]
        if tasks:
            break
    else:
        batch = batches[0] if batches else None
        tasks = [t for t in batch.tasks if t.passed] if batch else []
    random.shuffle(tasks)
    return {
        "batch_id": batch.batch_id if batch else None,
        "tasks": [
            {"task_id": t.task_id, "family": t.family.value, "difficulty": t.difficulty.value, "question": t.question}
            for t in tasks[:count]
        ],
        "score": _human_score(),
    }


@app.post("/api/human/answer")
def api_human_answer(req: HumanAnswerRequest) -> dict:
    """Grade a person with the same rules as the models, and show how the models did on this question."""
    if req.batch_id not in {b.batch_id for b in list_batches(output_root=OUTPUT_ROOT)}:
        raise HTTPException(status_code=404, detail="Batch not found.")
    try:
        manifest = load_batch_manifest(req.batch_id, output_root=OUTPUT_ROOT)
        if req.task_id not in {t.task_id for t in manifest.tasks}:
            raise FileNotFoundError("Task not found.")
        pkg = load_task_package(req.batch_id, req.task_id, output_root=OUTPUT_ROOT)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    correct, _, _ = answers_match(pkg.qa.answer, req.answer, pkg.qa.answer_type, pkg.qa.tolerance)
    score = _human_score()
    score = {"asked": score["asked"] + 1, "correct": score["correct"] + int(correct)}
    set_app_state("human_score", score, output_root=OUTPUT_ROOT)
    return {
        "correct": correct,
        "expected": f"{pkg.qa.answer} {pkg.qa.unit}".strip(),
        "steps": pkg.qa.reasoning_steps,
        "models": [
            {"model": r["model_id"], "simulated": r["provider"] == "offline", "correct": bool(r["is_correct"])}
            for r in get_batch_eval_results(req.batch_id, output_root=OUTPUT_ROOT)
            if r["task_id"] == req.task_id and r["status"] == "ok"
        ],
        "score": score,
    }


class BotAskRequest(BaseModel):
    question: str
    active_batch_id: str | None = None


@app.post("/api/bot/ask")
def api_bot_ask(req: BotAskRequest) -> dict:
    """Nova AI Guide: Live leaderboard, ranking graph analysis, speed comparison, and 4-tab navigation."""
    from factory.db import get_ranking_snapshots

    q_raw = (req.question or "").strip()
    q = q_raw.lower()
    if not q_raw:
        return {
            "answer": "Hi! I'm Nova, your VisForge AI Guide. Ask me to analyze the ranking graph, find the #1 or fastest model, or summarize evaluation results!",
            "suggested_tab": None,
            "suggested_action": None,
            "source": "live_state",
        }

    # Resolve target batch
    batch_id = req.active_batch_id
    batches = [b for b in list_batches(output_root=OUTPUT_ROOT) if b.batch_id != MANUAL_BATCH_ID]
    if not batch_id or not (OUTPUT_ROOT / batch_id / "batch_manifest.json").exists():
        batch_id = batches[0].batch_id if batches else None

    manifest = load_batch_manifest(batch_id, output_root=OUTPUT_ROOT) if batch_id else None
    benchmark = None
    ranking_history: list[dict] = []
    if batch_id:
        for report_name in ("live_benchmark_report.json", "manual_benchmark_report.json", "benchmark_report.json"):
            bench_path = OUTPUT_ROOT / batch_id / report_name
            if bench_path.exists():
                try:
                    benchmark = json.loads(bench_path.read_text(encoding="utf-8"))
                    break
                except Exception:
                    benchmark = None
        for hist_name in ("live_ranking_history.json", "manual_ranking_history.json", "ranking_history.json"):
            hist_path = OUTPUT_ROOT / batch_id / hist_name
            if hist_path.exists():
                try:
                    loaded = json.loads(hist_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, list) and loaded:
                        ranking_history = loaded
                        break
                except Exception:
                    pass
        if not ranking_history:
            ranking_history = get_ranking_snapshots(batch_id, output_root=OUTPUT_ROOT)

    cur_cycle_snap = get_current_cycle_ranking(output_root=OUTPUT_ROOT)
    prev_cycle_snap = get_previous_cycle_ranking(output_root=OUTPUT_ROOT)
    cycle_trends = _load_cycle_trend_history(OUTPUT_ROOT)
    phase_num = get_cycle_counter(output_root=OUTPUT_ROOT)

    key_status = get_provider_key_status()
    vault_stats = get_vault_stats(output_root=OUTPUT_ROOT)

    ranked: list[dict] = []
    if cur_cycle_snap and cur_cycle_snap.get("models"):
        ranked = sorted(
            cur_cycle_snap["models"],
            key=lambda x: (
                0 if x.get("answered_count", x.get("total_count", 0) - x.get("error_count", 0)) > 0 and x.get("status") != "API_ERROR" else 1,
                -x.get("accuracy", 0.0),
                x.get("avg_latency_ms", 0.0),
            ),
        )
    elif ranking_history:
        latest_models = ranking_history[-1].get("models", [])
        ranked = sorted(
            latest_models,
            key=lambda x: (
                0 if x.get("answered_count", x.get("total_count", 0) - x.get("error_count", 0)) > 0 and x.get("status") != "API_ERROR" else 1,
                -x.get("accuracy", 0.0),
                x.get("avg_latency_ms", 0.0),
            ),
        )
    elif benchmark and benchmark.get("model_summaries"):
        ranked = sorted(
            benchmark["model_summaries"],
            key=lambda x: (
                0 if x.get("answered_count", x.get("total_count", 0) - x.get("error_count", 0)) > 0 and x.get("status") != "API_ERROR" else 1,
                -x.get("accuracy", 0.0),
                x.get("avg_latency_ms", 0.0),
            ),
        )

    valid_ranked = [
        m for m in ranked
        if m.get("answered_count", m.get("total_count", 0) - m.get("error_count", 0)) > 0 and m.get("status") != "API_ERROR"
    ]

    # 0. Ranking graph / trend / evaluation results analysis
    if any(tok in q for tok in ["analyze", "graph", "chart", "trend", "summarize", "summary", "evaluation results", "and why", "why is"]):
        if not valid_ranked:
            return {
                "answer": f"No graded model results are available yet on Phase #{phase_num or 1}. Wait for Stage 3 Collect & Rank or run a benchmark in Model & API Hub.",
                "suggested_tab": "hub",
                "suggested_action": None,
                "source": "live_state",
            }
        top = valid_ranked[0]
        ans_cnt = top.get("answered_count", top.get("total_count", 0) - top.get("error_count", 0))
        lead_gap = (
            f"leading #{2} `{valid_ranked[1]['model']}` ({valid_ranked[1]['accuracy']}%) by {round(top['accuracy'] - valid_ranked[1]['accuracy'], 1)} percentage points"
            if len(valid_ranked) > 1
            else "as the sole evaluated model so far"
        )
        fastest = min(valid_ranked, key=lambda x: x.get("avg_latency_ms", 1e9))
        delta_note = ""
        if prev_cycle_snap and prev_cycle_snap.get("models"):
            prev_match = next((p for p in prev_cycle_snap["models"] if p.get("model") == top.get("model")), None)
            if prev_match is not None:
                diff = round(float(top.get("accuracy", 0)) - float(prev_match.get("accuracy", 0)), 1)
                sign = "+" if diff >= 0 else ""
                delta_note = f" Compared to Cycle N-1, {top['model']} changed by {sign}{diff}%."
        trend_note = f" Across {len(cycle_trends)} recorded cycle(s), mean leader latency is {top.get('avg_latency_ms', 0)} ms and fastest model overall is `{fastest['model']}` at {fastest.get('avg_latency_ms', 0)} ms."
        return {
            "answer": (
                f"Evaluation Summary on `{batch_id or 'active batch'}` (Phase #{phase_num or 1}): **`{top['model']}`** ranks **#1** at **{top['accuracy']}%** accuracy "
                f"({top['correct_count']}/{top.get('total_count', ans_cnt)} correct, {top.get('avg_latency_ms', 0)} ms avg latency), {lead_gap}.{delta_note}{trend_note}"
            ),
            "suggested_tab": "ranking" if "ranking" in q or "why" in q else "results",
            "suggested_action": None,
            "source": "live_state",
        }

    # 0b. Fastest / speed / latency query
    if any(tok in q for tok in ["fastest", "speed", "latency", "quickest", "slowest"]):
        if not valid_ranked:
            return {
                "answer": "No model latency measurements exist yet. Run a benchmark in Model & API Hub or wait for Stage 3.",
                "suggested_tab": "hub",
                "suggested_action": None,
                "source": "live_state",
            }
        by_speed = sorted(valid_ranked, key=lambda x: x.get("avg_latency_ms", 1e9))
        fastest = by_speed[0]
        slowest_note = (
            f" Slowest is `{by_speed[-1]['model']}` at {by_speed[-1].get('avg_latency_ms', 0)} ms."
            if len(by_speed) > 1
            else ""
        )
        return {
            "answer": (
                f"Fastest evaluated model is **`{fastest['model']}`** ({fastest.get('provider', '')}) "
                f"averaging **{fastest.get('avg_latency_ms', 0)} ms** per visual question with **{fastest['accuracy']}%** accuracy.{slowest_note}"
            ),
            "suggested_tab": "results",
            "suggested_action": None,
            "source": "live_state",
        }

    # 1. Exact #1 / leader query
    if any(tok in q for tok in ["#1", "number 1", "number one", "first place", "leading", "leader", "winner", "top model", "best model"]):
        if not valid_ranked:
            return {
                "answer": f"No model with answered responses has been ranked yet for batch `{batch_id or 'none'}`. Open Model & API Hub to run an evaluation!",
                "suggested_tab": "hub",
                "suggested_action": None,
                "source": "live_state",
            }
        top = valid_ranked[0]
        ans_cnt = top.get("answered_count", top.get("total_count", 0) - top.get("error_count", 0))
        runner = f" Runner-up (#2): `{valid_ranked[1]['model']}` at {valid_ranked[1]['accuracy']}%." if len(valid_ranked) > 1 else ""
        return {
            "answer": (
                f"**#1 Right Now** on `{batch_id}` is **`{top['model']}`** ({top.get('provider', 'offline')}) "
                f"with **{top['accuracy']}%** accuracy ({top['correct_count']}/{top.get('total_count', ans_cnt)} total, "
                f"{top.get('avg_latency_ms', 0)} ms avg latency).{runner}"
            ),
            "suggested_tab": "ranking",
            "suggested_action": None,
            "source": "live_state",
        }

    # 2. Specific model / provider rank or status query
    prov_aliases = {
        "gemini": "gemini",
        "gemma": "openrouter",
        "openrouter": "openrouter",
        "qwen": "siliconflow",
        "nvidia": "nvidia",
        "nemotron": "nvidia",
        "kimi": "nvidia",
        "siliconflow": "siliconflow",
        "zhipu": "zhipu",
        "z.ai": "zhipu",
        "zai": "zhipu",
        "glm": "zhipu",
        "heuristic": "offline",
        "baseline": "offline",
    }
    asked_prov = next((alias_p for kw, alias_p in prov_aliases.items() if kw in q), None)
    if asked_prov or any(tok in q for tok in ["rank", "position", "score", "accuracy", "leaderboard"]):
        matched_idx = None
        if asked_prov:
            for idx, item in enumerate(ranked, start=1):
                if (
                    item.get("provider") == asked_prov
                    or asked_prov in item.get("model", "").lower()
                    or any(kw in item.get("model", "").lower() and pv == asked_prov for kw, pv in prov_aliases.items())
                ):
                    matched_idx = idx
                    break

        if matched_idx is not None:
            m = ranked[matched_idx - 1]
            return {
                "answer": (
                    f"**`{m['model']}`** ({m.get('provider', '')}) is currently **Rank #{matched_idx} of {len(ranked)}** "
                    f"on `{batch_id}` with **{m['accuracy']}%** ({m['correct_count']}/{m['total_count']} correct, "
                    f"{m.get('avg_latency_ms', 0)} ms avg latency)."
                ),
                "suggested_tab": "ranking",
                "suggested_action": None,
                "source": "live_state",
            }
        if asked_prov and asked_prov != "offline":
            is_cfg = key_status["configured_map"].get(asked_prov, False)
            cfg_note = (
                f"Its API key **is configured** (`{asked_prov}` ready)—select it in **Model Benchmark Arena** to run and rank it!"
                if is_cfg
                else f"No API key is saved for `{asked_prov}` yet—click **Configure API Keys** to add it persistently to SQLite, then evaluate it in Arena!"
            )
            top_note = f" Current #1 is `{ranked[0]['model']}` ({ranked[0]['accuracy']}%)." if ranked else ""
            return {
                "answer": f"`{asked_prov}` hasn't been evaluated on `{batch_id or 'this batch'}` yet. {cfg_note}{top_note}",
                "suggested_tab": "hub",
                "suggested_action": "open_keys" if not is_cfg else None,
                "source": "live_state",
            }
        if ranked:
            summary_list = ", ".join(f"#{i+1} `{m['model']}` ({m['accuracy']}%)" for i, m in enumerate(ranked[:5]))
            return {
                "answer": f"Live Leaderboard on `{batch_id}` ({len(ranked)} evaluated model(s)): {summary_list}.",
                "suggested_tab": "ranking",
                "suggested_action": None,
                "source": "live_state",
            }

    # 3. Hardest / strongest visual family or difficulty query
    if any(tok in q for tok in ["hardest", "weakest", "toughest", "easiest", "strongest", "best family", "worst family", "adversarial"]):
        if benchmark and benchmark.get("by_family"):
            fam_totals: dict[str, list[float]] = {}
            for _m, f_scores in benchmark["by_family"].items():
                for fname, acc in f_scores.items():
                    fam_totals.setdefault(fname, []).append(float(acc))
            fam_avgs = {k: round(sum(v) / len(v), 2) for k, v in fam_totals.items() if v}
            if fam_avgs:
                hardest = min(fam_avgs, key=lambda k: fam_avgs[k])
                easiest = max(fam_avgs, key=lambda k: fam_avgs[k])
                adv_cnt = benchmark.get("adversarial_failure_count", 0)
                return {
                    "answer": (
                        f"On `{batch_id}`: hardest visual family is **`{hardest}`** ({fam_avgs[hardest]}% avg accuracy) "
                        f"and strongest is **`{easiest}`** ({fam_avgs[easiest]}% avg). Total adversarial failures: **{adv_cnt}**."
                    ),
                    "suggested_tab": "results",
                    "suggested_action": None,
                    "source": "live_state",
                }

    # 4. Task count / pass rate / vault stats
    if any(tok in q for tok in ["how many task", "passed", "pass rate", "batch", "stats", "status", "vault", "sqlite"]):
        if manifest:
            return {
                "answer": (
                    f"Active batch **`{manifest.batch_id}`** has **{manifest.passed_count}/{manifest.total_requested}** "
                    f"tasks passing validation (**{manifest.pass_rate}%** pass rate, {manifest.total_retries} layout retries across "
                    f"{len(manifest.family_counts)} visual families). SQLite Vault currently archives **{vault_stats['tasks']}** tasks, "
                    f"**{vault_stats['eval_results']}** model verdicts, and **{key_status['external_configured']}/{key_status['total_external']}** external API keys."
                ),
                "suggested_tab": "inspector",
                "suggested_action": None,
                "source": "live_state",
            }

    # 5. Explanation questions (what does VisForge do / validation)
    if any(tok in q for tok in ["validat", "mutation", "overlap", "gate"]):
        return {
            "answer": (
                "**4-Gate Validation (`validator.py`):** Every generated image must pass (1) resolution `>= 1000×680`, "
                "(2) grayscale luminance contrast & dynamic range, (3) zero pairwise bounding-box overlaps or canvas clipping, "
                "and (4) 100% QA entity grounding in `ground_truth.json`."
            ),
            "suggested_tab": "inspector",
            "suggested_action": "mutation_audit",
            "source": "live_state",
        }

    if any(tok in q for tok in ["what does visforge", "what is visforge", "how does visforge", "ground truth", "zero hallucination"]):
        return {
            "answer": (
                "**VisForge** is a zero-hallucination **Visual Task Factory**: (1) generates deterministic `ground_truth.json` from a seed first, "
                "(2) renders crisp `image.png` programmatically across **11 real-world visual families** (zero LLM/diffusion drawing), "
                "(3) computes exact mathematical `qa.json` proofs, (4) enforces the 4-gate validator, and (5) benchmarks 5 active free-tier VLM providers + offline live."
            ),
            "suggested_tab": "inspector",
            "suggested_action": None,
            "source": "live_state",
        }

    # 6. LLM Fallback when GEMINI_API_KEY is configured
    context_summary = {
        "phase_number": phase_num,
        "active_batch": batch_id,
        "tasks_passed": f"{manifest.passed_count}/{manifest.total_requested}" if manifest else "0/0",
        "visual_families": len(manifest.family_counts) if manifest else 11,
        "leaderboard": valid_ranked[:6],
        "previous_cycle_ranking": prev_cycle_snap,
        "external_keys_configured": f"{key_status['external_configured']}/{key_status['total_external']}",
    }
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=gemini_key, http_options=types.HttpOptions(api_version="v1beta", timeout=8000))
            prompt = (
                "You are Nova, the spoken VisForge AI Guide. "
                "Answer the user's question clearly in 2-3 spoken-friendly sentences strictly using this live telemetry JSON:\n"
                f"{json.dumps(context_summary)}\n\nUser Question: {q_raw}"
            )
            resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
            txt = (resp.text or "").strip()
            if txt:
                return {
                    "answer": txt,
                    "suggested_tab": None,
                    "suggested_action": None,
                    "source": "gemini_llm",
                }
        except Exception:
            pass

    # 7. Clean structured fallback (zero keys or offline)
    top_str = f"#1 is `{valid_ranked[0]['model']}` ({valid_ranked[0]['accuracy']}%)" if valid_ranked else "No models evaluated yet"
    batch_str = f"`{manifest.batch_id}` ({manifest.passed_count}/{manifest.total_requested} tasks passing)" if manifest else "No batch loaded"
    return {
        "answer": (
            f"Hi, I'm Nova! Live VisForge Summary (Phase #{phase_num or 1}) — Batch: {batch_str}; Leaderboard: {top_str}; "
            f"External API keys configured: {key_status['external_configured']}/{key_status['total_external']}. "
            f"Try asking: *'Analyze the ranking graph'*, *'Who is #1 and why?'*, or *'Which model is fastest?'*."
        ),
        "suggested_tab": None,
        "suggested_action": None,
        "source": "structured_fallback",
    }
