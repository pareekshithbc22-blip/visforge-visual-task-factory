"""FastAPI server for VisForge — Adversarial Visual Task Factory & VLM Benchmark Studio."""

from __future__ import annotations

import io
import json
import os
import tempfile
import time
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from PIL import Image
from pydantic import BaseModel, Field

from factory.db import (
    clear_batch_eval_data,
    clear_verified_models,
    get_discovery_windows,
    get_vault_stats,
    hydrate_env_from_db,
    init_db,
    record_discovery_window,
    save_api_keys,
    sync_probe_cache_version,
)
from factory.evaluator import (
    PROBE_ENGINE_VERSION,
    PROVIDER_INFO,
    discover_live_models,
    discover_live_vision_models,
    evaluate_batch,
    evaluate_single_task_models,
    get_active_ready_models,
    get_model_catalog,
    get_provider_key_status,
)
from factory.generators import GENERATOR_REGISTRY
from factory.pipeline import (
    DEFAULT_OUTPUT_ROOT,
    append_stream_tasks,
    list_batches,
    load_batch_manifest,
    load_task_package,
    run_batch_pipeline,
)
from factory.schemas import (
    ApiKeysSaveRequest,
    BatchManifest,
    BenchmarkSummary,
    BoundingBox,
    Difficulty,
    DiscoveryWindowRequest,
    EvalRequest,
    HumanVerifyRequest,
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
    """Ensure a balanced 33-task batch (1 per 11 families x 3 difficulties) exists on startup."""
    existing = list_batches(output_root=OUTPUT_ROOT)
    has_balanced_33 = any(
        b.total_requested >= 33
        and len(b.family_counts) == len(VisualFamily)
        and len(b.difficulty_counts) == len(Difficulty)
        for b in existing
    )
    if not has_balanced_33:
        run_batch_pipeline(
            TaskConfig(seed=42, count=33, families=list(VisualFamily)),
            output_root=OUTPUT_ROOT,
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _sync_existing_batches_to_db()
    ensure_balanced_startup_batch()
    yield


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
    return {"status": "ok", "service": "visforge"}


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


class BotAskRequest(BaseModel):
    question: str
    active_batch_id: str | None = None


@app.post("/api/bot/ask")
def api_bot_ask(req: BotAskRequest) -> dict:
    """Live project, leaderboard, and VLM telemetry Q&A assistant backed by SQLite + batch reports."""
    from factory.db import get_ranking_snapshots

    q_raw = (req.question or "").strip()
    q = q_raw.lower()
    if not q_raw:
        return {
            "answer": "Ask me anything about VisForge—like 'Who is #1 right now?', 'What is Gemini's rank?', or 'Which visual family is hardest?'",
            "suggested_tab": None,
            "suggested_action": None,
            "source": "live_state",
        }

    # Resolve target batch
    batch_id = req.active_batch_id
    batches = list_batches(output_root=OUTPUT_ROOT)
    if not batch_id or not (OUTPUT_ROOT / batch_id / "batch_manifest.json").exists():
        batch_id = batches[0].batch_id if batches else None

    manifest = load_batch_manifest(batch_id, output_root=OUTPUT_ROOT) if batch_id else None
    benchmark = None
    ranking_history: list[dict] = []
    if batch_id:
        bench_path = OUTPUT_ROOT / batch_id / "benchmark_report.json"
        if bench_path.exists():
            try:
                benchmark = json.loads(bench_path.read_text(encoding="utf-8"))
            except Exception:
                benchmark = None
        hist_path = OUTPUT_ROOT / batch_id / "ranking_history.json"
        if hist_path.exists():
            try:
                loaded = json.loads(hist_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    ranking_history = loaded
            except Exception:
                ranking_history = []
        if not ranking_history:
            ranking_history = get_ranking_snapshots(batch_id, output_root=OUTPUT_ROOT)

    key_status = get_provider_key_status()
    vault_stats = get_vault_stats(output_root=OUTPUT_ROOT)

    ranked: list[dict] = []
    if ranking_history:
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

    # 1. Exact #1 / leader query
    if any(tok in q for tok in ["#1", "number 1", "number one", "first place", "leading", "leader", "winner", "top model", "best model"]):
        if not valid_ranked:
            return {
                "answer": f"No model with answered responses has been ranked yet for batch `{batch_id or 'none'}`. Open Model Benchmark Arena to run an evaluation!",
                "suggested_tab": "arena",
                "suggested_action": None,
                "source": "live_state",
            }
        top = valid_ranked[0]
        ans_cnt = top.get("answered_count", top.get("total_count", 0) - top.get("error_count", 0))
        runner = f" Runner-up (#2): `{valid_ranked[1]['model']}` at {valid_ranked[1]['accuracy']}%." if len(valid_ranked) > 1 else ""
        return {
            "answer": (
                f"**#1 Right Now** on `{batch_id}` is **`{top['model']}`** ({top.get('provider', 'offline')}) "
                f"with **{top['accuracy']}%** accuracy ({top['correct_count']}/{ans_cnt} answered, "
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
                "suggested_tab": None if not is_cfg else "arena",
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
                    "suggested_tab": "arena",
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
                "and (4) 100% QA entity grounding in `ground_truth.json`. You can verify **5/5** fault injections live in Tab 4!"
            ),
            "suggested_tab": "export",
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
            "suggested_tab": "studio",
            "suggested_action": None,
            "source": "live_state",
        }

    # 6. LLM Fallback when GEMINI_API_KEY is configured
    context_summary = {
        "active_batch": batch_id,
        "tasks_passed": f"{manifest.passed_count}/{manifest.total_requested}" if manifest else "0/0",
        "pass_rate_pct": manifest.pass_rate if manifest else 0,
        "visual_families": len(manifest.family_counts) if manifest else 11,
        "leaderboard": ranked[:6],
        "external_keys_configured": f"{key_status['external_configured']}/{key_status['total_external']}",
        "sqlite_vault": vault_stats,
    }
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        try:
            from google import genai

            client = genai.Client(api_key=gemini_key)
            prompt = (
                "You are VisForge Bot, a helpful concise AI guide for the VisForge Adversarial Visual Task Factory app. "
                "Answer the user's question in 2-3 clear sentences strictly using this live telemetry JSON:\n"
                f"{json.dumps(context_summary)}\n\nUser Question: {q_raw}"
            )
            resp = client.models.generate_content(model="gemini-3.8-flash", contents=prompt)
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
    top_str = f"#1 is `{ranked[0]['model']}` ({ranked[0]['accuracy']}%)" if ranked else "No models evaluated yet"
    batch_str = f"`{manifest.batch_id}` ({manifest.passed_count}/{manifest.total_requested} tasks passing)" if manifest else "No batch loaded"
    return {
        "answer": (
            f"Live VisForge Summary — Batch: {batch_str}; Leaderboard: {top_str}; "
            f"External API keys configured: {key_status['external_configured']}/{key_status['total_external']}. "
            f"Try asking: *'Who is #1 right now?'*, *'What is Gemini's rank?'*, *'Which family is hardest?'*, or tell me which tab to open!"
        ),
        "suggested_tab": None,
        "suggested_action": None,
        "source": "structured_fallback",
    }
