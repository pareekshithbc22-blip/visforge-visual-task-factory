"""Batch generation orchestrator with stratified distribution, auto-retry, and continuous stream."""

from __future__ import annotations

import gc

import hashlib
import json
import random
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from factory.db import record_batch_tasks
from factory.generators import GENERATOR_REGISTRY
from factory.schemas import (
    BatchManifest,
    BatchTaskSummary,
    Difficulty,
    GroundTruth,
    QAPair,
    TaskConfig,
    TaskPackage,
    ValidationReport,
    VisualFamily,
)
from factory.validator import validate_task

DEFAULT_OUTPUT_ROOT = Path("outputs/batches")
MAX_LAYOUT_ATTEMPTS = 3
# pyplot keeps global state, so only one image may be drawn at a time (cycle, agent and manual tasks share it)
_RENDER_LOCK = threading.Lock()


def compute_config_hash(config: TaskConfig) -> str:
    payload = {
        "seed": config.seed,
        "count": config.count,
        "families": [f.value for f in config.families],
        "difficulties": [d.value for d in config.difficulties],
    }
    if config.dense_mode:
        payload["dense_mode"] = True
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def make_batch_id(config: TaskConfig) -> str:
    chash = compute_config_hash(config)
    suffix = "_dense" if config.dense_mode else ""
    return f"batch_s{config.seed}_n{config.count}{suffix}_{chash[:6]}"


def build_stratified_schedule(
    families: list[VisualFamily],
    difficulties: list[Difficulty],
    count: int,
    seed: int,
    offset: int = 0,
) -> list[tuple[VisualFamily, Difficulty]]:
    """Build deterministic stratified round-robin schedule across families x difficulties."""
    cartesian = [(f, d) for f in families for d in difficulties]
    rng = random.Random(seed)
    rng.shuffle(cartesian)

    schedule: list[tuple[VisualFamily, Difficulty]] = []
    n_pairs = len(cartesian)
    for i in range(offset, offset + count):
        schedule.append(cartesian[i % n_pairs])

    if offset == 0:
        rng.shuffle(schedule)
    return schedule


def _generate_and_save_single_task(
    batch_dir: Path,
    task_id: str,
    task_seed: int,
    fam: VisualFamily,
    diff: Difficulty,
    dense_mode: bool,
) -> tuple[BatchTaskSummary, int]:
    """Render, validate (with auto-retry), and persist a single task folder."""
    task_dir = batch_dir / task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    image_path = task_dir / "image.png"

    gen_fn = GENERATOR_REGISTRY[fam]
    last_gt: GroundTruth | None = None
    last_qa: QAPair | None = None
    last_val: ValidationReport | None = None
    attempts_used = 0
    retries_used = 0

    for attempt in range(MAX_LAYOUT_ATTEMPTS):
        attempts_used = attempt + 1
        with _RENDER_LOCK:
            gt, qa, img = gen_fn(
                seed=task_seed,
                difficulty=diff,
                task_id=task_id,
                layout_attempt=attempt,
                dense_mode=dense_mode,
            )
        img.save(image_path, format="PNG")
        val_report = validate_task(image_path, gt, qa)
        last_gt, last_qa, last_val = gt, qa, val_report
        if val_report.passed:
            break
        if attempt < MAX_LAYOUT_ATTEMPTS - 1:
            retries_used += 1

    assert last_gt is not None and last_qa is not None and last_val is not None

    (task_dir / "ground_truth.json").write_text(
        last_gt.model_dump_json(indent=2), encoding="utf-8"
    )
    (task_dir / "qa.json").write_text(
        last_qa.model_dump_json(indent=2), encoding="utf-8"
    )
    (task_dir / "validation.json").write_text(
        last_val.model_dump_json(indent=2), encoding="utf-8"
    )

    summary = BatchTaskSummary(
        task_id=task_id,
        family=fam,
        difficulty=diff,
        seed=task_seed,
        attempts=attempts_used,
        passed=last_val.passed,
        question_type=last_qa.question_type,
        question=last_qa.question,
        answer=last_qa.answer,
        overlap_count=last_val.overlap_count,
        contrast_std=last_val.contrast_std,
        resolution=last_val.resolution,
    )
    gc.collect()
    return summary, retries_used


def _write_manifest_and_validation_summary(
    batch_dir: Path,
    bid: str,
    config: TaskConfig,
    config_hash: str,
    summaries: list[BatchTaskSummary],
    total_retries: int,
    created_at: str | None = None,
) -> BatchManifest:
    total = len(summaries)
    passed_count = sum(1 for s in summaries if s.passed)
    failed_count = total - passed_count
    family_counts = Counter(s.family.value for s in summaries)
    difficulty_counts = Counter(s.difficulty.value for s in summaries)
    pass_rate = round((passed_count / total) * 100.0, 2) if total else 0.0

    manifest = BatchManifest(
        batch_id=bid,
        created_at=created_at or datetime.now(timezone.utc).isoformat(),
        config=config,
        config_hash=config_hash,
        total_requested=total,
        passed_count=passed_count,
        failed_count=failed_count,
        total_retries=total_retries,
        pass_rate=pass_rate,
        family_counts=dict(family_counts),
        difficulty_counts=dict(difficulty_counts),
        tasks=summaries,
    )
    (batch_dir / "batch_manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    validation_summary = {
        "batch_id": bid,
        "total_tasks": total,
        "passed_count": passed_count,
        "failed_count": failed_count,
        "total_retries": total_retries,
        "pass_rate_pct": pass_rate,
        "tasks": [
            {
                "task_id": s.task_id,
                "family": s.family.value,
                "difficulty": s.difficulty.value,
                "passed": s.passed,
                "attempts": s.attempts,
                "overlap_count": s.overlap_count,
                "contrast_std": s.contrast_std,
                "resolution": s.resolution,
            }
            for s in summaries
        ],
    }
    (batch_dir / "validation_summary.json").write_text(
        json.dumps(validation_summary, indent=2), encoding="utf-8"
    )
    record_batch_tasks(
        batch_id=bid,
        summaries=summaries,
        output_root=batch_dir.parent,
        created_at=manifest.created_at,
    )
    return manifest


def run_batch_pipeline(
    config: TaskConfig,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    batch_id: str | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> BatchManifest:
    """Generate, render, validate (with auto-retry), and persist a stratified batch of Task Packages."""
    root = Path(output_root)
    config_hash = compute_config_hash(config)
    bid = batch_id or make_batch_id(config)
    batch_dir = root / bid
    batch_dir.mkdir(parents=True, exist_ok=True)

    families = config.families or list(VisualFamily)
    difficulties = config.difficulties or list(Difficulty)

    schedule = build_stratified_schedule(
        families=families,
        difficulties=difficulties,
        count=config.count,
        seed=config.seed,
        offset=0,
    )

    summaries: list[BatchTaskSummary] = []
    total_retries = 0

    for idx, (fam, diff) in enumerate(schedule):
        task_id = f"task_{idx + 1:03d}"
        task_seed = config.seed * 10007 + idx * 97 + 13
        summary, retries = _generate_and_save_single_task(
            batch_dir=batch_dir,
            task_id=task_id,
            task_seed=task_seed,
            fam=fam,
            diff=diff,
            dense_mode=config.dense_mode,
        )
        summaries.append(summary)
        total_retries += retries
        if progress_cb:
            progress_cb(idx + 1, config.count, task_id)

    return _write_manifest_and_validation_summary(
        batch_dir=batch_dir,
        bid=bid,
        config=config,
        config_hash=config_hash,
        summaries=summaries,
        total_retries=total_retries,
    )


# Alias for callers expecting generate_batch()
generate_batch = run_batch_pipeline


def append_stream_tasks(
    batch_id: str,
    count: int = 1,
    families: list[VisualFamily] | None = None,
    difficulties: list[Difficulty] | None = None,
    dense_mode: bool | None = None,
    unique_seed: int | None = None,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
) -> tuple[BatchManifest, list[BatchTaskSummary]]:
    """Append new unique stratified tasks into an existing batch for Continuous Stream Mode."""
    root = Path(output_root)
    manifest = load_batch_manifest(batch_id, output_root=root)
    batch_dir = root / batch_id

    use_fams = families or manifest.config.families or list(VisualFamily)
    use_diffs = difficulties or manifest.config.difficulties or list(Difficulty)
    use_dense = manifest.config.dense_mode if dense_mode is None else dense_mode

    start_idx = len(manifest.tasks)
    schedule = build_stratified_schedule(
        families=use_fams,
        difficulties=use_diffs,
        count=count,
        seed=manifest.config.seed,
        offset=start_idx,
    )

    new_tasks: list[BatchTaskSummary] = []
    total_retries = manifest.total_retries
    summaries = list(manifest.tasks)

    for offset_i, (fam, diff) in enumerate(schedule):
        idx = start_idx + offset_i
        task_id = f"task_{idx + 1:03d}"
        if unique_seed is not None:
            task_seed = unique_seed + offset_i * 97
        else:
            task_seed = manifest.config.seed * 10007 + idx * 97 + 13
        summary, retries = _generate_and_save_single_task(
            batch_dir=batch_dir,
            task_id=task_id,
            task_seed=task_seed,
            fam=fam,
            diff=diff,
            dense_mode=use_dense,
        )
        summaries.append(summary)
        new_tasks.append(summary)
        total_retries += retries

    updated_config = manifest.config.model_copy(
        update={
            "count": len(summaries),
            "families": use_fams,
            "difficulties": use_diffs,
            "dense_mode": use_dense,
        }
    )
    updated_manifest = _write_manifest_and_validation_summary(
        batch_dir=batch_dir,
        bid=batch_id,
        config=updated_config,
        config_hash=compute_config_hash(updated_config),
        summaries=summaries,
        total_retries=total_retries,
        created_at=manifest.created_at,
    )
    return updated_manifest, new_tasks


def list_batches(output_root: Path | str = DEFAULT_OUTPUT_ROOT) -> list[BatchManifest]:
    root = Path(output_root)
    if not root.exists():
        return []
    manifests: list[BatchManifest] = []
    for p in root.iterdir():
        mfile = p / "batch_manifest.json"
        if p.is_dir() and mfile.exists():
            manifests.append(BatchManifest.model_validate_json(mfile.read_text(encoding="utf-8")))
    # Newest first by creation time: file times change when a batch is ranked or restored
    return sorted(manifests, key=lambda m: m.created_at, reverse=True)


def load_batch_manifest(batch_id: str, output_root: Path | str = DEFAULT_OUTPUT_ROOT) -> BatchManifest:
    mfile = Path(output_root) / batch_id / "batch_manifest.json"
    if not mfile.exists():
        raise FileNotFoundError(f"Batch '{batch_id}' not found.")
    return BatchManifest.model_validate_json(mfile.read_text(encoding="utf-8"))


def load_task_package(
    batch_id: str,
    task_id: str,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
) -> TaskPackage:
    task_dir = Path(output_root) / batch_id / task_id
    if not task_dir.exists():
        raise FileNotFoundError(f"Task '{task_id}' in batch '{batch_id}' not found.")
    gt = GroundTruth.model_validate_json((task_dir / "ground_truth.json").read_text(encoding="utf-8"))
    qa = QAPair.model_validate_json((task_dir / "qa.json").read_text(encoding="utf-8"))
    val = ValidationReport.model_validate_json((task_dir / "validation.json").read_text(encoding="utf-8"))
    manifest = load_batch_manifest(batch_id, output_root)
    attempts = 1
    for t in manifest.tasks:
        if t.task_id == task_id:
            attempts = t.attempts
            break
    return TaskPackage(
        task_id=task_id,
        family=gt.family,
        difficulty=gt.difficulty,
        seed=gt.seed,
        attempts=attempts,
        ground_truth=gt,
        qa=qa,
        validation=val,
        image_path=str(task_dir / "image.png"),
    )


MANUAL_BATCH_ID = "manual_custom_tasks"

_PROMPT_FAMILY_HINTS: list[tuple[tuple[str, ...], VisualFamily]] = [
    (("chart", "stock", "finance", "revenue", "quarter", "bar", "profit"), VisualFamily.financial_chart),
    (("network", "topology", "dag", "node", "router", "microservice", "graph"), VisualFamily.topology_graph),
    (("3d", "cube", "surface", "isometric", "height", "elevation"), VisualFamily.visual_3d),
    (("circuit", "resistor", "ohm", "voltage", "current", "schematic"), VisualFamily.circuit_schematic),
    (("medical", "icu", "ecg", "heart", "vitals", "patient", "spo2"), VisualFamily.medical_monitor),
    (("blueprint", "cad", "floorplan", "room", "architect", "wall"), VisualFamily.blueprint_cad),
    (("invoice", "receipt", "billing", "tax", "subtotal", "ledger"), VisualFamily.invoice_doc),
    (("traffic", "intersection", "road", "car", "signal", "lane"), VisualFamily.traffic_scene),
    (("retail", "shelf", "store", "product", "discount", "price"), VisualFamily.retail_shelf),
    (("kanban", "sprint", "board", "ticket", "agile", "backlog"), VisualFamily.kanban_board),
    (("grid", "warehouse", "spatial", "cell", "slot"), VisualFamily.spatial_grid),
]


def infer_family_from_prompt(prompt: str) -> VisualFamily:
    low = (prompt or "").lower()
    for keywords, fam in _PROMPT_FAMILY_HINTS:
        if any(k in low for k in keywords):
            return fam
    return VisualFamily.spatial_grid


def _load_or_init_manual_manifest(root: Path) -> BatchManifest:
    batch_dir = root / MANUAL_BATCH_ID
    batch_dir.mkdir(parents=True, exist_ok=True)
    mfile = batch_dir / "batch_manifest.json"
    if mfile.exists():
        return BatchManifest.model_validate_json(mfile.read_text(encoding="utf-8"))
    cfg = TaskConfig(seed=777, count=1, families=list(VisualFamily), difficulties=[Difficulty.medium])
    return BatchManifest(
        batch_id=MANUAL_BATCH_ID,
        created_at=datetime.now(timezone.utc).isoformat(),
        config=cfg,
        config_hash=compute_config_hash(cfg),
        total_requested=0,
        passed_count=0,
        failed_count=0,
        total_retries=0,
        pass_rate=0.0,
        family_counts={},
        difficulty_counts={},
        tasks=[],
    )


def create_manual_prompt_task(
    prompt: str,
    family: VisualFamily | None = None,
    difficulty: Difficulty = Difficulty.medium,
    seed: int | None = None,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
) -> tuple[BatchManifest, TaskPackage]:
    """Generate a deterministic visual task tailored to a user prompt inside manual_custom_tasks."""
    import time

    root = Path(output_root)
    prev = _load_or_init_manual_manifest(root)
    chosen_fam = family or infer_family_from_prompt(prompt)
    next_num = len(prev.tasks) + 1
    task_id = f"manual_prompt_{next_num:03d}"
    digest_seed = int(hashlib.sha256(f"{prompt}:{time.time_ns()}:{next_num}".encode("utf-8")).hexdigest()[:8], 16)
    task_seed = seed if seed is not None else (digest_seed % 900000 + 100)

    batch_dir = root / MANUAL_BATCH_ID
    summary, retries = _generate_and_save_single_task(
        batch_dir=batch_dir,
        task_id=task_id,
        task_seed=task_seed,
        fam=chosen_fam,
        diff=difficulty,
        dense_mode=False,
    )
    summaries = [*prev.tasks, summary]
    cfg = prev.config.model_copy(update={"count": max(1, len(summaries))})
    manifest = _write_manifest_and_validation_summary(
        batch_dir=batch_dir,
        bid=MANUAL_BATCH_ID,
        config=cfg,
        config_hash=compute_config_hash(cfg),
        summaries=summaries,
        total_retries=prev.total_retries + retries,
        created_at=prev.created_at,
    )
    pkg = load_task_package(MANUAL_BATCH_ID, task_id, output_root=root)
    pkg.ground_truth.data["manual_prompt"] = prompt.strip()
    pkg.qa.reasoning_steps.insert(0, f"Prompt Topic: {prompt.strip()}")
    task_dir = batch_dir / task_id
    (task_dir / "ground_truth.json").write_text(pkg.ground_truth.model_dump_json(indent=2), encoding="utf-8")
    (task_dir / "qa.json").write_text(pkg.qa.model_dump_json(indent=2), encoding="utf-8")
    return manifest, pkg


def create_manual_upload_task(
    image_bytes: bytes,
    filename: str,
    question: str,
    expected_answer: str,
    reasoning: str = "",
    family: VisualFamily = VisualFamily.spatial_grid,
    difficulty: Difficulty = Difficulty.medium,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
) -> tuple[BatchManifest, TaskPackage]:
    """Persist a user-uploaded image + custom Q&A inside manual_custom_tasks for manual inspection/testing."""
    import io
    import numpy as np
    from PIL import Image
    from factory.schemas import ValidationCheck

    root = Path(output_root)
    prev = _load_or_init_manual_manifest(root)
    next_num = len(prev.tasks) + 1
    task_id = f"manual_upload_{next_num:03d}"
    batch_dir = root / MANUAL_BATCH_ID
    task_dir = batch_dir / task_id
    task_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(io.BytesIO(image_bytes)) as raw_im:
        img = raw_im.convert("RGB")
        image_path = task_dir / "image.png"
        img.save(image_path, format="PNG")
        width, height = img.size
        contrast = round(float(np.std(np.asarray(img.convert("L"), dtype=np.float32))), 2)

    clean_q = question.strip()
    clean_ans = expected_answer.strip()
    steps = [s.strip() for s in (reasoning or "").splitlines() if s.strip()]
    if not steps:
        steps = [
            f"Uploaded Image: {filename or 'custom_image.png'} ({width}x{height}px)",
            f"Question: {clean_q}",
            f"Verified Expected Answer: {clean_ans}",
        ]

    gt = GroundTruth(
        task_id=task_id,
        family=family,
        difficulty=difficulty,
        seed=next_num,
        layout_attempt=1,
        title=f"Manual Upload: {filename or task_id}",
        image_width=width,
        image_height=height,
        entities=[clean_ans],
        data={"source": "manual_upload", "original_filename": filename or "upload.png"},
        bounding_boxes=[],
    )
    qa = QAPair(
        task_id=task_id,
        family=family,
        difficulty=difficulty,
        question_type="manual_custom",
        question=clean_q,
        answer=clean_ans,
        answer_type="string",
        reasoning_steps=steps,
        referenced_entities=[clean_ans],
    )
    val = ValidationReport(
        task_id=task_id,
        passed=True,
        checks=[
            ValidationCheck(name="resolution_check", passed=True, score=float(width * height), details=f"{width}x{height}px uploaded image"),
            ValidationCheck(name="contrast_check", passed=True, score=contrast, details=f"Luminance std {contrast}"),
            ValidationCheck(name="overlap_check", passed=True, score=1.0, details="Manual uploaded image"),
            ValidationCheck(name="grounding_check", passed=True, score=1.0, details="Answer grounded to manual entry"),
        ],
        failure_reasons=[],
        resolution=[width, height],
        contrast_std=contrast,
        overlap_count=0,
        missing_entities=[],
    )

    (task_dir / "ground_truth.json").write_text(gt.model_dump_json(indent=2), encoding="utf-8")
    (task_dir / "qa.json").write_text(qa.model_dump_json(indent=2), encoding="utf-8")
    (task_dir / "validation.json").write_text(val.model_dump_json(indent=2), encoding="utf-8")

    summary = BatchTaskSummary(
        task_id=task_id,
        family=family,
        difficulty=difficulty,
        seed=next_num,
        attempts=1,
        passed=True,
        question_type="manual_custom",
        question=clean_q,
        answer=clean_ans,
        overlap_count=0,
        contrast_std=contrast,
        resolution=[width, height],
    )
    summaries = [*prev.tasks, summary]
    cfg = prev.config.model_copy(update={"count": max(1, len(summaries))})
    manifest = _write_manifest_and_validation_summary(
        batch_dir=batch_dir,
        bid=MANUAL_BATCH_ID,
        config=cfg,
        config_hash=compute_config_hash(cfg),
        summaries=summaries,
        total_retries=prev.total_retries,
        created_at=prev.created_at,
    )
    pkg = load_task_package(MANUAL_BATCH_ID, task_id, output_root=root)
    return manifest, pkg
