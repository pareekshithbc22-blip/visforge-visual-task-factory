"""Batch generation orchestrator with stratified distribution, auto-retry, and continuous stream."""

from __future__ import annotations

import hashlib
import json
import random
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
    for p in sorted(root.iterdir(), key=lambda d: d.stat().st_mtime, reverse=True):
        mfile = p / "batch_manifest.json"
        if p.is_dir() and mfile.exists():
            manifests.append(BatchManifest.model_validate_json(mfile.read_text(encoding="utf-8")))
    return manifests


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
