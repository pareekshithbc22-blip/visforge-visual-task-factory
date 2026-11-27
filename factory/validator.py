"""Automated Quality & Grounding Validation Gate for VisForge."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from factory.schemas import (
    BoundingBox,
    GroundTruth,
    QAPair,
    ValidationCheck,
    ValidationReport,
)

MIN_WIDTH = 1000
MIN_HEIGHT = 680
MIN_CONTRAST_STD = 18.0
MIN_DYNAMIC_RANGE = 80.0
OVERLAP_TOLERANCE_PX = 2.0


def _intersection_area(a: BoundingBox, b: BoundingBox) -> float:
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    # Ignore negligible 1-2px grazing
    if (ix1 - ix0) <= OVERLAP_TOLERANCE_PX or (iy1 - iy0) <= OVERLAP_TOLERANCE_PX:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def validate_task(
    image_path: str | Path,
    ground_truth: GroundTruth,
    qa: QAPair,
) -> ValidationReport:
    """Run all 4 automated quality, readability, anti-overlap, and grounding checks."""
    img_p = Path(image_path)
    checks: list[ValidationCheck] = []
    failure_reasons: list[str] = []

    # 1. Image existence & minimum resolution (>= 900x600)
    resolution = [0, 0]
    res_passed = False
    img_arr = None
    if img_p.exists():
        try:
            with Image.open(img_p) as im:
                w, h = im.size
                resolution = [w, h]
                res_passed = w >= MIN_WIDTH and h >= MIN_HEIGHT
                img_arr = np.asarray(im.convert("L"), dtype=np.float32)
        except Exception as exc:
            failure_reasons.append(f"Image unreadable: {exc}")
    else:
        failure_reasons.append(f"Image file missing: {img_p}")

    if not res_passed and img_p.exists() and resolution != [0, 0]:
        failure_reasons.append(
            f"Resolution {resolution[0]}x{resolution[1]} below minimum {MIN_WIDTH}x{MIN_HEIGHT}."
        )
    checks.append(
        ValidationCheck(
            name="resolution_check",
            passed=res_passed,
            score=1.0 if res_passed else 0.0,
            details=f"Resolution {resolution[0]}x{resolution[1]} (min {MIN_WIDTH}x{MIN_HEIGHT})",
        )
    )

    # 2. Contrast & non-blank variance check
    contrast_std = 0.0
    dyn_range = 0.0
    contrast_passed = False
    if img_arr is not None and img_arr.size > 0:
        contrast_std = float(np.std(img_arr))
        dyn_range = float(np.max(img_arr) - np.min(img_arr))
        contrast_passed = contrast_std >= MIN_CONTRAST_STD and dyn_range >= MIN_DYNAMIC_RANGE
        if not contrast_passed:
            failure_reasons.append(
                f"Low contrast/blank image: std={contrast_std:.2f} (min {MIN_CONTRAST_STD}), range={dyn_range:.1f}."
            )
    else:
        failure_reasons.append("Contrast check skipped because image failed to load.")

    checks.append(
        ValidationCheck(
            name="contrast_check",
            passed=contrast_passed,
            score=round(min(1.0, contrast_std / 50.0), 3),
            details=f"Luminance std={contrast_std:.2f}, range={dyn_range:.1f}",
        )
    )

    # 3. Bounding-box collision & clipping check
    w_lim = resolution[0] if resolution[0] > 0 else ground_truth.image_width
    h_lim = resolution[1] if resolution[1] > 0 else ground_truth.image_height
    active_boxes = [b for b in ground_truth.bounding_boxes if b.check_overlap]
    overlaps: list[str] = []
    clipped: list[str] = []

    for b in active_boxes:
        if b.x0 < -2.0 or b.y0 < -2.0 or b.x1 > w_lim + 2.0 or b.y1 > h_lim + 2.0:
            clipped.append(f"{b.label}({b.x0:.0f},{b.y0:.0f},{b.x1:.0f},{b.y1:.0f})")

    n_boxes = len(active_boxes)
    for i in range(n_boxes):
        bi = active_boxes[i]
        for j in range(i + 1, n_boxes):
            bj = active_boxes[j]
            area = _intersection_area(bi, bj)
            if area > 0.0:
                overlaps.append(f"{bi.label} <-> {bj.label} ({area:.0f}px^2)")

    overlap_count = len(overlaps) + len(clipped)
    missing_bboxes = n_boxes == 0
    layout_passed = overlap_count == 0 and not missing_bboxes
    if missing_bboxes:
        failure_reasons.append("No active bounding boxes registered for overlap/clipping verification.")
    if overlaps:
        failure_reasons.append(f"Overlapping boxes ({len(overlaps)}): {', '.join(overlaps[:5])}")
    if clipped:
        failure_reasons.append(f"Clipped boxes ({len(clipped)}): {', '.join(clipped[:5])}")

    checks.append(
        ValidationCheck(
            name="overlap_check",
            passed=layout_passed,
            score=0.0 if missing_bboxes else (1.0 if layout_passed else max(0.0, 1.0 - 0.2 * overlap_count)),
            details=f"{len(active_boxes)} boxes checked; {len(overlaps)} overlaps, {len(clipped)} clipped",
        )
    )

    # 4. Ground-truth determinism & entity-grounding check
    entity_set = set(ground_truth.entities)
    missing_entities = [e for e in qa.referenced_entities if e not in entity_set]
    grounding_passed = (
        len(missing_entities) == 0
        and len(qa.referenced_entities) > 0
        and bool(qa.answer.strip())
        and len(qa.reasoning_steps) > 0
    )
    if missing_entities:
        failure_reasons.append(f"Ungrounded QA entities: {missing_entities}")
    if not qa.answer.strip():
        failure_reasons.append("Empty ground-truth answer.")
    if not qa.reasoning_steps:
        failure_reasons.append("Missing reasoning steps.")

    checks.append(
        ValidationCheck(
            name="grounding_check",
            passed=grounding_passed,
            score=1.0 if grounding_passed else 0.0,
            details=f"Verified {len(qa.referenced_entities)} referenced entities against ground_truth.json",
        )
    )

    overall_passed = all(c.passed for c in checks)
    return ValidationReport(
        task_id=ground_truth.task_id,
        passed=overall_passed,
        checks=checks,
        failure_reasons=failure_reasons,
        resolution=resolution,
        contrast_std=round(contrast_std, 2),
        overlap_count=overlap_count,
        missing_entities=missing_entities,
    )
