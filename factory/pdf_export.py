"""Thread-safe multi-page PDF generator for VisForge Tasks & Evaluation Results."""

from __future__ import annotations

import io
import textwrap
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from PIL import Image

from factory.schemas import BatchManifest, TaskPackage


def _ftext(fig: Figure, x: float, y: float, s: Any, **kwargs: Any) -> None:
    """Render plain text onto Figure without Matplotlib interpreting '$' pairs as TeX math."""
    fig.text(x, y, str(s), parse_math=False, **kwargs)


def _wrap_block(text: str, width: int = 58, max_lines: int = 6) -> str:
    lines: list[str] = []
    for raw_line in str(text or "").splitlines():
        wrapped = textwrap.wrap(raw_line, width=width) or [""]
        lines.extend(wrapped)
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + [lines[max_lines - 1][: max(0, width - 3)] + "..."]
    return "\n".join(lines)


def build_tasks_pdf(
    batch_dir: Path,
    manifest: BatchManifest,
    packages: list[TaskPackage],
) -> bytes:
    """Build a multi-page PDF containing all tasks (image, question, truth answer, and math proof)."""
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        if not packages:
            fig = Figure(figsize=(8.5, 11.0), dpi=150)
            _ftext(fig, 0.08, 0.9, f"VisForge Tasks Export — {manifest.batch_id}", fontsize=15, fontweight="bold")
            _ftext(fig, 0.08, 0.85, "No tasks available in this batch.", fontsize=11)
            pdf.savefig(fig)
            return buf.getvalue()

        per_page = 2
        total_pages = (len(packages) + per_page - 1) // per_page
        for page_idx in range(total_pages):
            fig = Figure(figsize=(8.5, 11.0), dpi=150)
            fig.patch.set_facecolor("#ffffff")
            _ftext(
                fig,
                0.05,
                0.965,
                f"VisForge Task Inspector Export • {manifest.batch_id}",
                fontsize=12,
                fontweight="bold",
                color="#0f172a",
            )
            _ftext(
                fig,
                0.95,
                0.965,
                f"Page {page_idx + 1}/{total_pages} • {len(packages)} Tasks",
                fontsize=9,
                color="#475569",
                ha="right",
            )

            slice_pkgs = packages[page_idx * per_page : (page_idx + 1) * per_page]
            for slot, pkg in enumerate(slice_pkgs):
                y_top = 0.92 if slot == 0 else 0.47
                y_bot = 0.51 if slot == 0 else 0.06
                box_h = y_top - y_bot

                # Card border
                border_ax = fig.add_axes([0.045, y_bot, 0.91, box_h])
                border_ax.set_xticks([])
                border_ax.set_yticks([])
                for sp in border_ax.spines.values():
                    sp.set_edgecolor("#cbd5e1")
                    sp.set_linewidth(1.0)
                border_ax.set_facecolor("#f8fafc")

                # Left Image
                img_ax = fig.add_axes([0.06, y_bot + 0.03, 0.39, box_h - 0.06])
                img_ax.axis("off")
                img_path = Path(pkg.image_path)
                if not img_path.exists():
                    img_path = batch_dir / pkg.task_id / "image.png"
                if img_path.exists():
                    with Image.open(img_path) as im:
                        img_ax.imshow(im.convert("RGB"))
                else:
                    img_ax.text(0.5, 0.5, "Image missing", ha="center", va="center", fontsize=9, parse_math=False)

                # Right Text Details
                txt_x = 0.47
                _ftext(
                    fig,
                    txt_x,
                    y_top - 0.032,
                    f"{pkg.task_id}   |   {pkg.family.value}   |   {pkg.difficulty.value.upper()}   |   seed={pkg.seed}",
                    fontsize=9.5,
                    fontweight="bold",
                    color="#1e293b",
                )

                q_wrapped = _wrap_block(pkg.qa.question, width=54, max_lines=4)
                _ftext(fig, txt_x, y_top - 0.068, "Question:", fontsize=8.5, fontweight="bold", color="#334155")
                _ftext(fig, txt_x, y_top - 0.088, q_wrapped, fontsize=8.5, color="#0f172a", va="top")

                ans_line = f"{pkg.qa.answer} {pkg.qa.unit or ''}".strip()
                _ftext(
                    fig,
                    txt_x,
                    y_top - 0.175,
                    f"Ground-Truth Answer:  {ans_line}",
                    fontsize=9,
                    fontweight="bold",
                    color="#047857",
                )

                steps_text = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(pkg.qa.reasoning_steps or []))
                proof_wrapped = _wrap_block(steps_text, width=56, max_lines=8)
                _ftext(fig, txt_x, y_top - 0.212, "Step-by-Step Mathematical Proof:", fontsize=8.5, fontweight="bold", color="#334155")
                _ftext(
                    fig,
                    txt_x,
                    y_top - 0.232,
                    proof_wrapped,
                    fontsize=7.8,
                    color="#334155",
                    family="monospace",
                    va="top",
                )

            pdf.savefig(fig)
    return buf.getvalue()


def build_results_pdf(
    batch_dir: Path,
    report: dict[str, Any],
) -> bytes:
    """Build a multi-page PDF with Leaderboard Summary + Cycle Questions & Per-Model Verdicts."""
    buf = io.BytesIO()
    batch_id = str(report.get("batch_id") or batch_dir.name)
    summaries = list(report.get("model_summaries") or [])
    summaries.sort(
        key=lambda s: (
            0 if s.get("answered_count", s.get("total_count", 0) - s.get("error_count", 0)) > 0 and s.get("status") != "API_ERROR" else 1,
            -float(s.get("accuracy", 0.0)),
            float(s.get("avg_latency_ms", 0.0)),
        )
    )
    rows = list(report.get("question_matrix") or [])

    with PdfPages(buf) as pdf:
        # Page 1: Leaderboard Summary
        fig1 = Figure(figsize=(8.5, 11.0), dpi=150)
        fig1.patch.set_facecolor("#ffffff")
        _ftext(fig1, 0.05, 0.955, f"VisForge Evaluation Results • {batch_id}", fontsize=14, fontweight="bold", color="#0f172a")
        _ftext(
            fig1,
            0.05,
            0.93,
            f"Evaluated At: {report.get('evaluated_at', '--')}   |   Tasks: {report.get('total_tasks', len(rows))}   |   Models: {len(summaries)}",
            fontsize=9,
            color="#475569",
        )

        y_cur = 0.88
        _ftext(fig1, 0.05, y_cur, "Rank", fontsize=9, fontweight="bold", color="#1e293b")
        _ftext(fig1, 0.11, y_cur, "Model", fontsize=9, fontweight="bold", color="#1e293b")
        _ftext(fig1, 0.49, y_cur, "Provider", fontsize=9, fontweight="bold", color="#1e293b")
        _ftext(fig1, 0.61, y_cur, "Accuracy", fontsize=9, fontweight="bold", color="#1e293b")
        _ftext(fig1, 0.72, y_cur, "Correct/Total", fontsize=9, fontweight="bold", color="#1e293b")
        _ftext(fig1, 0.86, y_cur, "Latency", fontsize=9, fontweight="bold", color="#1e293b")
        y_cur -= 0.025

        for idx, s in enumerate(summaries[:28]):
            total_c = int(s.get("total_count", 0))
            corr_c = int(s.get("correct_count", 0))
            ans_c = int(s.get("answered_count", max(0, total_c - int(s.get("error_count", 0)))))
            acc = round((corr_c / total_c) * 100.0, 2) if total_c > 0 else 0.0
            detail = f" (ans:{ans_c}, err:{total_c - ans_c})" if ans_c < total_c else ""
            _ftext(fig1, 0.05, y_cur, f"#{idx + 1}", fontsize=8.5, color="#0f172a")
            _ftext(fig1, 0.11, y_cur, str(s.get("model", ""))[:36], fontsize=8.2, family="monospace", color="#0f172a")
            _ftext(fig1, 0.49, y_cur, str(s.get("provider", ""))[:12], fontsize=8.2, color="#334155")
            _ftext(fig1, 0.61, y_cur, f"{acc}%", fontsize=8.5, fontweight="bold", color="#0369a1")
            _ftext(fig1, 0.72, y_cur, f"{corr_c}/{total_c}{detail}", fontsize=8.0, color="#0f172a")
            _ftext(fig1, 0.86, y_cur, f"{s.get('avg_latency_ms', 0)}ms", fontsize=8.0, color="#475569")
            y_cur -= 0.028

        pdf.savefig(fig1)

        # Subsequent pages: Cycle Questions & Model Verdicts (2 per page)
        per_page = 2
        total_q_pages = (len(rows) + per_page - 1) // per_page
        for page_idx in range(total_q_pages):
            fig = Figure(figsize=(8.5, 11.0), dpi=150)
            fig.patch.set_facecolor("#ffffff")
            _ftext(
                fig,
                0.05,
                0.965,
                f"Cycle Questions & Model Verdicts • {batch_id}",
                fontsize=12,
                fontweight="bold",
                color="#0f172a",
            )
            _ftext(
                fig,
                0.95,
                0.965,
                f"Verdicts Page {page_idx + 1}/{total_q_pages}",
                fontsize=9,
                color="#475569",
                ha="right",
            )

            slice_rows = rows[page_idx * per_page : (page_idx + 1) * per_page]
            for slot, row in enumerate(slice_rows):
                y_top = 0.92 if slot == 0 else 0.47
                y_bot = 0.51 if slot == 0 else 0.06
                box_h = y_top - y_bot

                border_ax = fig.add_axes([0.045, y_bot, 0.91, box_h])
                border_ax.set_xticks([])
                border_ax.set_yticks([])
                for sp in border_ax.spines.values():
                    sp.set_edgecolor("#cbd5e1")
                    sp.set_linewidth(1.0)
                border_ax.set_facecolor("#f8fafc")

                img_ax = fig.add_axes([0.06, y_bot + 0.04, 0.35, box_h - 0.08])
                img_ax.axis("off")
                tid = str(row.get("task_id", ""))
                img_path = batch_dir / tid / "image.png"
                if img_path.exists():
                    with Image.open(img_path) as im:
                        img_ax.imshow(im.convert("RGB"))
                else:
                    img_ax.text(0.5, 0.5, tid, ha="center", va="center", fontsize=9, parse_math=False)

                txt_x = 0.43
                fam = str(row.get("family", ""))
                diff = str(row.get("difficulty", "")).upper()
                _ftext(fig, txt_x, y_top - 0.032, f"{tid}   |   {fam}   |   {diff}", fontsize=9.5, fontweight="bold", color="#1e293b")

                q_wrapped = _wrap_block(str(row.get("question", "")), width=56, max_lines=4)
                _ftext(fig, txt_x, y_top - 0.068, "Question:", fontsize=8.5, fontweight="bold", color="#334155")
                _ftext(fig, txt_x, y_top - 0.088, q_wrapped, fontsize=8.4, color="#0f172a", va="top")

                _ftext(
                    fig,
                    txt_x,
                    y_top - 0.175,
                    f"Ground-Truth Answer:  {row.get('expected_answer', '')}",
                    fontsize=9,
                    fontweight="bold",
                    color="#047857",
                )

                res_map = row.get("results") or {}
                correct_list = [m for m, c in res_map.items() if c.get("status") == "ok" and c.get("is_correct")]
                wrong_list = [
                    f"{m} ({'ERR' if c.get('status') != 'ok' else (c.get('model_answer') or 'empty')})"
                    for m, c in res_map.items()
                    if not (c.get("status") == "ok" and c.get("is_correct"))
                ]

                corr_str = _wrap_block(", ".join(correct_list) or "None", width=56, max_lines=4)
                wrong_str = _wrap_block(", ".join(wrong_list) or "None", width=56, max_lines=5)
                _ftext(fig, txt_x, y_top - 0.212, f"Correct Models ({len(correct_list)}):", fontsize=8.2, fontweight="bold", color="#047857")
                _ftext(fig, txt_x, y_top - 0.23, corr_str, fontsize=7.8, color="#065f46", family="monospace", va="top")

                _ftext(fig, txt_x, y_top - 0.305, f"Incorrect / Timeout ({len(wrong_list)}):", fontsize=8.2, fontweight="bold", color="#be123c")
                _ftext(fig, txt_x, y_top - 0.323, wrong_str, fontsize=7.6, color="#9f1239", family="monospace", va="top")

            pdf.savefig(fig)
    return buf.getvalue()
