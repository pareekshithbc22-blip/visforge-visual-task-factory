"""Deterministic 3D Isometric Bar & Telemetry Cluster Scatter Generator (matplotlib Axes3D)."""

from __future__ import annotations

import io
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import proj3d
import numpy as np
from PIL import Image

from factory.generators.utils import extract_mpl_text_bboxes
from factory.schemas import Difficulty, GroundTruth, QAPair, VisualFamily

REGIONS = ["NA-East", "EU-West", "AP-South", "SA-Core"]
PERIODS_3D = ["Q1", "Q2", "Q3", "Q4", "Q5"]
METRICS_3D = [
    ("Compute Load", "TFLOPS"),
    ("Cluster Throughput", "kRPS"),
    ("Storage IOPS", "kIOPS"),
    ("GPU Utilization", "%"),
]
CLUSTERS_3D = [
    ("Core-Compute", "#38bdf8", "o"),
    ("Edge-Cache", "#34d399", "^"),
    ("Anomaly-Burst", "#fb7185", "D"),
    ("Batch-ML", "#a78bfa", "s"),
]


def _generate_bar3d(
    rng: random.Random,
    difficulty: Difficulty,
    task_id: str,
    seed: int,
    layout_attempt: int,
    dense_mode: bool,
) -> tuple[GroundTruth, QAPair, Image.Image]:
    if difficulty == Difficulty.easy:
        n_x, n_y = (4, 3) if dense_mode else (3, 3)
    elif difficulty == Difficulty.medium:
        n_x, n_y = (4, 4) if dense_mode else (4, 3)
    else:
        n_x, n_y = (5, 4) if dense_mode else (4, 4)

    x_labels = PERIODS_3D[:n_x]
    y_labels = REGIONS[:n_y]
    metric_name, unit = rng.choice(METRICS_3D)
    code = f"3D-{rng.randint(100, 999)}"

    grid_vals: list[list[int]] = []
    for _ in range(n_y):
        grid_vals.append([rng.randint(18, 92) for _ in range(n_x)])

    flat = [v for r in grid_vals for v in r]
    g_max = max(flat)
    if flat.count(g_max) > 1:
        r0, c0 = divmod(flat.index(g_max), n_x)
        grid_vals[r0][c0] += 6

    if difficulty == Difficulty.easy:
        q_type = "max_3d_bar"
    elif difficulty == Difficulty.medium:
        q_type = "3d_slice_sum"
    else:
        q_type = "3d_coordinate_delta"

    if q_type == "max_3d_bar":
        best_val = -1
        best_pos = ("", "")
        for yi, y_lbl in enumerate(y_labels):
            for xi, x_lbl in enumerate(x_labels):
                if grid_vals[yi][xi] > best_val:
                    best_val = grid_vals[yi][xi]
                    best_pos = (x_lbl, y_lbl)
        question = (
            f"In this 3D isometric {metric_name} bar chart ({code}), what is the highest "
            f"bar value (in {unit}) across all periods and regions?"
        )
        answer = str(best_val)
        reasoning = [
            f"Inspect all {n_x}x{n_y} 3D bars in {code}.",
            f"Maximum value occurs at ({best_pos[0]}, {best_pos[1]}) = {best_val} {unit}.",
        ]
        referenced = [code, best_pos[0], best_pos[1]]

    elif q_type == "3d_slice_sum":
        yi = rng.randrange(n_y)
        target_r = y_labels[yi]
        row_vals = grid_vals[yi]
        total = sum(row_vals)
        question = (
            f"In this 3D isometric {metric_name} bar chart ({code}), what is the total sum "
            f"(in {unit}) of all bars in the '{target_r}' row across {x_labels[0]}–{x_labels[-1]}?"
        )
        answer = str(total)
        reasoning = [
            f"Locate row '{target_r}' along the Y-axis.",
            f"Values across {x_labels}: {row_vals}.",
            f"Sum = {' + '.join(map(str, row_vals))} = {total} {unit}.",
        ]
        referenced = [code, target_r, *x_labels]

    else:
        r1_idx, r2_idx = rng.sample(range(n_y), 2)
        r1, r2 = y_labels[r1_idx], y_labels[r2_idx]
        max_r1 = max(grid_vals[r1_idx])
        min_r2 = min(grid_vals[r2_idx])
        delta = max_r1 - min_r2
        question = (
            f"In this 3D isometric {metric_name} bar chart ({code}), compute the signed difference "
            f"(maximum bar in '{r1}' minus minimum bar in '{r2}') in {unit}."
        )
        answer = str(delta)
        reasoning = [
            f"Row '{r1}' values = {grid_vals[r1_idx]} -> max = {max_r1}.",
            f"Row '{r2}' values = {grid_vals[r2_idx]} -> min = {min_r2}.",
            f"Difference = {max_r1} - {min_r2} = {delta} {unit}.",
        ]
        referenced = [code, r1, r2]

    dpi = 150
    width_in = 12.2 + layout_attempt * 1.0
    height_in = 8.2 + layout_attempt * 0.6
    img_w = int(round(width_in * dpi))
    img_h = int(round(height_in * dpi))

    fig = plt.figure(figsize=(width_in, height_in), dpi=dpi)
    fig.patch.set_facecolor("#0b1120")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#0b1120")
    fig.subplots_adjust(left=0.04, right=0.96, top=0.87, bottom=0.05)

    for axis_pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis_pane.set_pane_color((0.067, 0.094, 0.153, 1.0))
        axis_pane._axinfo["grid"]["color"] = (0.18, 0.24, 0.35, 0.6)

    ax.view_init(elev=30 + layout_attempt * 7, azim=-52 + layout_attempt * 8)

    palette = ["#38bdf8", "#34d399", "#f472b6", "#a78bfa"]
    dx, dy = 0.44, 0.44
    step_x = 1.65 + layout_attempt * 0.30
    step_y = 1.65 + layout_attempt * 0.30

    z_max = max(v for row in grid_vals for v in row)
    ax.set_zlim(0, z_max * 1.28)

    artists_to_track: list[tuple[str, object, str, bool]] = []
    pending_3d_labels: list[tuple[str, float, float, float, str, str, float]] = []

    for yi, y_lbl in enumerate(y_labels):
        for xi, x_lbl in enumerate(x_labels):
            val = grid_vals[yi][xi]
            xpos = xi * step_x
            ypos = yi * step_y
            ax.bar3d(
                xpos,
                ypos,
                0,
                dx,
                dy,
                val,
                color=palette[yi % len(palette)],
                edgecolor="#0f172a",
                linewidth=0.7,
                alpha=0.92,
                shade=True,
                zorder=3,
            )
            lbl_z = val + z_max * 0.04
            pending_3d_labels.append(
                (
                    f"bar3d_{x_lbl}_{y_lbl}",
                    xpos + dx / 2.0,
                    ypos + dy / 2.0,
                    lbl_z,
                    str(val),
                    palette[yi % len(palette)],
                    7.8 if n_x >= 5 else 8.6,
                )
            )

    ax.set_xticks([xi * step_x + dx / 2.0 for xi in range(n_x)])
    ax.set_xticklabels(x_labels, fontsize=9.5, color="#e2e8f0", fontweight="bold")
    ax.set_yticks([yi * step_y + dy / 2.0 for yi in range(n_y)])
    ax.set_yticklabels(y_labels, fontsize=9.5, color="#e2e8f0", fontweight="bold")
    ax.tick_params(axis="z", colors="#94a3b8", labelsize=9)
    ax.set_zlabel(f"{metric_name} ({unit})", fontsize=10, color="#cbd5e1", labelpad=8)

    title_str = f"{code} — 3D Isometric {metric_name} ({unit})"
    sup = fig.suptitle(title_str, x=0.5, y=0.955, fontsize=14, fontweight="bold", color="#f8fafc")
    artists_to_track.append(("title", sup, "title", True))

    legend_handles = [
        patches.Patch(facecolor=palette[yi % len(palette)], edgecolor="#0f172a", label=y_labels[yi])
        for yi in range(n_y)
    ]
    leg = fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=n_y,
        frameon=True,
        facecolor="#1e293b",
        edgecolor="#334155",
        fontsize=9.2,
    )
    artists_to_track.append(("legend", leg, "legend", True))

    # Draw once to finalize 3D projection matrix, then place crisp 2D projected pill labels
    fig.canvas.draw()
    proj_mat = ax.get_proj()
    placed_px: list[tuple[float, float, float, float]] = []
    for lbl_name, lx3, ly3, lz3, lbl_str, edge_col, fsize in pending_3d_labels:
        xp, yp, _ = proj3d.proj_transform(lx3, ly3, lz3, proj_mat)
        px, py = ax.transData.transform((xp, yp))
        half_w = max(18.0, len(lbl_str) * 5.2 + 8.0)
        half_h = 12.0
        chosen_py = py
        for dy_nudge in (0.0, 24.0, -24.0, 48.0, -48.0, 72.0):
            cy = py + dy_nudge
            if cy - half_h < 25 or cy + half_h > img_h - 110:
                continue
            cand = (px - half_w, cy - half_h, px + half_w, cy + half_h)
            if not any(
                not (cand[2] <= ox0 or cand[0] >= ox1 or cand[3] <= oy0 or cand[1] >= oy1)
                for ox0, oy0, ox1, oy1 in placed_px
            ):
                chosen_py = cy
                break
        placed_px.append((px - half_w, chosen_py - half_h, px + half_w, chosen_py + half_h))
        fx, fy = fig.transFigure.inverted().transform((px, chosen_py))
        txt = fig.text(
            fx,
            fy,
            lbl_str,
            ha="center",
            va="center",
            fontsize=fsize,
            fontweight="bold",
            color="#f8fafc",
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor="#0f172a",
                edgecolor=edge_col,
                linewidth=0.8,
                alpha=0.94,
            ),
            zorder=10,
        )
        artists_to_track.append((lbl_name, txt, "text", True))

    bboxes = extract_mpl_text_bboxes(fig, artists_to_track, img_w, img_h)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    image = Image.open(buf).convert("RGB")

    gt = GroundTruth(
        task_id=task_id,
        family=VisualFamily.visual_3d,
        difficulty=difficulty,
        seed=seed,
        layout_attempt=layout_attempt,
        title=title_str,
        image_width=image.width,
        image_height=image.height,
        entities=[code, *x_labels, *y_labels],
        data={
            "mode": "bar3d",
            "code": code,
            "metric_name": metric_name,
            "unit": unit,
            "x_labels": x_labels,
            "y_labels": y_labels,
            "values": {y_labels[yi]: grid_vals[yi] for yi in range(n_y)},
        },
        bounding_boxes=bboxes,
    )
    qa = QAPair(
        task_id=task_id,
        family=VisualFamily.visual_3d,
        difficulty=difficulty,
        question_type=q_type,
        question=question,
        answer=answer,
        answer_type="number",
        unit=unit,
        tolerance=0.0,
        reasoning_steps=reasoning,
        referenced_entities=referenced,
    )
    return gt, qa, image


def _generate_scatter3d(
    rng: random.Random,
    difficulty: Difficulty,
    task_id: str,
    seed: int,
    layout_attempt: int,
    dense_mode: bool,
) -> tuple[GroundTruth, QAPair, Image.Image]:
    if difficulty == Difficulty.easy:
        n_clusters = 3
        pts_per_range = (2, 4)
    elif difficulty == Difficulty.medium:
        n_clusters = 3
        pts_per_range = (3, 5)
    else:
        n_clusters = 4
        pts_per_range = (4, 5) if dense_mode else (3, 5)

    code = f"3DS-{rng.randint(100, 999)}"
    active_clusters = CLUSTERS_3D[:n_clusters]

    centers = [
        (20.0, 20.0, 24.0),
        (78.0, 22.0, 58.0),
        (24.0, 78.0, 78.0),
        (78.0, 78.0, 38.0),
    ]

    points: list[dict] = []
    cluster_counts: dict[str, int] = {}
    used_z: set[int] = set()
    p_counter = 1

    for c_idx, (cname, ccol, cmarker) in enumerate(active_clusters):
        cnt = rng.randint(*pts_per_range)
        cluster_counts[cname] = cnt
        cx, cy, cz = centers[c_idx]
        for j in range(cnt):
            ang = (2.0 * np.pi * j) / max(1, cnt)
            rad = 11.0 + (j % 2) * 5.0
            px = int(round(max(8, min(92, cx + np.cos(ang) * rad))))
            py = int(round(max(8, min(92, cy + np.sin(ang) * rad))))
            pz = int(round(max(12, min(96, cz + (j - cnt / 2.0) * 8.0))))
            while pz in used_z:
                pz += 1
            used_z.add(pz)
            points.append(
                {
                    "id": f"N{p_counter}",
                    "cluster": cname,
                    "color": ccol,
                    "marker": cmarker,
                    "x": px,
                    "y": py,
                    "z": pz,
                }
            )
            p_counter += 1

    if difficulty in (Difficulty.easy, Difficulty.medium):
        q_type = "3d_cluster_count"
        target_cluster = rng.choice([c[0] for c in active_clusters])
        ans = cluster_counts[target_cluster]
        question = (
            f"In this 3D telemetry cluster plot ({code}), how many data nodes belong to "
            f"the '{target_cluster}' cluster?"
        )
        answer = str(ans)
        reasoning = [
            f"Inspect the legend for cluster '{target_cluster}'.",
            f"Nodes in '{target_cluster}': {[p['id'] for p in points if p['cluster'] == target_cluster]}.",
            f"Count = {ans}.",
        ]
        referenced = [code, target_cluster]
    else:
        q_type = "3d_coordinate_delta"
        c1, c2 = rng.sample([c[0] for c in active_clusters], 2)
        max_z1 = max(p["z"] for p in points if p["cluster"] == c1)
        min_z2 = min(p["z"] for p in points if p["cluster"] == c2)
        ans = max_z1 - min_z2
        question = (
            f"In this 3D telemetry cluster plot ({code}), what is the signed Z-axis (Latency ms) "
            f"difference (highest-Z '{c1}' node minus lowest-Z '{c2}' node)?"
        )
        answer = str(ans)
        reasoning = [
            f"Highest Z in '{c1}' = {max_z1} ms.",
            f"Lowest Z in '{c2}' = {min_z2} ms.",
            f"Delta = {max_z1} - {min_z2} = {ans} ms.",
        ]
        referenced = [code, c1, c2]

    dpi = 150
    width_in = 12.4 + layout_attempt * 1.0
    height_in = 8.2 + layout_attempt * 0.6
    img_w = int(round(width_in * dpi))
    img_h = int(round(height_in * dpi))

    fig = plt.figure(figsize=(width_in, height_in), dpi=dpi)
    fig.patch.set_facecolor("#0b1120")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#0b1120")
    fig.subplots_adjust(left=0.04, right=0.96, top=0.87, bottom=0.05)

    for axis_pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis_pane.set_pane_color((0.16, 0.22, 0.34, 1.0))
        axis_pane._axinfo["grid"]["color"] = (0.36, 0.44, 0.58, 0.8)

    ax.view_init(elev=27 + layout_attempt * 7, azim=-46 + layout_attempt * 10)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_zlim(0, 112)

    artists_to_track: list[tuple[str, object, str, bool]] = []
    pending_scatter_labels: list[tuple[str, float, float, float, str, str]] = []

    for cname, ccol, cmarker in active_clusters:
        c_pts = [p for p in points if p["cluster"] == cname]
        ax.scatter(
            [p["x"] for p in c_pts],
            [p["y"] for p in c_pts],
            [p["z"] for p in c_pts],
            c=ccol,
            marker=cmarker,
            s=115,
            edgecolors="#f8fafc",
            linewidths=0.9,
            depthshade=False,
            label=f"{cname} ({len(c_pts)})" if q_type != "3d_cluster_count" else cname,
            zorder=5,
        )
        for idx_p, p in enumerate(c_pts):
            ax.plot(
                [p["x"], p["x"]],
                [p["y"], p["y"]],
                [0, p["z"]],
                color=ccol,
                linestyle=":",
                linewidth=1.0,
                alpha=0.45,
                zorder=2,
            )
            lbl_text = f"{p['id']}({p['z']})" if q_type == "3d_coordinate_delta" else p["id"]
            pending_scatter_labels.append(
                (f"pt_{p['id']}", float(p["x"]), float(p["y"]), float(p["z"]) + 3.2, lbl_text, ccol)
            )

    ax.set_xlabel("CPU Load (%)", fontsize=9.5, color="#cbd5e1", labelpad=8)
    ax.set_ylabel("Memory (%)", fontsize=9.5, color="#cbd5e1", labelpad=8)
    ax.set_zlabel("Latency (ms)", fontsize=9.5, color="#cbd5e1", labelpad=8)
    ax.tick_params(colors="#94a3b8", labelsize=8.5)

    title_str = f"{code} — 3D Telemetry Cluster Distribution"
    sup = fig.suptitle(title_str, x=0.5, y=0.955, fontsize=14, fontweight="bold", color="#f8fafc")
    artists_to_track.append(("title", sup, "title", True))

    leg = fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=n_clusters,
        frameon=True,
        facecolor="#1e293b",
        edgecolor="#334155",
        labelcolor="#f8fafc",
        fontsize=9.2,
    )
    artists_to_track.append(("legend", leg, "legend", True))

    fig.canvas.draw()
    proj_mat = ax.get_proj()
    placed_px: list[tuple[float, float, float, float]] = []
    for lbl_name, lx3, ly3, lz3, lbl_str, edge_col in pending_scatter_labels:
        xp, yp, _ = proj3d.proj_transform(lx3, ly3, lz3, proj_mat)
        px, py = ax.transData.transform((xp, yp))
        half_w = max(18.0, len(lbl_str) * 4.8 + 8.0)
        half_h = 11.0
        chosen_px, chosen_py = px, py
        placed = False
        for dx_n in (0.0, 26.0, -26.0):
            for dy_n in (0.0, 22.0, -22.0, 44.0, -44.0):
                cx, cy = px + dx_n, py + dy_n
                if cy - half_h < 25 or cy + half_h > img_h - 110 or cx - half_w < 20 or cx + half_w > img_w - 20:
                    continue
                cand = (cx - half_w, cy - half_h, cx + half_w, cy + half_h)
                if not any(
                    not (cand[2] <= ox0 or cand[0] >= ox1 or cand[3] <= oy0 or cand[1] >= oy1)
                    for ox0, oy0, ox1, oy1 in placed_px
                ):
                    chosen_px, chosen_py = cx, cy
                    placed = True
                    break
            if placed:
                break
        placed_px.append((chosen_px - half_w, chosen_py - half_h, chosen_px + half_w, chosen_py + half_h))
        fx, fy = fig.transFigure.inverted().transform((chosen_px, chosen_py))
        txt = fig.text(
            fx,
            fy,
            lbl_str,
            ha="center",
            va="center",
            fontsize=7.4,
            fontweight="bold",
            color="#f8fafc",
            bbox=dict(
                boxstyle="round,pad=0.14",
                facecolor="#0f172a",
                edgecolor=edge_col,
                linewidth=0.7,
                alpha=0.9,
            ),
            zorder=8,
        )
        artists_to_track.append((lbl_name, txt, "text", True))

    bboxes = extract_mpl_text_bboxes(fig, artists_to_track, img_w, img_h)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    image = Image.open(buf).convert("RGB")

    gt = GroundTruth(
        task_id=task_id,
        family=VisualFamily.visual_3d,
        difficulty=difficulty,
        seed=seed,
        layout_attempt=layout_attempt,
        title=title_str,
        image_width=image.width,
        image_height=image.height,
        entities=[code, *[c[0] for c in active_clusters], *[p["id"] for p in points]],
        data={
            "mode": "scatter3d",
            "code": code,
            "clusters": cluster_counts,
            "points": points,
        },
        bounding_boxes=bboxes,
    )
    qa = QAPair(
        task_id=task_id,
        family=VisualFamily.visual_3d,
        difficulty=difficulty,
        question_type=q_type,
        question=question,
        answer=answer,
        answer_type="number",
        unit="ms" if q_type == "3d_coordinate_delta" else "",
        tolerance=0.0,
        reasoning_steps=reasoning,
        referenced_entities=referenced,
    )
    return gt, qa, image


def generate_visual_3d(
    seed: int,
    difficulty: Difficulty,
    task_id: str,
    layout_attempt: int = 0,
    dense_mode: bool = False,
) -> tuple[GroundTruth, QAPair, Image.Image]:
    """Generate deterministic 3D isometric bar or 3D scatter cluster task."""
    rng = random.Random(seed)
    mode = rng.choice(["bar3d", "scatter3d"])
    if mode == "bar3d":
        return _generate_bar3d(rng, difficulty, task_id, seed, layout_attempt, dense_mode)
    return _generate_scatter3d(rng, difficulty, task_id, seed, layout_attempt, dense_mode)
