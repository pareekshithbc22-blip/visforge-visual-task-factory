"""Deterministic 2D Warehouse / Retail Shelf Spatial Grid Generator (Pillow)."""

from __future__ import annotations

import math
import random

from PIL import Image, ImageDraw

from factory.generators.utils import load_font
from factory.schemas import BoundingBox, Difficulty, GroundTruth, QAPair, VisualFamily

SHAPES = ["Crate", "Sensor", "Pallet", "Drum"]
COLORS = {
    "Red": "#ef4444",
    "Blue": "#3b82f6",
    "Green": "#22c55e",
    "Amber": "#f59e0b",
}
PRIORITIES = ["P1", "P2", "P3"]
PRIORITY_BG = {
    "P1": "#dc2626",
    "P2": "#d97706",
    "P3": "#0284c7",
}


def _draw_shape(draw: ImageDraw.ImageDraw, shape: str, cx: int, cy: int, r: int, hex_color: str) -> None:
    """Draw distinct geometric warehouse item shape centered at (cx, cy)."""
    outline = "#f8fafc"
    if shape == "Crate":
        x0, y0, x1, y1 = cx - r, cy - r, cx + r, cy + r
        draw.rectangle([x0, y0, x1, y1], fill=hex_color, outline=outline, width=2)
        draw.line([x0, y0, x1, y1], fill="#0f172a", width=2)
        draw.line([x0, y1, x1, y0], fill="#0f172a", width=2)
    elif shape == "Sensor":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=hex_color, outline=outline, width=2)
        ir = max(4, r // 3)
        draw.ellipse([cx - ir, cy - ir, cx + ir, cy + ir], fill="#0f172a", outline=outline, width=2)
    elif shape == "Pallet":
        pw = int(r * 1.25)
        ph = int(r * 0.72)
        x0, y0, x1, y1 = cx - pw, cy - ph, cx + pw, cy + ph
        draw.rectangle([x0, y0, x1, y1], fill=hex_color, outline=outline, width=2)
        draw.line([x0 + 4, cy - ph // 3, x1 - 4, cy - ph // 3], fill="#0f172a", width=2)
        draw.line([x0 + 4, cy + ph // 3, x1 - 4, cy + ph // 3], fill="#0f172a", width=2)
    else:  # Drum (diamond/octagon)
        pts = [
            (cx, cy - r),
            (cx + r, cy),
            (cx, cy + r),
            (cx - r, cy),
        ]
        draw.polygon(pts, fill=hex_color, outline=outline)
        draw.line([cx - int(r * 0.55), cy, cx + int(r * 0.55), cy], fill="#0f172a", width=2)


def _measure_text_bbox(
    draw: ImageDraw.ImageDraw,
    label: str,
    xy: tuple[float, float],
    text: str,
    font,
    anchor: str = "lt",
    kind: str = "text",
    check_overlap: bool = True,
) -> BoundingBox:
    box = draw.textbbox(xy, text, font=font, anchor=anchor)
    return BoundingBox(
        label=label,
        x0=round(float(box[0]), 2),
        y0=round(float(box[1]), 2),
        x1=round(float(box[2]), 2),
        y1=round(float(box[3]), 2),
        kind=kind,
        check_overlap=check_overlap,
    )


def generate_spatial_grid(
    seed: int,
    difficulty: Difficulty,
    task_id: str,
    layout_attempt: int = 0,
    dense_mode: bool = False,
) -> tuple[GroundTruth, QAPair, Image.Image]:
    """Generate a deterministic 2D inventory grid with Pillow and exact spatial Q&A."""
    rng = random.Random(seed)

    if dense_mode:
        if difficulty == Difficulty.easy:
            rows, cols = 5, 6
            fill_prob = 0.84
        elif difficulty == Difficulty.medium:
            rows, cols = 6, 8
            fill_prob = 0.85
        else:
            rows, cols = 7, 9
            fill_prob = 0.86
    else:
        if difficulty == Difficulty.easy:
            rows, cols = 4, 4
            fill_prob = 0.75
        elif difficulty == Difficulty.medium:
            rows, cols = 5, 6
            fill_prob = 0.72
        else:
            rows, cols = 6, 8
            fill_prob = 0.74

    row_labels = [f"R{r + 1}" for r in range(rows)]
    col_labels = [f"C{c + 1}" for c in range(cols)]

    cells: list[dict] = []
    grid_map: dict[tuple[int, int], dict] = {}
    for r in range(rows):
        for c in range(cols):
            if rng.random() < fill_prob:
                item = {
                    "row": r,
                    "col": c,
                    "coord": f"{row_labels[r]}-{col_labels[c]}",
                    "shape": rng.choice(SHAPES),
                    "color": rng.choice(list(COLORS.keys())),
                    "priority": rng.choice(PRIORITIES),
                    "quantity": rng.randint(2, 24),
                }
                cells.append(item)
                grid_map[(r, c)] = item

    # Ensure at least 6 populated cells
    if len(cells) < 6:
        for r in range(rows):
            for c in range(cols):
                if (r, c) not in grid_map:
                    item = {
                        "row": r,
                        "col": c,
                        "coord": f"{row_labels[r]}-{col_labels[c]}",
                        "shape": rng.choice(SHAPES),
                        "color": rng.choice(list(COLORS.keys())),
                        "priority": rng.choice(PRIORITIES),
                        "quantity": rng.randint(3, 20),
                    }
                    cells.append(item)
                    grid_map[(r, c)] = item
                if len(cells) >= 6:
                    break
            if len(cells) >= 6:
                break

    # Question selection
    if difficulty == Difficulty.easy:
        q_type = rng.choice(["spatial_count", "row_sum"])
    elif difficulty == Difficulty.medium:
        q_type = rng.choice(["relative_above_right", "max_row_density"])
    else:
        q_type = rng.choice(["conditional_filtered_sum", "relative_priority_neighbor"])

    if q_type == "spatial_count":
        sample_item = rng.choice(cells)
        t_color = sample_item["color"]
        t_shape = sample_item["shape"]
        matches = [x for x in cells if x["color"] == t_color and x["shape"] == t_shape]
        question = f"How many {t_color} {t_shape} items are present in the warehouse grid?"
        answer = str(len(matches))
        answer_type = "number"
        reasoning = [
            f"Scan all cells for color '{t_color}' and shape '{t_shape}'.",
            f"Matching coordinates: {[m['coord'] for m in matches]}.",
            f"Total count = {len(matches)}.",
        ]
        referenced = [t_color, t_shape, *[m["coord"] for m in matches]]

    elif q_type == "row_sum":
        target_r = rng.randrange(rows)
        r_label = row_labels[target_r]
        row_items = [x for x in cells if x["row"] == target_r]
        total_qty = sum(x["quantity"] for x in row_items)
        question = f"What is the total combined quantity of all items in row {r_label}?"
        answer = str(total_qty)
        answer_type = "number"
        reasoning = [
            f"Inspect row {r_label}:",
            *[f"  {x['coord']}: {x['color']} {x['shape']} qty={x['quantity']}" for x in row_items],
            f"Sum = {total_qty}.",
        ]
        referenced = [r_label, *[x["coord"] for x in row_items]]

    elif q_type == "relative_above_right":
        # Find an item that has an occupied neighbor directly above (r-1, c)
        candidates = [x for x in cells if (x["row"] - 1, x["col"]) in grid_map]
        if candidates:
            anchor = rng.choice(candidates)
            neighbor = grid_map[(anchor["row"] - 1, anchor["col"])]
            rel_word = "directly above"
        else:
            # Fallback to directly right
            candidates = [x for x in cells if (x["row"], x["col"] + 1) in grid_map]
            anchor = rng.choice(candidates) if candidates else cells[0]
            neighbor = grid_map.get((anchor["row"], anchor["col"] + 1), anchor)
            rel_word = "directly to the right of" if candidates else "at"

        question = (
            f"What is the quantity of the item located {rel_word} cell ({row_labels[anchor['row']]}, "
            f"{col_labels[anchor['col']]})?"
        )
        answer = str(neighbor["quantity"])
        answer_type = "number"
        reasoning = [
            f"Locate anchor cell ({row_labels[anchor['row']]}, {col_labels[anchor['col']]}).",
            f"Move {rel_word} to cell ({row_labels[neighbor['row']]}, {col_labels[neighbor['col']]}).",
            f"That cell holds a {neighbor['color']} {neighbor['shape']} with quantity {neighbor['quantity']}.",
        ]
        referenced = [row_labels[anchor["row"]], col_labels[anchor["col"]], neighbor["coord"]]

    elif q_type == "max_row_density":
        row_totals = {
            row_labels[r]: sum(x["quantity"] for x in cells if x["row"] == r)
            for r in range(rows)
        }
        max_total = max(row_totals.values())
        tied = [rl for rl, tot in row_totals.items() if tot == max_total]
        if len(tied) > 1:
            # Boost one item in first tied row to break tie cleanly
            r_idx = row_labels.index(tied[0])
            for x in cells:
                if x["row"] == r_idx:
                    x["quantity"] += 5
                    break
            row_totals = {
                row_labels[r]: sum(x["quantity"] for x in cells if x["row"] == r)
                for r in range(rows)
            }
            max_total = max(row_totals.values())
        best_row = max(row_totals, key=lambda k: row_totals[k])
        question = "Which row (e.g., R1, R2, ...) has the highest total item quantity?"
        answer = best_row
        answer_type = "string"
        reasoning = [
            "Sum item quantities per row:",
            *[f"  {rl}: {tot}" for rl, tot in row_totals.items()],
            f"Highest total quantity is {max_total} in row {best_row}.",
        ]
        referenced = list(row_totals.keys())

    elif q_type == "conditional_filtered_sum":
        sample_item = rng.choice(cells)
        t_color = sample_item["color"]
        allowed_p = ["P1", "P2"]
        c_start = 1
        c_end = max(2, cols - 2)
        matching = [
            x
            for x in cells
            if x["color"] == t_color
            and x["priority"] in allowed_p
            and c_start <= x["col"] <= c_end
        ]
        total_qty = sum(x["quantity"] for x in matching)
        question = (
            f"What is the total quantity of all {t_color} items with priority P1 or P2 "
            f"located in columns {col_labels[c_start]} through {col_labels[c_end]} (inclusive)?"
        )
        answer = str(total_qty)
        answer_type = "number"
        reasoning = [
            f"Filter columns {col_labels[c_start]}..{col_labels[c_end]}, color={t_color}, priority in {allowed_p}.",
            f"Matching cells: {[(m['coord'], m['priority'], m['quantity']) for m in matching]}.",
            f"Sum of quantities = {total_qty}.",
        ]
        referenced = [t_color, col_labels[c_start], col_labels[c_end], *[m["coord"] for m in matching]]

    else:  # relative_priority_neighbor
        # Sum quantities of all items directly orthogonal (up/down/left/right) to any P1 item
        p1_coords = {(x["row"], x["col"]) for x in cells if x["priority"] == "P1"}
        if not p1_coords:
            cells[0]["priority"] = "P1"
            p1_coords.add((cells[0]["row"], cells[0]["col"]))
        adj_coords: set[tuple[int, int]] = set()
        for pr, pc in p1_coords:
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = pr + dr, pc + dc
                if (nr, nc) in grid_map and (nr, nc) not in p1_coords:
                    adj_coords.add((nr, nc))
        total_adj = sum(grid_map[c]["quantity"] for c in adj_coords)
        question = (
            "What is the total quantity of all non-P1 items that are directly orthogonally "
            "adjacent (up, down, left, or right) to at least one P1 item?"
        )
        answer = str(total_adj)
        answer_type = "number"
        reasoning = [
            f"Identify P1 cells: {[grid_map[c]['coord'] for c in sorted(p1_coords)]}.",
            f"Find non-P1 orthogonal neighbors: {[grid_map[c]['coord'] for c in sorted(adj_coords)]}.",
            f"Sum their quantities = {total_adj}.",
        ]
        referenced = [grid_map[c]["coord"] for c in sorted(p1_coords | adj_coords)]

    # Render with Pillow at high resolution
    if dense_mode:
        img_w = 1620 + layout_attempt * 100
        img_h = 1080 + layout_attempt * 70
    else:
        img_w = 1520 + layout_attempt * 80
        img_h = 1000 + layout_attempt * 50
    img = Image.new("RGB", (img_w, img_h), "#0b1120")
    draw = ImageDraw.Draw(img)

    f_title = load_font(26, bold=True)
    f_sub = load_font(15, bold=False)
    f_hdr = load_font(18, bold=True)
    f_badge = load_font(13, bold=True)
    f_qty = load_font(15, bold=True)
    f_leg_title = load_font(17, bold=True)
    f_leg = load_font(15, bold=False)

    bboxes: list[BoundingBox] = []

    title_str = f"Warehouse Spatial Inventory Grid — {task_id.upper()}"
    draw.text((40, 24), title_str, fill="#f8fafc", font=f_title, anchor="lt")
    bboxes.append(_measure_text_bbox(draw, "title", (40, 24), title_str, f_title, anchor="lt", kind="title"))

    subtitle_str = f"Grid: {rows}x{cols} | Occupied Cells: {len(cells)} | Badge = Priority, Number = Qty"
    draw.text((40, 58), subtitle_str, fill="#94a3b8", font=f_sub, anchor="lt")
    bboxes.append(_measure_text_bbox(draw, "subtitle", (40, 58), subtitle_str, f_sub, anchor="lt", kind="text"))

    # Grid region on left, Legend panel on right
    grid_x0 = 96
    grid_y0 = 130
    legend_w = 320
    grid_w = img_w - grid_x0 - legend_w - 56
    grid_h = img_h - grid_y0 - 46

    cell_w = grid_w // cols
    cell_h = grid_h // rows
    shape_r = max(14, min(cell_w, cell_h) // 4 - 4)

    # Column headers
    for c in range(cols):
        cx = grid_x0 + c * cell_w + cell_w // 2
        cy = grid_y0 - 24
        draw.text((cx, cy), col_labels[c], fill="#38bdf8", font=f_hdr, anchor="mm")
        bboxes.append(_measure_text_bbox(draw, f"col_{col_labels[c]}", (cx, cy), col_labels[c], f_hdr, anchor="mm"))

    # Row headers
    for r in range(rows):
        cx = grid_x0 - 30
        cy = grid_y0 + r * cell_h + cell_h // 2
        draw.text((cx, cy), row_labels[r], fill="#38bdf8", font=f_hdr, anchor="mm")
        bboxes.append(_measure_text_bbox(draw, f"row_{row_labels[r]}", (cx, cy), row_labels[r], f_hdr, anchor="mm"))

    # Grid cells
    for r in range(rows):
        for c in range(cols):
            x0 = grid_x0 + c * cell_w + 3
            y0 = grid_y0 + r * cell_h + 3
            x1 = grid_x0 + (c + 1) * cell_w - 3
            y1 = grid_y0 + (r + 1) * cell_h - 3
            draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill="#111827", outline="#334155", width=2)

            if (r, c) in grid_map:
                item = grid_map[(r, c)]
                # Priority badge top-left
                px0, py0 = x0 + 7, y0 + 7
                px1, py1 = px0 + 30, py0 + 20
                draw.rounded_rectangle([px0, py0, px1, py1], radius=5, fill=PRIORITY_BG[item["priority"]])
                p_cx, p_cy = (px0 + px1) // 2, (py0 + py1) // 2
                draw.text((p_cx, p_cy), item["priority"], fill="#ffffff", font=f_badge, anchor="mm")
                bboxes.append(
                    _measure_text_bbox(
                        draw,
                        f"pri_{item['coord']}",
                        (p_cx, p_cy),
                        item["priority"],
                        f_badge,
                        anchor="mm",
                    )
                )

                # Shape in center
                scx = (x0 + x1) // 2
                scy = (y0 + y1) // 2 + 2
                _draw_shape(draw, item["shape"], scx, scy, shape_r, COLORS[item["color"]])

                # Quantity pill bottom-right
                qty_txt = str(item["quantity"])
                qx1, qy1 = x1 - 7, y1 - 7
                qx0, qy0 = qx1 - 34, qy1 - 22
                draw.rounded_rectangle([qx0, qy0, qx1, qy1], radius=5, fill="#0f172a", outline="#475569", width=1)
                q_cx, q_cy = (qx0 + qx1) // 2, (qy0 + qy1) // 2
                draw.text((q_cx, q_cy), qty_txt, fill="#f8fafc", font=f_qty, anchor="mm")
                bboxes.append(
                    _measure_text_bbox(
                        draw,
                        f"qty_{item['coord']}",
                        (q_cx, q_cy),
                        qty_txt,
                        f_qty,
                        anchor="mm",
                    )
                )

    # Legend Panel on right
    lx0 = img_w - legend_w - 28
    ly0 = grid_y0
    lx1 = img_w - 28
    ly1 = grid_y0 + grid_h
    draw.rounded_rectangle([lx0, ly0, lx1, ly1], radius=12, fill="#111827", outline="#334155", width=2)

    cur_y = ly0 + 24
    draw.text((lx0 + 20, cur_y), "ITEM KEY & LEGEND", fill="#f8fafc", font=f_leg_title, anchor="lt")
    bboxes.append(_measure_text_bbox(draw, "leg_hdr", (lx0 + 20, cur_y), "ITEM KEY & LEGEND", f_leg_title, anchor="lt"))
    cur_y += 44

    draw.text((lx0 + 20, cur_y), "Shapes:", fill="#94a3b8", font=f_leg, anchor="lt")
    bboxes.append(_measure_text_bbox(draw, "leg_shapes", (lx0 + 20, cur_y), "Shapes:", f_leg, anchor="lt"))
    cur_y += 32

    for shp in SHAPES:
        _draw_shape(draw, shp, lx0 + 42, cur_y + 10, 12, "#94a3b8")
        draw.text((lx0 + 72, cur_y + 10), shp, fill="#e2e8f0", font=f_leg, anchor="lm")
        bboxes.append(_measure_text_bbox(draw, f"leg_{shp}", (lx0 + 72, cur_y + 10), shp, f_leg, anchor="lm"))
        cur_y += 38

    cur_y += 14
    draw.text((lx0 + 20, cur_y), "Colors:", fill="#94a3b8", font=f_leg, anchor="lt")
    bboxes.append(_measure_text_bbox(draw, "leg_colors", (lx0 + 20, cur_y), "Colors:", f_leg, anchor="lt"))
    cur_y += 32

    for cname, chex in COLORS.items():
        draw.rounded_rectangle([lx0 + 30, cur_y, lx0 + 54, cur_y + 20], radius=4, fill=chex)
        draw.text((lx0 + 72, cur_y + 10), cname, fill="#e2e8f0", font=f_leg, anchor="lm")
        bboxes.append(_measure_text_bbox(draw, f"leg_{cname}", (lx0 + 72, cur_y + 10), cname, f_leg, anchor="lm"))
        cur_y += 34

    cur_y += 14
    draw.text((lx0 + 20, cur_y), "Priority Badges:", fill="#94a3b8", font=f_leg, anchor="lt")
    bboxes.append(_measure_text_bbox(draw, "leg_pri", (lx0 + 20, cur_y), "Priority Badges:", f_leg, anchor="lt"))
    cur_y += 32

    for pri in PRIORITIES:
        draw.rounded_rectangle([lx0 + 28, cur_y, lx0 + 62, cur_y + 22], radius=4, fill=PRIORITY_BG[pri])
        draw.text((lx0 + 45, cur_y + 11), pri, fill="#ffffff", font=f_badge, anchor="mm")
        desc = f"{pri} Priority"
        draw.text((lx0 + 76, cur_y + 11), desc, fill="#e2e8f0", font=f_leg, anchor="lm")
        bboxes.append(_measure_text_bbox(draw, f"leg_{pri}", (lx0 + 76, cur_y + 11), desc, f_leg, anchor="lm"))
        cur_y += 34

    entities = [*row_labels, *col_labels, *SHAPES, *COLORS.keys(), *PRIORITIES, *[c["coord"] for c in cells]]
    gt = GroundTruth(
        task_id=task_id,
        family=VisualFamily.spatial_grid,
        difficulty=difficulty,
        seed=seed,
        layout_attempt=layout_attempt,
        title=title_str,
        image_width=img.width,
        image_height=img.height,
        entities=entities,
        data={
            "rows": rows,
            "cols": cols,
            "row_labels": row_labels,
            "col_labels": col_labels,
            "cells": cells,
        },
        bounding_boxes=bboxes,
    )
    qa = QAPair(
        task_id=task_id,
        family=VisualFamily.spatial_grid,
        difficulty=difficulty,
        question_type=q_type,
        question=question,
        answer=answer,
        answer_type=answer_type,
        unit="",
        tolerance=0.0,
        reasoning_steps=reasoning,
        referenced_entities=referenced,
    )
    return gt, qa, img
