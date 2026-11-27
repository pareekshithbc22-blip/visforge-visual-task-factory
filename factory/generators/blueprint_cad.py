"""Deterministic Architectural Floorplan & CAD Blueprint Generator (Pillow)."""

from __future__ import annotations

import random
from collections import deque

from PIL import Image, ImageDraw

from factory.generators.utils import load_font, measure_pil_text_bbox, register_rect_bbox
from factory.schemas import BoundingBox, Difficulty, GroundTruth, QAPair, VisualFamily

ROOM_POOL = ["Lobby", "Server Room", "Vault", "Control Lab", "Archive", "Workshop"]
SENSOR_TYPES = [
    ("Smoke", "#ef4444"),
    ("Camera", "#38bdf8"),
    ("Access", "#10b981"),
]


def _bfs_distance(adj: dict[str, list[str]], src: str, dst: str) -> int:
    q = deque([(src, 0)])
    visited = {src}
    while q:
        node, dist = q.popleft()
        if node == dst:
            return dist
        for nxt in adj.get(node, []):
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, dist + 1))
    return -1


def generate_blueprint_cad(
    seed: int,
    difficulty: Difficulty,
    task_id: str,
    layout_attempt: int = 0,
    dense_mode: bool = False,
) -> tuple[GroundTruth, QAPair, Image.Image]:
    """Generate a deterministic CAD architectural blueprint with rooms, doors, compass & sensors."""
    rng = random.Random(seed)

    if difficulty == Difficulty.easy and not dense_mode:
        rows, cols = 2, 2
    else:
        rows, cols = 2, 3

    n_rooms = rows * cols
    room_names = rng.sample(ROOM_POOL, n_rooms)
    rooms = []
    for idx, name in enumerate(room_names):
        r, c = divmod(idx, cols)
        w_m = rng.randint(4, 11)
        h_m = rng.randint(4, 9)
        sensor, scol = rng.choice(SENSOR_TYPES)
        rooms.append(
            {
                "name": name,
                "row": r,
                "col": c,
                "w_m": w_m,
                "h_m": h_m,
                "area": w_m * h_m,
                "sensor": sensor,
                "sensor_color": scol,
            }
        )

    # Guarantee target sensor appears at least twice
    chosen_sensor, _ = rng.choice(SENSOR_TYPES)
    if sum(1 for rm in rooms if rm["sensor"] == chosen_sensor) < 2:
        rooms[0]["sensor"] = chosen_sensor
        rooms[0]["sensor_color"] = dict(SENSOR_TYPES)[chosen_sensor]
        rooms[-1]["sensor"] = chosen_sensor
        rooms[-1]["sensor_color"] = dict(SENSOR_TYPES)[chosen_sensor]

    # Build spanning tree + 0 or 1 extra door so door hops remain unambiguous
    doors: list[tuple[int, int]] = []
    if n_rooms == 4:
        # 2x2 grid: open 3 walls (a U-path -> 0-1-3-2 has 3-hop pair!)
        doors = [(0, 1), (1, 3), (3, 2)]
        if rng.random() < 0.5:
            doors = [(0, 2), (2, 3), (3, 1)]
    else:
        # 2x3 grid: snake path 0-1-2-5-4-3 (guaranteed path >= 2..5 hops!)
        doors = [(0, 1), (1, 2), (2, 5), (5, 4), (4, 3)]
        if difficulty == Difficulty.hard and rng.random() < 0.5:
            doors = [(0, 3), (3, 4), (4, 1), (1, 2), (2, 5)]

    adj: dict[str, list[str]] = {rm["name"]: [] for rm in rooms}
    for u, v in doors:
        nu, nv = rooms[u]["name"], rooms[v]["name"]
        adj[nu].append(nv)
        adj[nv].append(nu)

    # Render blueprint (1200x760)
    W, H = 1200, 760
    img = Image.new("RGB", (W, H), "#09162b")
    draw = ImageDraw.Draw(img)

    for gx in range(30, W - 20, 30):
        draw.line([gx, 80, gx, H - 30], fill="#0f2544", width=1)
    for gy in range(80, H - 25, 30):
        draw.line([30, gy, W - 25, gy], fill="#0f2544", width=1)

    font_title = load_font(22, bold=True)
    font_sub = load_font(13, bold=False)
    font_room = load_font(16, bold=True)
    font_dim = load_font(13, bold=True)

    title_str = f"Facility CAD Floorplan & Safety Sensor Blueprint ({task_id.upper()})"
    draw.text((40, 22), title_str, fill="#f8fafc", font=font_title)
    draw.text((40, 52), "Dimensions in meters (m) • Door swing arcs denote passable wall openings", fill="#93c5fd", font=font_sub)

    bboxes: list[BoundingBox] = [
        measure_pil_text_bbox(draw, "title", (40, 22), title_str, font_title),
        measure_pil_text_bbox(draw, "subtitle", (40, 52), "Dimensions in meters (m) • Door swing arcs denote passable wall openings", font_sub),
    ]

    # Compass Rose in dedicated top-right panel
    cx, cy = 1095, 165
    draw.rounded_rectangle([1015, 92, 1175, 245], radius=12, fill="#0d1e3a", outline="#38bdf8", width=2)
    draw.ellipse([cx - 32, cy - 32, cx + 32, cy + 32], outline="#64748b", width=2)
    draw.line([cx, cy - 36, cx, cy + 36], fill="#38bdf8", width=2)
    draw.line([cx - 36, cy, cx + 36, cy], fill="#38bdf8", width=2)
    draw.text((cx, cy - 48), "N", fill="#22d3ee", font=font_dim, anchor="mm")
    draw.text((cx, cy + 48), "S", fill="#94a3b8", font=font_dim, anchor="mm")
    draw.text((cx + 46, cy), "E", fill="#94a3b8", font=font_dim, anchor="mm")
    draw.text((cx - 46, cy), "W", fill="#94a3b8", font=font_dim, anchor="mm")
    bboxes.append(register_rect_bbox("compass_rose", 1015, 92, 1175, 245, kind="legend"))

    # Legend Box below compass on right side
    draw.rounded_rectangle([1015, 275, 1175, 445], radius=12, fill="#0d1e3a", outline="#334155", width=2)
    draw.text((1095, 296), "SENSORS", fill="#e2e8f0", font=font_dim, anchor="mm")
    for s_idx, (sname, scol) in enumerate(SENSOR_TYPES):
        sy = 335 + s_idx * 36
        draw.ellipse([1034, sy - 7, 1048, sy + 7], fill=scol, outline="#f8fafc", width=1)
        draw.text((1058, sy), sname, fill="#f1f5f9", font=font_dim, anchor="lm")
    bboxes.append(register_rect_bbox("sensor_legend", 1015, 275, 1175, 445, kind="legend"))

    # Room grid coordinates (left 940px)
    grid_x0, grid_y0 = 48, 105
    cell_w = 295 if cols == 3 else 435
    cell_h = 285
    room_rects: list[tuple[int, int, int, int]] = []

    for rm in rooms:
        x0 = grid_x0 + rm["col"] * cell_w
        y0 = grid_y0 + rm["row"] * cell_h
        x1 = x0 + cell_w
        y1 = y0 + cell_h
        room_rects.append((x0, y0, x1, y1))

        draw.rectangle([x0, y0, x1, y1], fill="#0e2240", outline="#e2e8f0", width=4)

        cx_r = (x0 + x1) // 2
        # Place labels cleanly inside center of room away from walls/doors
        draw.text((cx_r, y0 + 58), rm["name"], fill="#ffffff", font=font_room, anchor="mm")
        bboxes.append(measure_pil_text_bbox(draw, f"room_{rm['name']}", (cx_r, y0 + 58), rm["name"], font_room, anchor="mm", pad=3))

        dim_txt = f"{rm['w_m']}m × {rm['h_m']}m"
        draw.text((cx_r, y0 + 96), dim_txt, fill="#7dd3fc", font=font_dim, anchor="mm")
        bboxes.append(measure_pil_text_bbox(draw, f"dim_{rm['name']}", (cx_r, y0 + 96), dim_txt, font_dim, anchor="mm", pad=3))

        # Sensor badge pill
        px0, py0, px1, py1 = cx_r - 62, y0 + 138, cx_r + 62, y0 + 174
        draw.rounded_rectangle([px0, py0, px1, py1], radius=16, fill="#091529", outline=rm["sensor_color"], width=2)
        draw.ellipse([px0 + 12, py0 + 11, px0 + 26, py0 + 25], fill=rm["sensor_color"])
        draw.text((px0 + 36, (py0 + py1) // 2), rm["sensor"], fill="#f8fafc", font=font_dim, anchor="lm")
        bboxes.append(register_rect_bbox(f"sensor_{rm['name']}", px0, py0, px1, py1, kind="symbol"))

    # Draw door openings & swing arcs across shared walls
    for u, v in doors:
        ru, rv = rooms[u], rooms[v]
        ux0, uy0, ux1, uy1 = room_rects[u]
        vx0, vy0, vx1, vy1 = room_rects[v]
        if ru["row"] == rv["row"]:
            # Vertical shared wall
            wx = max(ux0, vx0)
            my = (uy0 + uy1) // 2
            draw.line([wx, my - 26, wx, my + 26], fill="#0e2240", width=8)
            draw.arc([wx - 28, my - 26, wx + 28, my + 30], start=270, end=360, fill="#38bdf8", width=2)
            draw.line([wx, my - 26, wx + 28, my - 26], fill="#38bdf8", width=2)
        else:
            # Horizontal shared wall
            wy = max(uy0, vy0)
            mx = (ux0 + ux1) // 2
            draw.line([mx - 26, wy, mx + 26, wy], fill="#0e2240", width=8)
            draw.arc([mx - 26, wy - 28, mx + 30, wy + 28], start=0, end=90, fill="#38bdf8", width=2)
            draw.line([mx - 26, wy, mx - 26, wy + 28], fill="#38bdf8", width=2)

    entities = [rm["name"] for rm in rooms] + [chosen_sensor]

    if difficulty == Difficulty.easy:
        target_rm = rng.choice(rooms)
        qtype = "room_area_lookup"
        question = f"What is the floor area (in square meters, m²) of '{target_rm['name']}'?"
        answer = str(target_rm["area"])
        steps = [
            f"Read dimensions of {target_rm['name']}: {target_rm['w_m']}m × {target_rm['h_m']}m.",
            f"Area = {target_rm['w_m']} * {target_rm['h_m']} = {target_rm['area']} m².",
        ]
        ref_entities = [target_rm["name"]]
    elif difficulty == Difficulty.medium:
        matching = [rm for rm in rooms if rm["sensor"] == chosen_sensor]
        total_area = sum(rm["area"] for rm in matching)
        qtype = "sensor_area_sum"
        question = f"What is the combined floor area (in m²) of all rooms equipped with a '{chosen_sensor}' sensor?"
        answer = str(total_area)
        steps = [
            f"Rooms with '{chosen_sensor}' sensor: {', '.join(f'{r['name']} ({r['area']} m²)' for r in matching)}.",
            f"Combined area = {total_area} m².",
        ]
        ref_entities = [rm["name"] for rm in matching] + [chosen_sensor]
    else:
        # Pick pair with longest BFS hop count >= 2
        best_pair = (rooms[0]["name"], rooms[-1]["name"], _bfs_distance(adj, rooms[0]["name"], rooms[-1]["name"]))
        for i in range(len(rooms)):
            for j in range(i + 1, len(rooms)):
                d = _bfs_distance(adj, rooms[i]["name"], rooms[j]["name"])
                if d > best_pair[2]:
                    best_pair = (rooms[i]["name"], rooms[j]["name"], d)
        src_r, dst_r, hops = best_pair
        qtype = "door_hop_count"
        question = (
            f"Starting inside '{src_r}', what is the minimum number of doorways you must pass through "
            f"to reach '{dst_r}' following the blue door openings?"
        )
        answer = str(hops)
        steps = [
            f"Follow shortest doorway path in CAD graph from {src_r} to {dst_r}.",
            f"Minimum doorway crossings = {hops}.",
        ]
        ref_entities = [src_r, dst_r]

    gt = GroundTruth(
        task_id=task_id,
        family=VisualFamily.blueprint_cad,
        difficulty=difficulty,
        seed=seed,
        layout_attempt=layout_attempt,
        title=title_str,
        image_width=W,
        image_height=H,
        entities=entities,
        data={
            "rooms": rooms,
            "doors": [[rooms[u]["name"], rooms[v]["name"]] for u, v in doors],
            "target_sensor": chosen_sensor,
        },
        bounding_boxes=bboxes,
    )
    qa = QAPair(
        task_id=task_id,
        family=VisualFamily.blueprint_cad,
        difficulty=difficulty,
        question_type=qtype,
        question=question,
        answer=answer,
        answer_type="number",
        unit="m^2" if difficulty != Difficulty.hard else "doors",
        tolerance=0.0,
        reasoning_steps=steps,
        referenced_entities=ref_entities,
    )
    return gt, qa, img
