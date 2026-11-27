"""Deterministic Top-Down Traffic Intersection Scene Generator (Pillow)."""

from __future__ import annotations

import random

from PIL import Image, ImageDraw

from factory.generators.utils import load_font, measure_pil_text_bbox, register_rect_bbox
from factory.schemas import BoundingBox, Difficulty, GroundTruth, QAPair, VisualFamily

APPROACHES = ["North", "South", "East", "West"]
SIGNALS = [
    ("RED", "#ef4444"),
    ("GREEN", "#22c55e"),
    ("YELLOW", "#eab308"),
]
VEHICLE_TYPES = [
    ("Sedan", "#38bdf8"),
    ("Truck", "#f59e0b"),
    ("Bus", "#a855f7"),
    ("Bike", "#34d399"),
]


def _draw_vehicle(draw: ImageDraw.ImageDraw, vtype: str, cx: int, cy: int, color: str, vertical: bool) -> tuple[int, int, int, int]:
    """Draw top-down vehicle icon and return bounding rectangle."""
    if vtype == "Bus":
        hw, hh = (16, 26) if vertical else (26, 16)
    elif vtype == "Truck":
        hw, hh = (15, 24) if vertical else (24, 15)
    elif vtype == "Bike":
        hw, hh = (8, 16) if vertical else (16, 8)
    else:  # Sedan
        hw, hh = (13, 20) if vertical else (20, 13)
    x0, y0, x1, y1 = cx - hw, cy - hh, cx + hw, cy + hh
    draw.rounded_rectangle([x0, y0, x1, y1], radius=5, fill=color, outline="#f8fafc", width=2)
    # Windshield stripe
    if vertical:
        draw.rectangle([x0 + 3, cy - 4, x1 - 3, cy + 4], fill="#0f172a")
    else:
        draw.rectangle([cx - 4, y0 + 3, cx + 4, y1 - 3], fill="#0f172a")
    return x0, y0, x1, y1


def generate_traffic_scene(
    seed: int,
    difficulty: Difficulty,
    task_id: str,
    layout_attempt: int = 0,
    dense_mode: bool = False,
) -> tuple[GroundTruth, QAPair, Image.Image]:
    """Generate a deterministic 4-way intersection scene with vehicles & traffic lights."""
    rng = random.Random(seed)

    speed_limit = rng.choice([30, 40, 50, 60])

    # Assign signals: at least one RED and at least one GREEN
    sig_pool = ["RED", "GREEN", rng.choice(["RED", "YELLOW"]), rng.choice(["GREEN", "YELLOW"])]
    rng.shuffle(sig_pool)
    signals = {app: sig_pool[i] for i, app in enumerate(APPROACHES)}

    # Ensure strictly unique vehicle counts across approaches for non-tied max comparison
    if difficulty == Difficulty.easy and not dense_mode:
        count_pool = [0, 1, 2, 3]
    elif dense_mode:
        count_pool = [1, 2, 3, 4]
    else:
        count_pool = [1, 2, 3, 0]
    rng.shuffle(count_pool)
    counts = {app: count_pool[i] for i, app in enumerate(APPROACHES)}
    # Guarantee RED approaches have >= 1 vehicle
    if sum(counts[a] for a in APPROACHES if signals[a] == "RED") == 0:
        red_app = next(a for a in APPROACHES if signals[a] == "RED")
        other_app = next(a for a in APPROACHES if counts[a] >= 2)
        counts[red_app], counts[other_app] = counts[other_app], counts[red_app]

    # Define non-overlapping fixed slots per approach arm (max 4 slots cleanly spaced)
    slot_coords = {
        "North": [(495, 130), (495, 200), (675, 130), (675, 200)],
        "South": [(495, 555), (495, 625), (675, 555), (675, 625)],
        "West": [(120, 345), (235, 345), (120, 435), (235, 435)],
        "East": [(910, 345), (1025, 345), (910, 435), (1025, 435)],
    }

    vehicles = []
    v_counter = 1
    for app in APPROACHES:
        n_v = min(4, counts[app])
        chosen_slots = slot_coords[app][:n_v]
        for cx, cy in chosen_slots:
            vtype, vcol = rng.choice(VEHICLE_TYPES)
            vehicles.append(
                {
                    "id": f"V{v_counter}",
                    "type": vtype,
                    "color": vcol,
                    "approach": app,
                    "signal_facing": signals[app],
                    "cx": cx,
                    "cy": cy,
                }
            )
            v_counter += 1

    # Render (1200x760)
    W, H = 1200, 760
    img = Image.new("RGB", (W, H), "#0b1322")
    draw = ImageDraw.Draw(img)

    font_title = load_font(22, bold=True)
    font_sub = load_font(13, bold=False)
    font_lbl = load_font(13, bold=True)
    font_small = load_font(11, bold=True)

    title_str = f"Intersection Traffic Telemetry Scene ({task_id.upper()})"
    draw.text((40, 20), title_str, fill="#f8fafc", font=font_title)
    draw.text((40, 50), "Top-down 4-way signalized junction • Signal panels indicate approach light status", fill="#94a3b8", font=font_sub)

    bboxes: list[BoundingBox] = [
        measure_pil_text_bbox(draw, "title", (40, 20), title_str, font_title),
        measure_pil_text_bbox(draw, "subtitle", (40, 50), "Top-down 4-way signalized junction • Signal panels indicate approach light status", font_sub),
    ]

    # Road asphalt
    draw.rectangle([420, 86, 780, 725], fill="#1e293b")
    draw.rectangle([40, 290, 1160, 495], fill="#1e293b")
    # Center intersection
    draw.rectangle([420, 290, 780, 495], fill="#243146", outline="#475569", width=1)
    # Dashed lane dividers
    for yy in range(96, 280, 24):
        draw.line([600, yy, 600, yy + 12], fill="#facc15", width=3)
    for yy in range(510, 715, 24):
        draw.line([600, yy, 600, yy + 12], fill="#facc15", width=3)
    for xx in range(52, 410, 24):
        draw.line([xx, 392, xx + 12, 392], fill="#facc15", width=3)
    for xx in range(795, 1150, 24):
        draw.line([xx, 392, xx + 12, 392], fill="#facc15", width=3)

    # Zebra crosswalk bars
    for i in range(6):
        draw.rectangle([435 + i * 54, 272, 465 + i * 54, 288], fill="#e2e8f0")
        draw.rectangle([435 + i * 54, 497, 465 + i * 54, 513], fill="#e2e8f0")
        draw.rectangle([402, 304 + i * 31, 418, 322 + i * 31], fill="#e2e8f0")
        draw.rectangle([782, 304 + i * 31, 798, 322 + i * 31], fill="#e2e8f0")

    # 4 corner park blocks + traffic light panels
    parks = [
        (40, 86, 400, 270),
        (800, 86, 1160, 270),
        (40, 515, 400, 725),
        (800, 515, 1160, 725),
    ]
    for px0, py0, px1, py1 in parks:
        draw.rounded_rectangle([px0, py0, px1, py1], radius=12, fill="#08241d", outline="#134e4a", width=2)

    # Speed limit sign in top-left corner park
    draw.rounded_rectangle([62, 106, 178, 174], radius=10, fill="#f8fafc", outline="#ef4444", width=3)
    draw.text((120, 124), "SPEED LIMIT", fill="#0f172a", font=font_small, anchor="mm")
    draw.text((120, 152), f"{speed_limit} km/h", fill="#dc2626", font=font_lbl, anchor="mm")
    bboxes.append(register_rect_bbox("speed_sign", 62, 106, 178, 174, kind="symbol"))

    # Vehicle Type Legend in bottom-left park
    draw.rounded_rectangle([62, 535, 225, 705], radius=10, fill="#0f172a", outline="#334155", width=2)
    draw.text((143, 554), "VEHICLE KEY", fill="#e2e8f0", font=font_small, anchor="mm")
    for l_idx, (vt, vc) in enumerate(VEHICLE_TYPES):
        ly = 582 + l_idx * 28
        draw.rounded_rectangle([78, ly - 8, 98, ly + 8], radius=3, fill=vc, outline="#f8fafc", width=1)
        draw.text((110, ly), vt, fill="#f1f5f9", font=font_small, anchor="lm")
    bboxes.append(register_rect_bbox("vehicle_legend", 62, 535, 225, 705, kind="legend"))

    # 4 Signal Indicator Cards inside the 4 corner blocks cleanly facing their approach
    sig_boxes = {
        "North": (245, 170, 385, 248),
        "East": (820, 170, 960, 248),
        "South": (820, 535, 960, 613),
        "West": (245, 535, 385, 613),
    }
    sig_colors = dict(SIGNALS)
    for app, (sx0, sy0, sx1, sy1) in sig_boxes.items():
        st = signals[app]
        sc = sig_colors[st]
        draw.rounded_rectangle([sx0, sy0, sx1, sy1], radius=10, fill="#0f172a", outline=sc, width=2)
        draw.ellipse([sx0 + 14, (sy0 + sy1) // 2 - 12, sx0 + 38, (sy0 + sy1) // 2 + 12], fill=sc, outline="#f8fafc", width=1)
        draw.text((sx0 + 48, sy0 + 22), f"{app}", fill="#cbd5e1", font=font_small, anchor="lm")
        draw.text((sx0 + 48, sy0 + 50), st, fill=sc, font=font_lbl, anchor="lm")
        bboxes.append(register_rect_bbox(f"signal_{app}", sx0, sy0, sx1, sy1, kind="symbol"))

    # Draw vehicles & tags cleanly
    for v in vehicles:
        is_vert = v["approach"] in ("North", "South")
        vx0, vy0, vx1, vy1 = _draw_vehicle(draw, v["type"], v["cx"], v["cy"], v["color"], is_vert)
        lbl = f"{v['id']}:{v['type']}"
        if is_vert:
            tx, ty, anc = v["cx"], vy1 + 6, "mt"
        else:
            tx, ty, anc = v["cx"], vy1 + 6, "mt"
        draw.text((tx, ty), lbl, fill="#f8fafc", font=font_small, anchor=anc)
        tb = measure_pil_text_bbox(draw, f"lbl_{v['id']}", (tx, ty), lbl, font_small, anchor=anc, pad=1)
        # Union icon + label box cleanly since label sits right under the icon
        bboxes.append(
            register_rect_bbox(
                f"veh_{v['id']}",
                min(vx0, tb.x0),
                min(vy0, tb.y0),
                max(vx1, tb.x1),
                max(vy1, tb.y1),
                kind="symbol",
            )
        )

    entities = APPROACHES + ["RED", "GREEN", "YELLOW"] + [v["id"] for v in vehicles]

    if difficulty == Difficulty.easy:
        target_app = max(APPROACHES, key=lambda a: counts[a])
        qtype = "count_approach_vehicles"
        question = f"How many vehicles total are positioned on the {target_app} approach arm?"
        answer = str(counts[target_app])
        answer_type = "number"
        unit = "vehicles"
        steps = [
            f"Inspect the {target_app} road approach.",
            f"Vehicles on {target_app}: {[v['id'] for v in vehicles if v['approach'] == target_app]}.",
            f"Count = {counts[target_app]}.",
        ]
        ref_entities = [target_app] + [v["id"] for v in vehicles if v["approach"] == target_app]
    elif difficulty == Difficulty.medium:
        max_app = max(APPROACHES, key=lambda a: counts[a])
        qtype = "busiest_approach"
        question = "Which road approach (`North`, `South`, `East`, or `West`) currently has the greatest number of vehicles?"
        answer = max_app
        answer_type = "string"
        unit = ""
        steps = [
            f"Vehicle counts per approach: {', '.join(f'{a}={counts[a]}' for a in APPROACHES)}.",
            f"Strict maximum approach = {max_app} ({counts[max_app]} vehicles).",
        ]
        ref_entities = list(APPROACHES)
    else:
        red_vehicles = [v for v in vehicles if v["signal_facing"] == "RED"]
        qtype = "vehicles_facing_red"
        question = "How many vehicles total across all approaches are currently facing a `RED` traffic signal?"
        answer = str(len(red_vehicles))
        answer_type = "number"
        unit = "vehicles"
        red_apps = [a for a in APPROACHES if signals[a] == "RED"]
        steps = [
            f"Approaches with RED signal: {red_apps}.",
            f"Vehicles in those approaches: {[v['id'] for v in red_vehicles]}.",
            f"Total facing RED = {len(red_vehicles)}.",
        ]
        ref_entities = ["RED"] + red_apps + [v["id"] for v in red_vehicles]

    gt = GroundTruth(
        task_id=task_id,
        family=VisualFamily.traffic_scene,
        difficulty=difficulty,
        seed=seed,
        layout_attempt=layout_attempt,
        title=title_str,
        image_width=W,
        image_height=H,
        entities=entities,
        data={
            "speed_limit": speed_limit,
            "signals": signals,
            "counts_by_approach": counts,
            "vehicles": vehicles,
        },
        bounding_boxes=bboxes,
    )
    qa = QAPair(
        task_id=task_id,
        family=VisualFamily.traffic_scene,
        difficulty=difficulty,
        question_type=qtype,
        question=question,
        answer=answer,
        answer_type=answer_type,
        unit=unit,
        tolerance=0.0,
        reasoning_steps=steps,
        referenced_entities=ref_entities,
    )
    return gt, qa, img
