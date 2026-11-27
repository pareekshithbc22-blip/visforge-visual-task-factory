"""Deterministic Electronic Circuit Schematic Generator (Pillow)."""

from __future__ import annotations

import random

from PIL import Image, ImageDraw

from factory.generators.utils import load_font, measure_pil_text_bbox, register_rect_bbox
from factory.schemas import BoundingBox, Difficulty, GroundTruth, QAPair, VisualFamily

PARALLEL_PAIRS = [
    (6, 12, 4),
    (10, 15, 6),
    (12, 24, 8),
    (15, 30, 10),
    (20, 30, 12),
    (12, 12, 6),
    (18, 36, 12),
]

LED_NAMES = ["LED-A", "LED-B", "LED-C", "LED-D"]
LED_COLORS = ["#22c55e", "#38bdf8", "#f59e0b", "#ec4899"]


def _split_series(total: int, count: int, rng: random.Random) -> list[int]:
    if count == 1 or total <= 4:
        return [total]
    first = rng.randint(2, total - 2)
    return [first, total - first]


def generate_circuit_schematic(
    seed: int,
    difficulty: Difficulty,
    task_id: str,
    layout_attempt: int = 0,
    dense_mode: bool = False,
) -> tuple[GroundTruth, QAPair, Image.Image]:
    """Generate a deterministic DC parallel-series circuit schematic and exact Q&A."""
    rng = random.Random(seed)

    n_branches = 2 if (difficulty == Difficulty.easy and not dense_mode) else (4 if dense_mode and difficulty == Difficulty.hard else 3)
    pair = rng.choice(PARALLEL_PAIRS)
    r_a, r_b, r_eq = pair
    current_amps = rng.choice([2, 3, 4, 5, 6])
    voltage = current_amps * r_eq

    # Select which branches are CLOSED
    branch_indices = list(range(n_branches))
    if difficulty == Difficulty.easy:
        closed_indices = {rng.choice(branch_indices)}
    else:
        closed_indices = set(rng.sample(branch_indices, 2))

    # Build branches
    closed_totals = [r_a, r_b]
    closed_ptr = 0
    branches = []
    resistor_counter = 1
    for i in range(n_branches):
        is_closed = i in closed_indices
        if is_closed and closed_ptr < len(closed_totals):
            branch_total = closed_totals[closed_ptr]
            closed_ptr += 1
        elif is_closed:
            branch_total = rng.choice([6, 8, 10, 12])
        else:
            branch_total = rng.choice([5, 7, 9, 11, 14, 16])

        n_res = 2 if (difficulty != Difficulty.easy or dense_mode) else 1
        res_vals = _split_series(branch_total, n_res, rng)
        resistors = []
        for rv in res_vals:
            resistors.append({"id": f"R{resistor_counter}", "ohms": rv})
            resistor_counter += 1

        branches.append(
            {
                "branch_id": f"B{i + 1}",
                "switch_id": f"S{i + 1}",
                "closed": is_closed,
                "resistors": resistors,
                "branch_resistance": sum(r["ohms"] for r in resistors),
                "led_id": LED_NAMES[i],
                "led_color": LED_COLORS[i],
            }
        )

    # Render image (1200x760)
    W, H = 1200, 760
    img = Image.new("RGB", (W, H), "#070d1d")
    draw = ImageDraw.Draw(img)

    # Subtle schematic dot grid
    for gx in range(40, W - 30, 32):
        for gy in range(85, H - 55, 32):
            draw.ellipse([gx - 1, gy - 1, gx + 1, gy + 1], fill="#1e293b")

    font_title = load_font(22, bold=True)
    font_sub = load_font(13, bold=False)
    font_lbl = load_font(14, bold=True)
    font_small = load_font(12, bold=True)

    title_str = f"DC Electronic Circuit Schematic — {voltage}V Supply"
    draw.text((40, 22), title_str, fill="#f8fafc", font=font_title)
    draw.text((40, 52), "Parallel Switch & Resistor Network • Closed switches energize branch LEDs", fill="#94a3b8", font=font_sub)

    bboxes: list[BoundingBox] = [
        measure_pil_text_bbox(draw, "title", (40, 22), title_str, font_title),
        measure_pil_text_bbox(draw, "subtitle", (40, 52), "Parallel Switch & Resistor Network • Closed switches energize branch LEDs", font_sub),
    ]

    # Outer schematic frame
    draw.rounded_rectangle([32, 84, W - 32, H - 28], radius=14, outline="#1e3a5f", width=2)

    rail_x_left = 185
    rail_x_right = 1060
    y_top = 185 if n_branches >= 3 else 245
    y_bot = 595 if n_branches >= 3 else 505
    y_step = (y_bot - y_top) / max(1, n_branches - 1) if n_branches > 1 else 0
    if layout_attempt > 0 and n_branches == 4:
        y_top = 165
        y_bot = 625
        y_step = (y_bot - y_top) / 3.0

    ys = [int(round(y_top + i * y_step)) for i in range(n_branches)]

    # Positive & Ground vertical bus bars
    draw.line([rail_x_left, ys[0], rail_x_left, ys[-1]], fill="#38bdf8", width=4)
    draw.line([rail_x_right, ys[0], rail_x_right, ys[-1]], fill="#64748b", width=4)

    # DC Battery on far left connecting to top/bottom bus
    bat_x = 115
    draw.line([bat_x, ys[0], rail_x_left, ys[0]], fill="#38bdf8", width=3)
    draw.line([bat_x, ys[-1], rail_x_left, ys[-1]], fill="#64748b", width=3)
    bat_cy = (ys[0] + ys[-1]) // 2
    draw.line([bat_x, ys[0], bat_x, bat_cy - 24], fill="#38bdf8", width=3)
    draw.line([bat_x, bat_cy + 24, bat_x, ys[-1]], fill="#64748b", width=3)
    # Battery plates
    draw.line([bat_x - 20, bat_cy - 20, bat_x + 20, bat_cy - 20], fill="#22d3ee", width=4)
    draw.line([bat_x - 11, bat_cy - 8, bat_x + 11, bat_cy - 8], fill="#94a3b8", width=3)
    draw.line([bat_x - 20, bat_cy + 6, bat_x + 20, bat_cy + 6], fill="#22d3ee", width=4)
    draw.line([bat_x - 11, bat_cy + 18, bat_x + 11, bat_cy + 18], fill="#94a3b8", width=3)

    v_lbl = f"V = {voltage}V"
    draw.text((bat_x - 72, bat_cy - 10), v_lbl, fill="#38bdf8", font=font_lbl, anchor="lt")
    bboxes.append(measure_pil_text_bbox(draw, "dc_source_label", (bat_x - 72, bat_cy - 10), v_lbl, font_lbl, pad=2))
    gnd_lbl = "GND (0V)"
    draw.text((rail_x_right + 14, bat_cy - 8), gnd_lbl, fill="#94a3b8", font=font_small, anchor="lt")
    bboxes.append(measure_pil_text_bbox(draw, "gnd_label", (rail_x_right + 14, bat_cy - 8), gnd_lbl, font_small, pad=2))

    for idx, br in enumerate(branches):
        yb = ys[idx]
        wire_col = "#34d399" if br["closed"] else "#475569"
        draw.line([rail_x_left, yb, rail_x_right, yb], fill=wire_col, width=3)
        draw.ellipse([rail_x_left - 5, yb - 5, rail_x_left + 5, yb + 5], fill="#38bdf8")
        draw.ellipse([rail_x_right - 5, yb - 5, rail_x_right + 5, yb + 5], fill="#94a3b8")

        # Branch tag
        b_lbl = br["branch_id"]
        draw.rounded_rectangle([205, yb - 46, 250, yb - 20], radius=6, fill="#111d38", outline="#38bdf8", width=1)
        draw.text((227, yb - 33), b_lbl, fill="#bae6fd", font=font_small, anchor="mm")
        bboxes.append(register_rect_bbox(f"branch_{b_lbl}", 205, yb - 46, 250, yb - 20, kind="label"))

        # Switch symbol centered at x=365
        sw_x0, sw_x1 = 330, 405
        draw.rectangle([sw_x0 - 4, yb - 12, sw_x1 + 4, yb + 12], fill="#070d1d")
        draw.ellipse([sw_x0 - 5, yb - 5, sw_x0 + 5, yb + 5], fill="#f8fafc")
        draw.ellipse([sw_x1 - 5, yb - 5, sw_x1 + 5, yb + 5], fill="#f8fafc")
        if br["closed"]:
            draw.line([sw_x0, yb, sw_x1, yb], fill="#10b981", width=5)
            sw_txt = f"{br['switch_id']}: CLOSED"
            sw_col = "#34d399"
        else:
            draw.line([sw_x0, yb, sw_x1 - 8, yb - 26], fill="#f59e0b", width=4)
            sw_txt = f"{br['switch_id']}: OPEN"
            sw_col = "#fbbf24"
        draw.text((367, yb - 36), sw_txt, fill=sw_col, font=font_small, anchor="mb")
        bboxes.append(measure_pil_text_bbox(draw, f"sw_{br['switch_id']}", (367, yb - 36), sw_txt, font_small, anchor="mb", pad=2))

        # Resistors at x=545 (and x=745 if 2 resistors)
        res_xs = [635] if len(br["resistors"]) == 1 else [535, 735]
        for r_idx, res in enumerate(br["resistors"]):
            rx = res_xs[r_idx]
            rx0, ry0, rx1, ry1 = rx - 46, yb - 16, rx + 46, yb + 16
            draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=5, fill="#1e293b", outline="#a78bfa", width=2)
            # Small zigzag inside box border accent
            draw.text((rx, yb), f"{res['ohms']} Ω", fill="#f8fafc", font=font_small, anchor="mm")
            r_lbl = f"{res['id']} ({res['ohms']} Ω)"
            draw.text((rx, yb - 24), r_lbl, fill="#c4b5fd", font=font_small, anchor="mb")
            bboxes.append(measure_pil_text_bbox(draw, f"res_{res['id']}", (rx, yb - 24), r_lbl, font_small, anchor="mb", pad=2))

        # LED bulb at x=940
        lx = 945
        if br["closed"]:
            draw.ellipse([lx - 22, yb - 22, lx + 22, yb + 22], fill="#1e293b", outline=br["led_color"], width=3)
            draw.ellipse([lx - 13, yb - 13, lx + 13, yb + 13], fill=br["led_color"])
            led_txt = f"{br['led_id']} (LIT)"
            led_col = br["led_color"]
        else:
            draw.ellipse([lx - 18, yb - 18, lx + 18, yb + 18], fill="#0f172a", outline="#475569", width=2)
            draw.line([lx - 9, yb - 9, lx + 9, yb + 9], fill="#475569", width=2)
            draw.line([lx - 9, yb + 9, lx + 9, yb - 9], fill="#475569", width=2)
            led_txt = f"{br['led_id']} (OFF)"
            led_col = "#94a3b8"
        draw.text((lx, yb - 28), led_txt, fill=led_col, font=font_small, anchor="mb")
        bboxes.append(measure_pil_text_bbox(draw, f"led_{br['led_id']}", (lx, yb - 28), led_txt, font_small, anchor="mb", pad=2))

    # Footer legend
    footer = "Formula: Parallel Req = (R_a * R_b) / (R_a + R_b)  |  Total Current I = V / Req  (OPEN branches draw 0 A)"
    draw.text((48, H - 56), footer, fill="#cbd5e1", font=font_sub)
    bboxes.append(measure_pil_text_bbox(draw, "footer_formula", (48, H - 56), footer, font_sub, pad=1))

    # Compute exact QA
    entities = [f"V={voltage}V"]
    for br in branches:
        entities.extend([br["branch_id"], br["switch_id"], br["led_id"]])
        entities.extend(r["id"] for r in br["resistors"])

    closed_branches = [br for br in branches if br["closed"]]
    if difficulty == Difficulty.easy:
        target = closed_branches[0]
        qtype = "active_led_lookup"
        question = (
            f"Based on the switch states shown in the schematic ({', '.join(b['switch_id'] for b in branches)}), "
            f"which single LED is energized (ON)?"
        )
        answer = target["led_id"]
        answer_type = "string"
        unit = ""
        steps = [
            f"Check switch states: {', '.join(b['switch_id'] + '=' + ('CLOSED' if b['closed'] else 'OPEN') for b in branches)}",
            f"Only switch {target['switch_id']} in branch {target['branch_id']} is CLOSED.",
            f"Therefore, {target['led_id']} is energized and ON.",
        ]
        ref_entities = [target["switch_id"], target["branch_id"], target["led_id"]]
    elif difficulty == Difficulty.medium:
        b1, b2 = closed_branches[0], closed_branches[1]
        qtype = "equivalent_resistance"
        question = (
            f"Considering only the active branches whose switches are CLOSED, "
            f"what is the total equivalent resistance (in Ohms) of the circuit?"
        )
        answer = str(r_eq)
        answer_type = "number"
        unit = "Ohms"
        steps = [
            f"Active CLOSED branches: {b1['branch_id']} (total {b1['branch_resistance']} Ω) and {b2['branch_id']} (total {b2['branch_resistance']} Ω).",
            f"Parallel equivalent Req = ({b1['branch_resistance']} * {b2['branch_resistance']}) / ({b1['branch_resistance']} + {b2['branch_resistance']}) = {r_eq} Ω.",
        ]
        ref_entities = [b1["branch_id"], b1["switch_id"], b2["branch_id"], b2["switch_id"]]
    else:
        b1, b2 = closed_branches[0], closed_branches[1]
        qtype = "circuit_current_amps"
        question = (
            f"With the {voltage}V DC supply and the switch positions shown, "
            f"what is the total current I (in Amps) flowing through the closed parallel branches?"
        )
        answer = str(current_amps)
        answer_type = "number"
        unit = "Amps"
        steps = [
            f"Active CLOSED branches: {b1['branch_id']} ({b1['branch_resistance']} Ω) and {b2['branch_id']} ({b2['branch_resistance']} Ω).",
            f"Parallel Req = {r_eq} Ω (OPEN branches carry 0 A).",
            f"Ohm's Law: I = V / Req = {voltage} / {r_eq} = {current_amps} Amps.",
        ]
        ref_entities = [f"V={voltage}V", b1["branch_id"], b2["branch_id"]]

    gt = GroundTruth(
        task_id=task_id,
        family=VisualFamily.circuit_schematic,
        difficulty=difficulty,
        seed=seed,
        layout_attempt=layout_attempt,
        title=title_str,
        image_width=W,
        image_height=H,
        entities=entities,
        data={
            "voltage": voltage,
            "branches": branches,
            "equivalent_resistance": r_eq,
            "total_current_amps": current_amps,
        },
        bounding_boxes=bboxes,
    )
    qa = QAPair(
        task_id=task_id,
        family=VisualFamily.circuit_schematic,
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
