"""Deterministic Engineering Agile Kanban Board Generator (Pillow)."""

from __future__ import annotations

import random

from PIL import Image, ImageDraw

from factory.generators.utils import load_font, measure_pil_text_bbox, register_rect_bbox
from factory.schemas import BoundingBox, Difficulty, GroundTruth, QAPair, VisualFamily

COLUMNS = ["Backlog", "In Progress", "Review", "Done"]
ASSIGNEES = ["Alice", "Bob", "Chen", "Maya"]
PRIORITIES = [
    ("P0", "#ef4444"),
    ("P1", "#f97316"),
    ("P2", "#38bdf8"),
    ("P3", "#94a3b8"),
]
TAGS = [
    ("BLOCKED", "#be123c"),
    ("OVERDUE", "#b45309"),
    ("ON TRACK", "#047857"),
]


def generate_kanban_board(
    seed: int,
    difficulty: Difficulty,
    task_id: str,
    layout_attempt: int = 0,
    dense_mode: bool = False,
) -> tuple[GroundTruth, QAPair, Image.Image]:
    """Generate a deterministic 4-column Agile Kanban board with story points, priorities & tags."""
    rng = random.Random(seed)

    # Distribute 2..4 cards per column cleanly (max 4 fits in 760px height with zero overlap)
    if difficulty == Difficulty.easy and not dense_mode:
        col_counts = {c: rng.choice([2, 3]) for c in COLUMNS}
    elif dense_mode or difficulty == Difficulty.hard:
        col_counts = {c: rng.choice([3, 4]) for c in COLUMNS}
    else:
        col_counts = {c: rng.choice([2, 3, 4]) for c in COLUMNS}

    cards = []
    cid = 101
    for col in COLUMNS:
        for _ in range(col_counts[col]):
            prio, pcol = rng.choice(PRIORITIES)
            assignee = rng.choice(ASSIGNEES)
            pts = rng.choice([2, 3, 5, 8])
            tag, tcol = rng.choice(TAGS)
            cards.append(
                {
                    "id": f"ENG-{cid}",
                    "column": col,
                    "priority": prio,
                    "prio_color": pcol,
                    "assignee": assignee,
                    "points": pts,
                    "tag": tag,
                    "tag_color": tcol,
                }
            )
            cid += 1

    # Guarantee strictly unique max story-points column for hard comparison
    col_pts = {c: sum(x["points"] for x in cards if x["column"] == c) for c in COLUMNS}
    max_pts = max(col_pts.values())
    top_cols = [c for c, v in col_pts.items() if v == max_pts]
    if len(top_cols) > 1:
        bump_col = top_cols[0]
        target_card = next(x for x in cards if x["column"] == bump_col)
        target_card["points"] += 3
        col_pts[bump_col] += 3

    # Guarantee at least 1 high-priority blocked card & every assignee appears >=1
    for a_idx, asg in enumerate(ASSIGNEES):
        if not any(x["assignee"] == asg for x in cards):
            cards[a_idx % len(cards)]["assignee"] = asg
    if not any(x["tag"] == "BLOCKED" and x["priority"] in ("P0", "P1") for x in cards):
        cards[0]["tag"] = "BLOCKED"
        cards[0]["tag_color"] = "#be123c"
        cards[0]["priority"] = "P0"
        cards[0]["prio_color"] = "#ef4444"

    # Render (1200x760)
    W, H = 1200, 760
    img = Image.new("RGB", (W, H), "#090d1b")
    draw = ImageDraw.Draw(img)

    font_title = load_font(22, bold=True)
    font_sub = load_font(13, bold=False)
    font_col = load_font(15, bold=True)
    font_card = load_font(13, bold=True)
    font_small = load_font(11, bold=True)

    title_str = f"Sprint Engineering Kanban Board ({task_id.upper()})"
    draw.text((40, 20), title_str, fill="#f8fafc", font=font_title)
    draw.text((40, 50), "Each card displays ID, Priority (P0–P3), Story Points (pts), Assignee, and Status tag", fill="#94a3b8", font=font_sub)

    bboxes: list[BoundingBox] = [
        measure_pil_text_bbox(draw, "title", (40, 20), title_str, font_title),
        measure_pil_text_bbox(draw, "subtitle", (40, 50), "Each card displays ID, Priority (P0–P3), Story Points (pts), Assignee, and Status tag", font_sub),
    ]

    col_accents = ["#38bdf8", "#a855f7", "#f59e0b", "#10b981"]
    col_w = 266
    col_gap = 20
    start_x = 36

    for c_idx, col_name in enumerate(COLUMNS):
        cx0 = start_x + c_idx * (col_w + col_gap)
        cx1 = cx0 + col_w
        cy0, cy1 = 88, H - 24
        accent = col_accents[c_idx]

        draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=12, fill="#11172b", outline="#1e293b", width=2)
        draw.rectangle([cx0 + 2, cy0 + 2, cx1 - 2, cy0 + 44], fill="#172038")
        draw.line([cx0, cy0 + 44, cx1, cy0 + 44], fill=accent, width=2)
        col_cards = [x for x in cards if x["column"] == col_name]
        draw.text((cx0 + 16, cy0 + 23), col_name, fill="#f8fafc", font=font_col, anchor="lm")
        draw.text((cx1 - 14, cy0 + 23), f"{len(col_cards)}", fill=accent, font=font_col, anchor="rm")
        bboxes.append(register_rect_bbox(f"col_hdr_{col_name}", cx0 + 4, cy0 + 4, cx1 - 4, cy0 + 40, kind="label"))

        card_h = 122
        card_gap = 12
        for k_idx, card in enumerate(col_cards):
            kx0 = cx0 + 12
            kx1 = cx1 - 12
            ky0 = cy0 + 58 + k_idx * (card_h + card_gap)
            ky1 = ky0 + card_h

            draw.rounded_rectangle([kx0, ky0, kx1, ky1], radius=9, fill="#1b2440", outline="#334155", width=2)
            # Top row: Card ID (left) + Priority pill (right)
            draw.text((kx0 + 12, ky0 + 18), card["id"], fill="#7dd3fc", font=font_card, anchor="lm")
            draw.rounded_rectangle([kx1 - 46, ky0 + 8, kx1 - 10, ky0 + 28], radius=5, fill=card["prio_color"])
            draw.text((kx1 - 28, ky0 + 18), card["priority"], fill="#ffffff", font=font_small, anchor="mm")
            # Middle row: Assignee + Points
            draw.text((kx0 + 12, ky0 + 54), f"Owner: {card['assignee']}", fill="#e2e8f0", font=font_card, anchor="lm")
            draw.rounded_rectangle([kx1 - 64, ky0 + 44, kx1 - 10, ky0 + 66], radius=5, fill="#0f172a", outline="#38bdf8", width=1)
            draw.text((kx1 - 37, ky0 + 55), f"{card['points']} pts", fill="#bae6fd", font=font_small, anchor="mm")
            # Bottom row: Status Tag pill
            draw.rounded_rectangle([kx0 + 12, ky0 + 82, kx0 + 106, ky0 + 106], radius=6, fill=card["tag_color"])
            draw.text((kx0 + 59, ky0 + 94), card["tag"], fill="#ffffff", font=font_small, anchor="mm")

            bboxes.append(register_rect_bbox(f"card_{card['id']}", kx0, ky0, kx1, ky1, kind="symbol"))

    entities = COLUMNS + ASSIGNEES + [c["id"] for c in cards]

    if difficulty == Difficulty.easy:
        blocked_hp = [c for c in cards if c["tag"] == "BLOCKED" and c["priority"] in ("P0", "P1")]
        qtype = "count_blocked_high_priority"
        question = "Across the entire Kanban board, how many cards have status `BLOCKED` AND priority `P0` or `P1`?"
        answer = str(len(blocked_hp))
        answer_type = "number"
        unit = "cards"
        steps = [
            f"Filter cards with tag=='BLOCKED' and priority in ['P0', 'P1']: {[c['id'] for c in blocked_hp]}.",
            f"Count = {len(blocked_hp)}.",
        ]
        ref_entities = [c["id"] for c in blocked_hp] or [cards[0]["id"]]
    elif difficulty == Difficulty.medium:
        target_asg = rng.choice(ASSIGNEES)
        asg_cards = [c for c in cards if c["assignee"] == target_asg]
        total_pts = sum(c["points"] for c in asg_cards)
        qtype = "assignee_story_points"
        question = f"What is the total Story Points (`pts`) assigned to `{target_asg}` across all 4 columns?"
        answer = str(total_pts)
        answer_type = "number"
        unit = "pts"
        steps = [
            f"Cards assigned to {target_asg}: {', '.join(f'{c['id']} ({c['points']} pts)' for c in asg_cards)}.",
            f"Total story points = {total_pts}.",
        ]
        ref_entities = [target_asg] + [c["id"] for c in asg_cards]
    else:
        max_col = max(COLUMNS, key=lambda c: col_pts[c])
        qtype = "column_highest_points"
        question = "Which Kanban column (`Backlog`, `In Progress`, `Review`, or `Done`) has the highest combined Story Points (`pts`)?"
        answer = max_col
        answer_type = "string"
        unit = ""
        steps = [
            f"Column story points: {', '.join(f'{c}={col_pts[c]} pts' for c in COLUMNS)}.",
            f"Strict highest workload column = {max_col} ({col_pts[max_col]} pts).",
        ]
        ref_entities = list(COLUMNS)

    gt = GroundTruth(
        task_id=task_id,
        family=VisualFamily.kanban_board,
        difficulty=difficulty,
        seed=seed,
        layout_attempt=layout_attempt,
        title=title_str,
        image_width=W,
        image_height=H,
        entities=entities,
        data={"columns": COLUMNS, "column_points": col_pts, "cards": cards},
        bounding_boxes=bboxes,
    )
    qa = QAPair(
        task_id=task_id,
        family=VisualFamily.kanban_board,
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
