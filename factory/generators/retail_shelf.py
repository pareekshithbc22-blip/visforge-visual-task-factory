"""Deterministic Supermarket Retail Shelf Display Generator (Pillow)."""

from __future__ import annotations

import random

from PIL import Image, ImageDraw

from factory.generators.utils import load_font, measure_pil_text_bbox, register_rect_bbox
from factory.schemas import BoundingBox, Difficulty, GroundTruth, QAPair, VisualFamily

PRODUCTS = [
    ("Cereal", "Red", "#ef4444"),
    ("Coffee", "Gold", "#f59e0b"),
    ("Juice", "Green", "#22c55e"),
    ("Pasta", "Blue", "#3b82f6"),
    ("Tea", "Teal", "#14b8a6"),
    ("Chips", "Pink", "#ec4899"),
]
# Base price + % off chosen so final discounted price is exact clean integer
PRICE_DISCOUNTS = [
    (12, 50, 6),
    (10, 20, 8),
    (8, 25, 6),
    (8, 50, 4),
    (10, 50, 5),
    (12, 25, 9),
    (10, 0, 10),
    (7, 0, 7),
    (11, 0, 11),
]


def generate_retail_shelf(
    seed: int,
    difficulty: Difficulty,
    task_id: str,
    layout_attempt: int = 0,
    dense_mode: bool = False,
) -> tuple[GroundTruth, QAPair, Image.Image]:
    """Generate a deterministic supermarket shelf fixture with prices, % discounts, & stock gaps."""
    rng = random.Random(seed)

    n_shelves = 3 if (difficulty == Difficulty.easy and not dense_mode) else (4 if dense_mode or difficulty == Difficulty.hard else 3)
    n_cols = 4 if (difficulty == Difficulty.easy and not dense_mode) else 5

    # Pick products with distinct names for cheapest comparison
    chosen_prods = rng.sample(PRODUCTS, min(len(PRODUCTS), 5))
    # Guarantee unique effective discounted price for each product archetype used
    chosen_deals = rng.sample(PRICE_DISCOUNTS, len(chosen_prods))
    # Ensure distinct net prices
    seen_nets: set[int] = set()
    prod_catalog = []
    for (pname, pcolor, phex), (base_p, disc_pct, net_p) in zip(chosen_prods, chosen_deals):
        while net_p in seen_nets:
            base_p += 1
            disc_pct = 0
            net_p = base_p
        seen_nets.add(net_p)
        prod_catalog.append(
            {
                "product": pname,
                "color_name": pcolor,
                "hex": phex,
                "base_price": base_p,
                "discount_pct": disc_pct,
                "final_price": net_p,
            }
        )

    slots = []
    out_of_stock_target = 2 if n_shelves == 3 else 3
    total_slots = n_shelves * n_cols
    empty_indices = set(rng.sample(range(total_slots), out_of_stock_target))
    # Guarantee all prod_catalog archetypes appear stocked at least once!
    stocked_positions = [idx for idx in range(total_slots) if idx not in empty_indices]
    for s_i, idx in enumerate(stocked_positions):
        r, c = divmod(idx, n_cols)
        archetype = prod_catalog[s_i % len(prod_catalog)] if s_i < len(prod_catalog) else rng.choice(prod_catalog)
        slots.append(
            {
                "shelf": r + 1,
                "slot": c + 1,
                "in_stock": True,
                **archetype,
            }
        )
    for idx in empty_indices:
        r, c = divmod(idx, n_cols)
        slots.append(
            {
                "shelf": r + 1,
                "slot": c + 1,
                "in_stock": False,
                "product": "OUT OF STOCK",
                "color_name": "None",
                "hex": "#334155",
                "base_price": 0,
                "discount_pct": 0,
                "final_price": 0,
            }
        )

    # Render (1200x760)
    W, H = 1200, 760
    img = Image.new("RGB", (W, H), "#090f1e")
    draw = ImageDraw.Draw(img)

    font_title = load_font(22, bold=True)
    font_sub = load_font(13, bold=False)
    font_prod = load_font(14, bold=True)
    font_price = load_font(14, bold=True)
    font_small = load_font(11, bold=True)

    title_str = f"Retail Store Shelf Inventory & Pricing Display ({task_id.upper()})"
    draw.text((40, 20), title_str, fill="#f8fafc", font=font_title)
    draw.text((40, 50), "Apply printed '% OFF' tags to base prices • Dashed slots are OUT OF STOCK ($0)", fill="#94a3b8", font=font_sub)

    bboxes: list[BoundingBox] = [
        measure_pil_text_bbox(draw, "title", (40, 20), title_str, font_title),
        measure_pil_text_bbox(draw, "subtitle", (40, 50), "Apply printed '% OFF' tags to base prices • Dashed slots are OUT OF STOCK ($0)", font_sub),
    ]

    # Fixture cabinet
    fx0, fy0, fx1, fy1 = 44, 86, W - 44, H - 30
    draw.rounded_rectangle([fx0, fy0, fx1, fy1], radius=14, fill="#111827", outline="#334155", width=3)

    shelf_h = (fy1 - fy0 - 20) // n_shelves
    col_w = (fx1 - fx0 - 110) // n_cols

    for s_num in range(1, n_shelves + 1):
        sy0 = fy0 + 12 + (s_num - 1) * shelf_h
        sy1 = sy0 + shelf_h - 14
        # Shelf plank bar
        draw.rectangle([fx0 + 16, sy1 - 8, fx1 - 16, sy1], fill="#475569")
        # Shelf label on left rail
        draw.text((fx0 + 52, (sy0 + sy1) // 2), f"S{s_num}", fill="#38bdf8", font=font_prod, anchor="mm")
        bboxes.append(measure_pil_text_bbox(draw, f"shelf_{s_num}_lbl", (fx0 + 52, (sy0 + sy1) // 2), f"S{s_num}", font_prod, anchor="mm", pad=2))

        row_items = sorted([x for x in slots if x["shelf"] == s_num], key=lambda k: k["slot"])
        for it in row_items:
            ix0 = fx0 + 92 + (it["slot"] - 1) * col_w + 10
            ix1 = ix0 + col_w - 20
            iy0 = sy0 + 8
            iy1 = sy1 - 14
            cx = (ix0 + ix1) // 2

            if not it["in_stock"]:
                draw.rounded_rectangle([ix0, iy0, ix1, iy1], radius=8, fill="#090e1a", outline="#f59e0b", width=2)
                draw.text((cx, (iy0 + iy1) // 2), "OUT OF STOCK", fill="#fbbf24", font=font_small, anchor="mm")
                bboxes.append(register_rect_bbox(f"oos_s{s_num}_{it['slot']}", ix0, iy0, ix1, iy1, kind="symbol"))
            else:
                draw.rounded_rectangle([ix0, iy0, ix1, iy1], radius=10, fill="#1e293b", outline=it["hex"], width=2)
                # Product package emblem bar
                draw.rounded_rectangle([ix0 + 14, iy0 + 10, ix1 - 14, iy0 + 36], radius=6, fill=it["hex"])
                draw.text((cx, iy0 + 23), it["product"], fill="#090d16", font=font_prod, anchor="mm")
                # Base price tag
                p_txt = f"${it['base_price']}.00"
                draw.text((cx, iy0 + 56), p_txt, fill="#f8fafc", font=font_price, anchor="mm")
                # Optional % OFF badge cleanly at bottom inside card
                if it["discount_pct"] > 0:
                    d_txt = f"{it['discount_pct']}% OFF"
                    draw.rounded_rectangle([cx - 38, iy1 - 28, cx + 38, iy1 - 6], radius=5, fill="#be123c")
                    draw.text((cx, iy1 - 17), d_txt, fill="#fff1f2", font=font_small, anchor="mm")
                bboxes.append(register_rect_bbox(f"item_s{s_num}_{it['slot']}", ix0, iy0, ix1, iy1, kind="symbol"))

    stocked = [x for x in slots if x["in_stock"]]
    entities = [p["product"] for p in prod_catalog] + [f"S{i}" for i in range(1, n_shelves + 1)]

    if difficulty == Difficulty.easy:
        target_p = rng.choice(prod_catalog)
        cnt = sum(1 for x in stocked if x["product"] == target_p["product"])
        qtype = "stock_count_product"
        question = f"Excluding `OUT OF STOCK` gaps, how many `{target_p['product']}` units are currently stocked on the shelves?"
        answer = str(cnt)
        answer_type = "number"
        unit = "units"
        steps = [
            f"Scan all shelves S1..S{n_shelves} for '{target_p['product']}'.",
            f"Stocked count = {cnt}.",
        ]
        ref_entities = [target_p["product"]]
    elif difficulty == Difficulty.medium:
        cheapest = min(prod_catalog, key=lambda p: p["final_price"])
        qtype = "cheapest_discounted_product"
        question = "After applying each item's `% OFF` discount tag to its printed price, which product name has the lowest effective price?"
        answer = cheapest["product"]
        answer_type = "string"
        unit = ""
        steps = [
            "Compute effective prices: "
            + ", ".join(
                f"{p['product']}=${p['base_price']}*(1-{p['discount_pct']}%)=${p['final_price']}"
                for p in prod_catalog
            ),
            f"Cheapest product = {cheapest['product']} (${cheapest['final_price']}).",
        ]
        ref_entities = [p["product"] for p in prod_catalog]
    else:
        target_shelf = rng.randint(1, n_shelves)
        shelf_stocked = [x for x in stocked if x["shelf"] == target_shelf]
        total_val = sum(x["final_price"] for x in shelf_stocked)
        qtype = "shelf_discounted_total"
        question = f"What is the total retail value (in USD $) of all stocked items on shelf `S{target_shelf}` after applying any `% OFF` stickers?"
        answer = str(total_val)
        answer_type = "number"
        unit = "USD"
        steps = [
            f"Items on S{target_shelf}: {', '.join(f'{x['product']} (${x['final_price']})' for x in shelf_stocked)}.",
            f"Total discounted shelf value = ${total_val}.",
        ]
        ref_entities = [f"S{target_shelf}"] + list({x["product"] for x in shelf_stocked})

    gt = GroundTruth(
        task_id=task_id,
        family=VisualFamily.retail_shelf,
        difficulty=difficulty,
        seed=seed,
        layout_attempt=layout_attempt,
        title=title_str,
        image_width=W,
        image_height=H,
        entities=entities,
        data={"shelves": n_shelves, "cols": n_cols, "catalog": prod_catalog, "slots": slots},
        bounding_boxes=bboxes,
    )
    qa = QAPair(
        task_id=task_id,
        family=VisualFamily.retail_shelf,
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
