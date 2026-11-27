"""Deterministic Enterprise Invoice Document Generator (Pillow)."""

from __future__ import annotations

import random

from PIL import Image, ImageDraw

from factory.generators.utils import load_font, measure_pil_text_bbox, register_rect_bbox
from factory.schemas import BoundingBox, Difficulty, GroundTruth, QAPair, VisualFamily

VENDORS = ["Apex Cloud Systems", "Vertex Hardware Corp", "Aegis CyberSec Ltd", "NovaTech Enterprise"]
ITEMS_CATALOG = [
    ("GPU Node Cluster", "Hardware", [120, 150, 200]),
    ("API Gateway Pro", "Cloud", [40, 60, 80]),
    ("ZeroTrust Seat", "Security", [25, 35, 50]),
    ("Vector DB Tier", "Cloud", [50, 75, 100]),
    ("NVMe Rack Unit", "Hardware", [90, 110, 140]),
    ("SIEM Audit Pack", "Security", [30, 45, 60]),
    ("Edge Router X4", "Hardware", [80, 100, 130]),
]
STAMPS = [
    ("PAID", "#10b981", "#ecfdf5"),
    ("DUE", "#f59e0b", "#fffbeb"),
    ("OVERDUE", "#ef4444", "#fef2f2"),
]


def generate_invoice_doc(
    seed: int,
    difficulty: Difficulty,
    task_id: str,
    layout_attempt: int = 0,
    dense_mode: bool = False,
) -> tuple[GroundTruth, QAPair, Image.Image]:
    """Generate a deterministic structured enterprise invoice image and financial Q&A."""
    rng = random.Random(seed)

    vendor = rng.choice(VENDORS)
    inv_num = f"INV-{rng.randint(2401, 9899)}"
    stamp, stamp_col, stamp_bg = rng.choice(STAMPS)

    n_rows = 6 if dense_mode else (4 if difficulty == Difficulty.easy else (5 if difficulty == Difficulty.medium else 6))
    chosen_specs = rng.sample(ITEMS_CATALOG, n_rows)

    rows = []
    for item_name, cat, prices in chosen_specs:
        qty = rng.randint(1, 5)
        unit_p = rng.choice(prices)
        line_total = qty * unit_p
        rows.append(
            {
                "item": item_name,
                "category": cat,
                "qty": qty,
                "unit_price": unit_p,
                "line_total": line_total,
            }
        )

    # Ensure target category appears >= 2 times
    target_cat = rng.choice(["Cloud", "Hardware", "Security"])
    if sum(1 for r in rows if r["category"] == target_cat) < 2:
        rows[0]["category"] = target_cat
        rows[1]["category"] = target_cat

    subtotal = sum(r["line_total"] for r in rows)
    tax_rate = 10  # clean integer percentage -> compute tax_amount cleanly
    tax_amount = round(subtotal * tax_rate / 100)
    # Adjust subtotal by adding a small quantity tweak if needed so subtotal % 10 == 0 (exact integer tax!)
    rem = subtotal % 10
    if rem != 0:
        add_qty = 10 - rem
        rows[0]["qty"] += add_qty
        rows[0]["unit_price"] = max(10, (rows[0]["unit_price"] // 10) * 10 + 1) if False else rows[0]["unit_price"]
        # Simpler: set rows[0] unit_price += add_qty so line_total adds exactly (10 - rem) when qty == 1, or adjust row delta directly!
        rows[0]["qty"] = 1
        rows[0]["line_total"] = rows[0]["unit_price"]
        subtotal = sum(r["line_total"] for r in rows)
        rem2 = subtotal % 10
        if rem2 != 0:
            rows[0]["unit_price"] += (10 - rem2)
            rows[0]["line_total"] = rows[0]["unit_price"]
            subtotal = sum(r["line_total"] for r in rows)
    tax_amount = (subtotal * tax_rate) // 100
    discount = rng.choice([25, 40, 50, 75])
    net_payable = subtotal + tax_amount - discount

    # Render (1200x760)
    W, H = 1200, 760
    img = Image.new("RGB", (W, H), "#0b1120")
    draw = ImageDraw.Draw(img)

    # Crisp paper sheet card
    px0, py0, px1, py1 = 68, 36, W - 68, H - 36
    draw.rounded_rectangle([px0, py0, px1, py1], radius=14, fill="#f8fafc", outline="#334155", width=2)
    draw.rectangle([px0, py0, px1, py0 + 108], fill="#1e293b")

    font_title = load_font(22, bold=True)
    font_sub = load_font(13, bold=False)
    font_hdr = load_font(14, bold=True)
    font_cell = load_font(14, bold=False)
    font_stamp = load_font(20, bold=True)

    draw.text((px0 + 32, py0 + 24), f"{vendor} — COMMERCIAL INVOICE", fill="#ffffff", font=font_title)
    draw.text((px0 + 32, py0 + 62), f"Invoice #: {inv_num}   |   Currency: USD ($)   |   Net-30 Terms", fill="#cbd5e1", font=font_sub)

    bboxes: list[BoundingBox] = [
        measure_pil_text_bbox(draw, "vendor_title", (px0 + 32, py0 + 24), f"{vendor} — COMMERCIAL INVOICE", font_title),
        measure_pil_text_bbox(draw, "inv_meta", (px0 + 32, py0 + 62), f"Invoice #: {inv_num}   |   Currency: USD ($)   |   Net-30 Terms", font_sub),
    ]

    # Status stamp top-right inside header
    sx0, sy0, sx1, sy1 = px1 - 190, py0 + 24, px1 - 30, py0 + 80
    draw.rounded_rectangle([sx0, sy0, sx1, sy1], radius=8, fill=stamp_bg, outline=stamp_col, width=3)
    draw.text(((sx0 + sx1) // 2, (sy0 + sy1) // 2), stamp, fill=stamp_col, font=font_stamp, anchor="mm")
    bboxes.append(register_rect_bbox(f"stamp_{stamp}", sx0, sy0, sx1, sy1, kind="symbol"))

    # Table Header
    col_x = [105, 395, 585, 725, 925]
    headers = ["Line Item", "Category", "Qty", "Unit Price", "Line Total"]
    ty = py0 + 135
    draw.rectangle([95, ty, px1 - 30, ty + 38], fill="#e2e8f0")
    for hx, htxt in zip(col_x, headers):
        draw.text((hx, ty + 19), htxt, fill="#0f172a", font=font_hdr, anchor="lm")
        bboxes.append(measure_pil_text_bbox(draw, f"hdr_{htxt}", (hx, ty + 19), htxt, font_hdr, anchor="lm", pad=1))

    row_h = 46 if n_rows <= 5 else 42
    for idx, r in enumerate(rows):
        ry = ty + 42 + idx * row_h
        if idx % 2 == 1:
            draw.rectangle([95, ry, px1 - 30, ry + row_h], fill="#f1f5f9")
        vals = [r["item"], r["category"], str(r["qty"]), f"${r['unit_price']}", f"${r['line_total']}"]
        for c_i, (cx, v) in enumerate(zip(col_x, vals)):
            draw.text((cx, ry + row_h // 2), v, fill="#1e293b", font=font_cell, anchor="lm")
            bboxes.append(measure_pil_text_bbox(draw, f"r{idx}_c{c_i}", (cx, ry + row_h // 2), v, font_cell, anchor="lm", pad=1))

    # Summary Footer block at bottom right
    fy = py1 - 155
    draw.line([95, fy - 12, px1 - 30, fy - 12], fill="#cbd5e1", width=2)
    summary_rows = [
        ("Subtotal:", f"${subtotal}", "#334155"),
        (f"Tax ({tax_rate}%):", f"${tax_amount}", "#334155"),
        ("Discount:", f"-${discount}", "#059669"),
        ("Net Payable:", f"${net_payable}", "#0f172a"),
    ]
    for s_i, (slbl, sval, scol) in enumerate(summary_rows):
        sy = fy + s_i * 32
        fnt = font_hdr if s_i == 3 else font_cell
        draw.text((770, sy), slbl, fill=scol, font=fnt, anchor="lt")
        draw.text((945, sy), sval, fill=scol, font=fnt, anchor="lt")
        bboxes.append(measure_pil_text_bbox(draw, f"sum_lbl_{s_i}", (770, sy), slbl, fnt, anchor="lt", pad=1))
        bboxes.append(measure_pil_text_bbox(draw, f"sum_val_{s_i}", (945, sy), sval, fnt, anchor="lt", pad=1))

    # Left footer note
    draw.text((105, fy + 24), "Authorized Digital Ledger Copy", fill="#64748b", font=font_sub)
    bboxes.append(measure_pil_text_bbox(draw, "footer_note", (105, fy + 24), "Authorized Digital Ledger Copy", font_sub, pad=1))

    entities = [inv_num, stamp, target_cat] + [r["item"] for r in rows]

    if difficulty == Difficulty.easy:
        qtype = "invoice_stamp_lookup"
        question = f"What payment status stamp (`PAID`, `DUE`, or `OVERDUE`) appears on invoice {inv_num}?"
        answer = stamp
        answer_type = "string"
        unit = ""
        steps = [
            f"Locate top-right status stamp on {inv_num}.",
            f"Status stamp = {stamp}.",
        ]
        ref_entities = [inv_num, stamp]
    elif difficulty == Difficulty.medium:
        cat_rows = [r for r in rows if r["category"] == target_cat]
        cat_sum = sum(r["line_total"] for r in cat_rows)
        qtype = "category_subtotal"
        question = f"What is the combined Line Total (in USD) for all '{target_cat}' category items on {inv_num}?"
        answer = str(cat_sum)
        answer_type = "number"
        unit = "USD"
        steps = [
            f"Filter rows with Category == '{target_cat}': {', '.join(f'{r['item']} (${r['line_total']})' for r in cat_rows)}.",
            f"Sum = ${cat_sum}.",
        ]
        ref_entities = [inv_num, target_cat] + [r["item"] for r in cat_rows]
    else:
        qtype = "net_payable_calc"
        question = f"Using Subtotal + Tax ({tax_rate}%) - Discount from invoice {inv_num}, what is the exact Net Payable amount in USD?"
        answer = str(net_payable)
        answer_type = "number"
        unit = "USD"
        steps = [
            f"Subtotal = ${subtotal}, Tax ({tax_rate}%) = ${tax_amount}, Discount = -${discount}.",
            f"Net Payable = {subtotal} + {tax_amount} - {discount} = ${net_payable}.",
        ]
        ref_entities = [inv_num]

    gt = GroundTruth(
        task_id=task_id,
        family=VisualFamily.invoice_doc,
        difficulty=difficulty,
        seed=seed,
        layout_attempt=layout_attempt,
        title=f"{vendor} Invoice {inv_num}",
        image_width=W,
        image_height=H,
        entities=entities,
        data={
            "vendor": vendor,
            "invoice_number": inv_num,
            "stamp": stamp,
            "rows": rows,
            "subtotal": subtotal,
            "tax_rate": tax_rate,
            "tax_amount": tax_amount,
            "discount": discount,
            "net_payable": net_payable,
        },
        bounding_boxes=bboxes,
    )
    qa = QAPair(
        task_id=task_id,
        family=VisualFamily.invoice_doc,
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
