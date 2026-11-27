"""Deterministic Financial & Telemetry Multi-Panel Chart Generator."""

from __future__ import annotations

import io
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from factory.generators.utils import extract_mpl_text_bboxes
from factory.schemas import Difficulty, GroundTruth, QAPair, VisualFamily

SECTORS = [
    ("Cloud Compute", "Storage Ops", "AI Inference", "Net Fabric"),
    ("North America", "EMEA", "APAC", "LATAM"),
    ("Retail Core", "Enterprise SaaS", "Marketplace", "FinOps"),
    ("Hardware Div", "Firmware Eng", "Edge Telemetry", "Robotics"),
]

METRICS = [
    ("Quarterly Revenue", "$M", "Target Quota"),
    ("Operating Cashflow", "$M", "Baseline Plan"),
    ("Gross Throughput", "k-ops", "SLA Target"),
    ("Net Bookings", "$M", "Forecast Floor"),
]

DISTRACTOR_METRICS = [
    ("Support Tickets (k)", "k"),
    ("Server Power Draw (MW)", "MW"),
    ("Latency Jitter (ms)", "ms"),
    ("Cache Misses (%)", "%"),
]


def generate_financial_chart(
    seed: int,
    difficulty: Difficulty,
    task_id: str,
    layout_attempt: int = 0,
    dense_mode: bool = False,
) -> tuple[GroundTruth, QAPair, Image.Image]:
    """Generate deterministic financial/telemetry chart, ground truth, and Q&A."""
    rng = random.Random(seed)

    if difficulty == Difficulty.easy:
        n_periods = 6 if dense_mode else 4
        n_series = 3 if dense_mode else 2
        periods = [f"Q{i+1}-25" if i < 4 else f"Q{i-3}-26" for i in range(n_periods)]
    elif difficulty == Difficulty.medium:
        n_periods = 8 if dense_mode else 6
        n_series = 4 if dense_mode else 3
        periods = [f"Q{i+1}" if i < 4 else f"Q{i-3}'26" for i in range(n_periods)]
    else:
        n_periods = 10 if dense_mode else 8
        n_series = 4 if dense_mode else 3
        periods = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"][:n_periods]

    sector_tuple = rng.choice(SECTORS)
    series_names = list(sector_tuple[:n_series])
    metric_name, unit, threshold_label = rng.choice(METRICS)
    distractor_name, distractor_unit = rng.choice(DISTRACTOR_METRICS)
    company_code = f"VF-{rng.randint(100, 999)}"

    # Generate distinct integer values so comparisons have no accidental ties
    series_data: dict[str, list[int]] = {}
    for s_idx, s_name in enumerate(series_names):
        base = rng.randint(28 + s_idx * 10, 52 + s_idx * 12)
        vals = []
        for p_idx in range(n_periods):
            val = base + rng.randint(-12, 24) + p_idx * rng.randint(1, 5)
            val = max(12, min(145, val))
            vals.append(int(val))
        series_data[s_name] = vals

    # Trend line (composite index or average + offset)
    trend_vals = []
    for p_idx in range(n_periods):
        avg_v = sum(series_data[s][p_idx] for s in series_names) / n_series
        trend_vals.append(int(round(avg_v + rng.randint(-6, 10))))

    threshold_val = int(round(sum(trend_vals) / len(trend_vals))) + rng.randint(-3, 6)
    distractor_vals = [rng.randint(15, 95) for _ in range(n_periods)]

    # Pick question deterministically based on difficulty
    q_types = {
        Difficulty.easy: ["exact_lookup", "period_delta"],
        Difficulty.medium: ["yoy_delta", "max_gap_period"],
        Difficulty.hard: ["threshold_count", "max_gap_delta"],
    }
    q_type = rng.choice(q_types[difficulty])

    if q_type == "exact_lookup":
        target_s = rng.choice(series_names)
        target_p_idx = rng.randrange(n_periods)
        target_p = periods[target_p_idx]
        ans_val = series_data[target_s][target_p_idx]
        question = (
            f"In the top {metric_name} chart ({company_code}), what is the exact "
            f"{target_s} value (in {unit}) for period {target_p}?"
        )
        answer = str(ans_val)
        answer_type = "number"
        reasoning = [
            f"Locate the top panel showing {metric_name} ({unit}) for {company_code}.",
            f"Find period '{target_p}' on the horizontal axis and the '{target_s}' bar series.",
            f"Read the bar value label for {target_s} in {target_p}: {ans_val} {unit}.",
        ]
        referenced = [company_code, target_s, target_p]

    elif q_type == "period_delta":
        target_s = rng.choice(series_names)
        p1_idx, p2_idx = sorted(rng.sample(range(n_periods), 2))
        v1 = series_data[target_s][p1_idx]
        v2 = series_data[target_s][p2_idx]
        delta = v2 - v1
        question = (
            f"For {target_s} in the top {metric_name} chart ({company_code}), what is the "
            f"change ({periods[p2_idx]} minus {periods[p1_idx]}) in {unit}?"
        )
        answer = str(delta)
        answer_type = "number"
        reasoning = [
            f"Locate {target_s} in period {periods[p1_idx]}: {v1} {unit}.",
            f"Locate {target_s} in period {periods[p2_idx]}: {v2} {unit}.",
            f"Compute delta = {v2} - {v1} = {delta} {unit}.",
        ]
        referenced = [company_code, target_s, periods[p1_idx], periods[p2_idx]]

    elif q_type == "yoy_delta":
        target_s = rng.choice(series_names)
        p_first, p_last = 0, n_periods - 1
        v_first = series_data[target_s][p_first]
        v_last = series_data[target_s][p_last]
        delta = v_last - v_first
        question = (
            f"For {target_s} ({company_code}), what is the net change in {metric_name} "
            f"from {periods[p_first]} to {periods[p_last]} ({periods[p_last]} minus {periods[p_first]}) in {unit}?"
        )
        answer = str(delta)
        answer_type = "number"
        reasoning = [
            f"Read {target_s} at start period {periods[p_first]}: {v_first}.",
            f"Read {target_s} at end period {periods[p_last]}: {v_last}.",
            f"Subtract start from end: {v_last} - {v_first} = {delta}.",
        ]
        referenced = [company_code, target_s, periods[p_first], periods[p_last]]

    elif q_type == "max_gap_period":
        s_a, s_b = series_names[0], series_names[-1]
        gaps = [abs(series_data[s_a][i] - series_data[s_b][i]) for i in range(n_periods)]
        max_gap = max(gaps)
        # Ensure unique max gap by nudging if tied
        if gaps.count(max_gap) > 1:
            best_i = gaps.index(max_gap)
            if series_data[s_a][best_i] >= series_data[s_b][best_i]:
                series_data[s_a][best_i] += 5
            else:
                series_data[s_b][best_i] += 5
            gaps = [abs(series_data[s_a][i] - series_data[s_b][i]) for i in range(n_periods)]
            max_gap = max(gaps)
        best_idx = gaps.index(max_gap)
        best_period = periods[best_idx]
        question = (
            f"In the top {metric_name} chart ({company_code}), which period has the largest "
            f"absolute gap between {s_a} and {s_b}?"
        )
        answer = best_period
        answer_type = "string"
        reasoning = [
            f"Compare |{s_a} - {s_b}| across all periods:",
            *[
                f"  {periods[i]}: |{series_data[s_a][i]} - {series_data[s_b][i]}| = {gaps[i]}"
                for i in range(n_periods)
            ],
            f"Maximum gap is {max_gap} in period {best_period}.",
        ]
        referenced = [company_code, s_a, s_b, best_period]

    elif q_type == "threshold_count":
        target_s = rng.choice(series_names)
        count_above = sum(1 for v in series_data[target_s] if v > threshold_val)
        matching_periods = [periods[i] for i, v in enumerate(series_data[target_s]) if v > threshold_val]
        question = (
            f"In the top {metric_name} chart ({company_code}), how many periods have "
            f"{target_s} strictly greater than the dashed {threshold_label} line ({threshold_val} {unit})?"
        )
        answer = str(count_above)
        answer_type = "number"
        reasoning = [
            f"The dashed {threshold_label} threshold is at {threshold_val} {unit}.",
            f"Check {target_s} values: {list(zip(periods, series_data[target_s]))}.",
            f"Periods strictly above {threshold_val}: {matching_periods} -> count = {count_above}.",
        ]
        referenced = [company_code, target_s, threshold_label]

    else:  # max_gap_delta
        # Difference between largest period spread (max-min across series) and smallest period spread
        spreads = [
            max(series_data[s][i] for s in series_names) - min(series_data[s][i] for s in series_names)
            for i in range(n_periods)
        ]
        max_spread = max(spreads)
        min_spread = min(spreads)
        ans = max_spread - min_spread
        max_p = periods[spreads.index(max_spread)]
        min_p = periods[spreads.index(min_spread)]
        question = (
            f"In the top {metric_name} chart ({company_code}), compute the difference between "
            f"the largest single-period spread (max minus min bar across the {n_series} series) and the "
            f"smallest single-period spread across all periods."
        )
        answer = str(ans)
        answer_type = "number"
        reasoning = [
            f"Compute max - min across the {n_series} bar series for each period:",
            *[f"  {periods[i]}: spread = {spreads[i]}" for i in range(n_periods)],
            f"Largest spread is {max_spread} ({max_p}); smallest spread is {min_spread} ({min_p}).",
            f"Difference = {max_spread} - {min_spread} = {ans}.",
        ]
        referenced = [company_code, *series_names, max_p, min_p]

    # Render crisp multi-panel chart using Agg
    dpi = 150
    if dense_mode:
        width_in = (11.4 if layout_attempt == 0 else 13.6 + (layout_attempt - 1) * 1.1)
        height_in = 7.8 + layout_attempt * 0.5
    else:
        width_in = 12.0 + layout_attempt * 0.8
        height_in = 7.6 + layout_attempt * 0.4
    img_w = int(round(width_in * dpi))
    img_h = int(round(height_in * dpi))

    plt.style.use("dark_background")
    fig, (ax_main, ax_sub) = plt.subplots(
        2,
        1,
        figsize=(width_in, height_in),
        dpi=dpi,
        gridspec_kw={"height_ratios": [2.7, 1.0], "hspace": 0.34},
    )
    fig.patch.set_facecolor("#0b1120")
    ax_main.set_facecolor("#111827")
    ax_sub.set_facecolor("#111827")
    fig.subplots_adjust(left=0.075, right=0.955, top=0.83, bottom=0.085)

    # Colorblind-safe vibrant palette
    palette = ["#38bdf8", "#34d399", "#f472b6", "#a78bfa"]
    if dense_mode:
        group_spacing = 1.25 if layout_attempt == 0 else 1.65 + (layout_attempt - 1) * 0.25
    else:
        group_spacing = 1.45 + layout_attempt * 0.18
    x = np.arange(n_periods) * group_spacing
    bar_w = 0.25 if n_series == 4 else (0.32 if n_series == 3 else 0.42)

    artists_to_track: list[tuple[str, object, str, bool]] = []

    y_max_val = max(
        max(max(series_data[s]) for s in series_names),
        max(trend_vals),
        threshold_val,
    )
    ax_main.set_ylim(0, y_max_val * (1.28 if dense_mode else 1.24))
    ax_main.set_xlim(x[0] - 0.8, x[-1] + 0.8)

    offsets = (np.arange(n_series) - (n_series - 1) / 2.0) * (bar_w + 0.03)
    for s_idx, s_name in enumerate(series_names):
        vals = series_data[s_name]
        bars = ax_main.bar(
            x + offsets[s_idx],
            vals,
            width=bar_w,
            color=palette[s_idx],
            edgecolor="#0f172a",
            linewidth=0.8,
            label=s_name,
            zorder=3,
        )
        for p_idx, rect in enumerate(bars):
            val = vals[p_idx]
            # Stagger vertical padding subtly across bars to avoid horizontal touch on dense charts
            if dense_mode and layout_attempt > 0:
                stagger = (s_idx % 2) * (y_max_val * 0.045)
            elif n_periods >= 8 and not dense_mode:
                stagger = (s_idx % 2) * (y_max_val * 0.025)
            else:
                stagger = 0.0
            lbl_y = val + y_max_val * 0.015 + stagger
            txt = ax_main.text(
                rect.get_x() + rect.get_width() / 2.0,
                lbl_y,
                str(val),
                ha="center",
                va="bottom",
                fontsize=7.2 if (dense_mode and n_series >= 4) else (8.0 if n_periods >= 8 else 9.0),
                fontweight="bold",
                color="#f8fafc",
                zorder=5,
            )
            artists_to_track.append((f"bar_{s_name}_{periods[p_idx]}", txt, "text", True))

    # Trend line (Composite Index)
    ax_main.plot(
        x,
        trend_vals,
        color="#f59e0b",
        marker="o",
        markersize=5.5,
        linewidth=2.0,
        linestyle="-",
        label="Composite Trend",
        zorder=4,
    )

    # Threshold dashed line
    ax_main.axhline(
        threshold_val,
        color="#fb7185",
        linestyle="--",
        linewidth=1.6,
        label=f"{threshold_label} ({threshold_val})",
        zorder=2,
    )

    ax_main.set_xticks(x)
    ax_main.set_xticklabels(periods, fontsize=10, color="#e2e8f0", fontweight="bold")
    ylabel_main = ax_main.set_ylabel(f"{metric_name} ({unit})", fontsize=10.5, color="#cbd5e1")
    artists_to_track.append(("ylabel_main", ylabel_main, "text", True))

    ax_main.grid(axis="y", color="#1e293b", linestyle="-", linewidth=0.8, zorder=0)
    for spine in ("top", "right"):
        ax_main.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax_main.spines[spine].set_color("#334155")

    legend = ax_main.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=min(5, n_series + 2),
        frameon=True,
        facecolor="#1e293b",
        edgecolor="#334155",
        fontsize=9.2,
    )
    artists_to_track.append(("legend_main", legend, "legend", True))

    title_str = f"{company_code} — {metric_name} & Telemetry Overview"
    sup_title = fig.suptitle(
        title_str,
        x=0.5,
        y=0.965,
        fontsize=14,
        fontweight="bold",
        color="#f8fafc",
    )
    artists_to_track.append(("title", sup_title, "title", True))

    # Bottom distractor / auxiliary telemetry panel
    ax_sub.fill_between(x, distractor_vals, color="#6366f1", alpha=0.25, zorder=2)
    ax_sub.plot(
        x,
        distractor_vals,
        color="#818cf8",
        marker="s",
        markersize=4.5,
        linewidth=1.8,
        label=distractor_name,
        zorder=3,
    )
    ax_sub.set_ylim(0, max(distractor_vals) * 1.32)
    ax_sub.set_xlim(x[0] - 0.8, x[-1] + 0.8)
    ax_sub.set_xticks(x)
    ax_sub.set_xticklabels(periods, fontsize=9.5, color="#94a3b8")
    ylabel_sub = ax_sub.set_ylabel(distractor_unit, fontsize=9.5, color="#94a3b8")
    sub_title = ax_sub.set_title(
        f"Auxiliary Telemetry (Distractor): {distractor_name}",
        fontsize=10,
        color="#94a3b8",
        loc="left",
        pad=6,
    )
    artists_to_track.append(("ylabel_sub", ylabel_sub, "text", True))
    artists_to_track.append(("sub_title", sub_title, "text", True))
    ax_sub.grid(axis="y", color="#1e293b", linestyle="-", linewidth=0.7, zorder=0)
    for spine in ("top", "right"):
        ax_sub.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax_sub.spines[spine].set_color("#334155")

    bboxes = extract_mpl_text_bboxes(fig, artists_to_track, img_w, img_h)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    image = Image.open(buf).convert("RGB")

    entities = [company_code, *series_names, *periods, threshold_label]
    gt = GroundTruth(
        task_id=task_id,
        family=VisualFamily.financial_chart,
        difficulty=difficulty,
        seed=seed,
        layout_attempt=layout_attempt,
        title=title_str,
        image_width=image.width,
        image_height=image.height,
        entities=entities,
        data={
            "company_code": company_code,
            "metric_name": metric_name,
            "unit": unit,
            "periods": periods,
            "series": series_data,
            "trend": trend_vals,
            "threshold_label": threshold_label,
            "threshold_value": threshold_val,
            "distractor_name": distractor_name,
            "distractor_unit": distractor_unit,
            "distractor_values": distractor_vals,
        },
        bounding_boxes=bboxes,
    )
    qa = QAPair(
        task_id=task_id,
        family=VisualFamily.financial_chart,
        difficulty=difficulty,
        question_type=q_type,
        question=question,
        answer=answer,
        answer_type=answer_type,
        unit=unit if answer_type == "number" and q_type != "threshold_count" else "",
        tolerance=0.0,
        reasoning_steps=reasoning,
        referenced_entities=referenced,
    )
    return gt, qa, image
