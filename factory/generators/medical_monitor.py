"""Deterministic ICU Medical Vital-Signs Monitor Generator (matplotlib)."""

from __future__ import annotations

import io
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from factory.generators.utils import extract_mpl_text_bboxes
from factory.schemas import Difficulty, GroundTruth, QAPair, VisualFamily


def generate_medical_monitor(
    seed: int,
    difficulty: Difficulty,
    task_id: str,
    layout_attempt: int = 0,
    dense_mode: bool = False,
) -> tuple[GroundTruth, QAPair, Image.Image]:
    """Generate a deterministic clinical ICU telemetry monitor with ECG peaks & vital readouts."""
    rng = random.Random(seed)

    n_peaks = 9 if dense_mode else (6 if difficulty == Difficulty.easy else (7 if difficulty == Difficulty.medium else 8))
    thresh_mv = rng.choice([1.40, 1.60, 1.80])

    # Generate distinct peak heights strictly away from threshold (>= 0.20 mV margin)
    peak_vals: list[float] = []
    for _ in range(n_peaks):
        above = rng.random() < 0.55
        if above:
            val = round(thresh_mv + rng.uniform(0.25, 1.15), 2)
        else:
            val = round(thresh_mv - rng.uniform(0.25, 0.75), 2)
        peak_vals.append(max(0.45, min(2.95, val)))
    if not any(v > thresh_mv for v in peak_vals):
        peak_vals[0] = round(thresh_mv + 0.55, 2)

    # Vital signs with exact one alarm violation in Hard mode
    hr_val = rng.randint(68, 94)
    spo2_val = rng.randint(95, 99)
    sys_val = rng.randint(112, 132)
    dia_val = rng.randint(68, 84)
    temp_val = round(rng.uniform(36.5, 37.5), 1)

    alarm_target = rng.choice(["HR", "SpO2", "BP", "TEMP"])
    if difficulty == Difficulty.hard:
        if alarm_target == "HR":
            hr_val = rng.randint(114, 134)  # > 105
        elif alarm_target == "SpO2":
            spo2_val = rng.randint(84, 89)  # < 92
        elif alarm_target == "BP":
            sys_val = rng.randint(152, 174)  # > 140
        else:
            temp_val = round(rng.uniform(38.5, 39.6), 1)  # > 38.0
    else:
        alarm_target = "NONE"

    vitals = [
        {"metric": "HR", "value": f"{hr_val}", "unit": "BPM", "rule": "Alarm > 105", "alarm": hr_val > 105, "color": "#22c55e"},
        {"metric": "SpO2", "value": f"{spo2_val}", "unit": "%", "rule": "Alarm < 92", "alarm": spo2_val < 92, "color": "#38bdf8"},
        {"metric": "BP", "value": f"{sys_val}/{dia_val}", "unit": "mmHg", "rule": "SYS Alarm > 140", "alarm": sys_val > 140, "color": "#f59e0b"},
        {"metric": "TEMP", "value": f"{temp_val:.1f}", "unit": "°C", "rule": "Alarm > 38.0", "alarm": temp_val > 38.0, "color": "#c084fc"},
    ]

    dpi = 100
    width_in = 12.0 + layout_attempt * 0.6
    height_in = 7.6 + layout_attempt * 0.4
    img_w = int(round(width_in * dpi))
    img_h = int(round(height_in * dpi))

    fig = plt.figure(figsize=(width_in, height_in), dpi=dpi)
    fig.patch.set_facecolor("#050a14")

    ax = fig.add_axes([0.06, 0.11, 0.60, 0.74])
    ax.set_facecolor("#08101e")

    ax_v = fig.add_axes([0.69, 0.11, 0.28, 0.74])
    ax_v.set_facecolor("#08101e")
    ax_v.set_xlim(0, 10)
    ax_v.set_ylim(0, 10)
    ax_v.axis("off")

    title_str = f"ICU Bed Telemetry Monitor — Lead II ECG & Vitals ({task_id.upper()})"
    title_art = fig.suptitle(title_str, color="#f8fafc", fontsize=15, fontweight="bold", x=0.06, y=0.955, ha="left")
    sub_art = fig.text(0.06, 0.905, f"Peak Alarm Threshold: {thresh_mv:.2f} mV  |  Real-Time Millivolt Telemetry", color="#94a3b8", fontsize=10.5)

    # Build clean ECG curve with crisp R-peaks at x_centers
    x_centers = np.linspace(1.1, n_peaks * 1.65, n_peaks)
    xs = np.linspace(0.2, x_centers[-1] + 0.9, 600)
    ys = np.full_like(xs, 0.35)
    for cx, pv in zip(x_centers, peak_vals):
        ys += (pv - 0.35) * np.exp(-((xs - cx) / 0.13) ** 2)
        # Small S-dip & T-wave for authentic look without affecting peak
        ys -= 0.16 * np.exp(-((xs - (cx + 0.22)) / 0.09) ** 2)
        ys += 0.22 * np.exp(-((xs - (cx + 0.48)) / 0.18) ** 2)
    ys = np.clip(ys, 0.08, 3.1)

    ax.grid(True, color="#14233c", linewidth=0.8)
    ax.plot(xs, ys, color="#10b981", linewidth=2.2, zorder=3)
    ax.axhline(thresh_mv, color="#ef4444", linestyle="--", linewidth=1.8, zorder=2)

    artists_to_track: list[tuple[str, object, str, bool]] = [
        ("title", title_art, "title", True),
        ("subtitle", sub_art, "subtitle", True),
    ]

    thresh_txt = ax.text(
        xs[-1] - 0.1,
        thresh_mv + 0.08,
        f"Limit {thresh_mv:.2f}mV",
        color="#fca5a5",
        fontsize=9,
        fontweight="bold",
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#450a0a", edgecolor="#ef4444", linewidth=0.9),
    )
    artists_to_track.append(("threshold_label", thresh_txt, "text", False))

    for i, (cx, pv) in enumerate(zip(x_centers, peak_vals), start=1):
        dot_col = "#fb7185" if pv > thresh_mv else "#34d399"
        ax.scatter([cx], [pv], color=dot_col, s=55, zorder=5, edgecolors="#f8fafc", linewidths=1.0)
        p_txt = ax.text(
            cx,
            pv + 0.14,
            f"P{i}\n{pv:.2f}",
            color="#f8fafc",
            fontsize=8.5,
            fontweight="bold",
            ha="center",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#0f172a", edgecolor=dot_col, linewidth=1.0),
        )
        artists_to_track.append((f"peak_P{i}", p_txt, "text", True))

    ax.set_xlim(0.2, x_centers[-1] + 0.9)
    ax.set_ylim(0.0, 3.55)
    ax.set_ylabel("Amplitude (mV)", color="#cbd5e1", fontsize=10)
    ax.set_xlabel("ECG Beat Index (Seconds)", color="#cbd5e1", fontsize=10)
    ax.tick_params(colors="#94a3b8", labelsize=9)
    for sp in ax.spines.values():
        sp.set_color("#1e293b")

    # Right Vitals Panel Cards
    card_tops = [9.7, 7.2, 4.7, 2.2]
    for vit, top_y in zip(vitals, card_tops):
        bot_y = top_y - 2.15
        rect = patches.FancyBboxPatch(
            (0.3, bot_y),
            9.4,
            2.05,
            boxstyle="round,pad=0.15,rounding_size=0.35",
            facecolor="#0d182d",
            edgecolor=vit["color"],
            linewidth=1.8,
        )
        ax_v.add_patch(rect)
        t_m = ax_v.text(0.8, top_y - 0.45, f"{vit['metric']} ({vit['unit']})", color=vit["color"], fontsize=10.5, fontweight="bold", ha="left", va="center")
        t_v = ax_v.text(9.2, top_y - 0.85, vit["value"], color="#ffffff", fontsize=18, fontweight="bold", ha="right", va="center", family="monospace")
        t_r = ax_v.text(0.8, bot_y + 0.42, vit["rule"], color="#94a3b8", fontsize=8.8, ha="left", va="center")
        artists_to_track.extend([
            (f"vital_{vit['metric']}_lbl", t_m, "text", True),
            (f"vital_{vit['metric']}_val", t_v, "text", True),
            (f"vital_{vit['metric']}_rule", t_r, "text", True),
        ])

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    bboxes = extract_mpl_text_bboxes(fig, artists_to_track, img_w, img_h, pad=1.0)
    plt.close(fig)
    buf.seek(0)
    image = Image.open(buf).convert("RGB")

    entities = [f"P{i}" for i in range(1, n_peaks + 1)] + ["HR", "SpO2", "BP", "TEMP"]

    above_peaks = [f"P{i}" for i, pv in enumerate(peak_vals, start=1) if pv > thresh_mv]
    if difficulty == Difficulty.easy:
        qtype = "count_peaks_above"
        question = f"On the Lead II ECG waveform, how many labeled peaks (P1..P{n_peaks}) strictly exceed the {thresh_mv:.2f} mV limit line?"
        answer = str(len(above_peaks))
        answer_type = "number"
        unit = "peaks"
        steps = [
            f"Limit line = {thresh_mv:.2f} mV.",
            f"Peaks above limit: {above_peaks if above_peaks else 'None'}.",
            f"Total count = {len(above_peaks)}.",
        ]
        ref_entities = entities[:n_peaks]
    elif difficulty == Difficulty.medium:
        pulse_pressure = sys_val - dia_val
        qtype = "vital_pulse_pressure"
        question = "From the BP (mmHg) readout panel on the right, what is the Pulse Pressure (Systolic minus Diastolic)?"
        answer = str(pulse_pressure)
        answer_type = "number"
        unit = "mmHg"
        steps = [
            f"Read BP = {sys_val}/{dia_val} mmHg (Systolic={sys_val}, Diastolic={dia_val}).",
            f"Pulse Pressure = {sys_val} - {dia_val} = {pulse_pressure} mmHg.",
        ]
        ref_entities = ["BP"]
    else:
        qtype = "alarm_trigger_vital"
        question = "Exactly one vital metric (HR, SpO2, BP, or TEMP) violates its printed alarm threshold. Which metric is triggering the alarm?"
        answer = alarm_target
        answer_type = "string"
        unit = ""
        steps = [
            f"Compare vitals against printed rules: HR={hr_val} (>105), SpO2={spo2_val} (<92), BP={sys_val}/{dia_val} (SYS>140), TEMP={temp_val:.1f} (>38.0).",
            f"Violating metric = {alarm_target}.",
        ]
        ref_entities = ["HR", "SpO2", "BP", "TEMP"]

    gt = GroundTruth(
        task_id=task_id,
        family=VisualFamily.medical_monitor,
        difficulty=difficulty,
        seed=seed,
        layout_attempt=layout_attempt,
        title=title_str,
        image_width=image.width,
        image_height=image.height,
        entities=entities,
        data={
            "threshold_mv": thresh_mv,
            "peaks": [{"id": f"P{i}", "mv": pv} for i, pv in enumerate(peak_vals, start=1)],
            "vitals": vitals,
            "alarm_metric": alarm_target,
        },
        bounding_boxes=bboxes,
    )
    qa = QAPair(
        task_id=task_id,
        family=VisualFamily.medical_monitor,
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
    return gt, qa, image
