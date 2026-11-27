"""Deterministic Directed Acyclic Topology Graph Generator."""

from __future__ import annotations

import io
import random
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import networkx as nx
from PIL import Image

from factory.generators.utils import extract_mpl_text_bboxes
from factory.schemas import Difficulty, GroundTruth, QAPair, VisualFamily

NODE_NAMES_BY_LAYER = [
    ["INGRESS"],
    ["API-GW", "EDGE-LB", "WAF-1", "CDN-POP"],
    ["AUTH-SVC", "CACHE-R", "RATE-LIM", "ROUTER-A"],
    ["BILL-SVC", "CORE-DB", "ML-INF", "EVENT-BUS"],
    ["AUDIT-LOG", "ARCHIVE-S", "NOTIFY-Q", "TRACE-IO"],
    ["EGRESS"],
]

STATUS_COLORS = {
    "HEALTHY": ("#064e3b", "#10b981", "#a7f3d0"),
    "DEGRADED": ("#451a03", "#f59e0b", "#fde68a"),
    "FAILED": ("#450a0a", "#ef4444", "#fecaca"),
}


def generate_topology_graph(
    seed: int,
    difficulty: Difficulty,
    task_id: str,
    layout_attempt: int = 0,
    dense_mode: bool = False,
) -> tuple[GroundTruth, QAPair, Image.Image]:
    """Generate a deterministic microservice / circuit DAG with exact Q&A math."""
    rng = random.Random(seed)

    if dense_mode:
        if difficulty == Difficulty.easy:
            layer_sizes = [1, 2, 3, 2, 1]
        elif difficulty == Difficulty.medium:
            layer_sizes = [1, 3, 3, 3, 2, 1]
        else:
            layer_sizes = [1, 3, 4, 4, 3, 1]
    else:
        if difficulty == Difficulty.easy:
            layer_sizes = [1, 2, 2, 1]
        elif difficulty == Difficulty.medium:
            layer_sizes = [1, 2, 3, 2, 1]
        else:
            layer_sizes = [1, 3, 3, 3, 1]

    G = nx.DiGraph()
    layers: list[list[str]] = []

    # Build layered DAG
    for l_idx, count in enumerate(layer_sizes):
        if l_idx == 0:
            names = ["INGRESS"]
        elif l_idx == len(layer_sizes) - 1:
            names = ["EGRESS"]
        else:
            pool = NODE_NAMES_BY_LAYER[min(l_idx, len(NODE_NAMES_BY_LAYER) - 2)]
            chosen = rng.sample(pool, count) if count <= len(pool) else [f"SVC-{l_idx}{i}" for i in range(count)]
            names = chosen
        layers.append(names)

    # Guarantee at least one all-non-FAILED backbone path from INGRESS to EGRESS
    backbone = [rng.choice(layer) for layer in layers]

    node_meta: dict[str, dict] = {}
    for l_idx, layer_nodes in enumerate(layers):
        for r_idx, nid in enumerate(layer_nodes):
            if nid in backbone:
                status = "HEALTHY" if (nid in ("INGRESS", "EGRESS") or rng.random() < 0.7) else "DEGRADED"
            else:
                roll = rng.random()
                if roll < 0.55:
                    status = "HEALTHY"
                elif roll < 0.80:
                    status = "DEGRADED"
                else:
                    status = "FAILED"
            latency = rng.randint(4, 38) if status == "HEALTHY" else rng.randint(42, 95)
            rps = rng.randint(120, 950)
            node_meta[nid] = {
                "id": nid,
                "layer": l_idx,
                "row": r_idx,
                "status": status,
                "latency_ms": latency,
                "throughput_rps": rps,
            }
            G.add_node(nid, **node_meta[nid])

    # Add backbone edges first
    edges_list: list[tuple[str, str, int]] = []
    edge_set: set[tuple[str, str]] = set()
    for i in range(len(backbone) - 1):
        u, v = backbone[i], backbone[i + 1]
        w = rng.randint(2, 18)
        G.add_edge(u, v, weight_ms=w)
        edge_set.add((u, v))
        edges_list.append((u, v, w))

    # Connect every node in layer i to at least one in layer i+1, and ensure every node in i+1 has incoming
    for l_idx in range(len(layers) - 1):
        curr_l = layers[l_idx]
        next_l = layers[l_idx + 1]
        for u in curr_l:
            if G.out_degree(u) == 0:
                v = rng.choice(next_l)
                if (u, v) not in edge_set:
                    w = rng.randint(2, 22)
                    G.add_edge(u, v, weight_ms=w)
                    edge_set.add((u, v))
                    edges_list.append((u, v, w))
            # Optional extra forward edge for diamond topologies
            if len(next_l) > 1 and rng.random() < 0.45:
                v2 = rng.choice(next_l)
                if (u, v2) not in edge_set:
                    w = rng.randint(2, 22)
                    G.add_edge(u, v2, weight_ms=w)
                    edge_set.add((u, v2))
                    edges_list.append((u, v2, w))
        for v in next_l:
            if G.in_degree(v) == 0:
                u = rng.choice(curr_l)
                if (u, v) not in edge_set:
                    w = rng.randint(2, 22)
                    G.add_edge(u, v, weight_ms=w)
                    edge_set.add((u, v))
                    edges_list.append((u, v, w))

    # Helper for total latency along a path (sum of node latencies + edge weights)
    def path_total_latency(path: list[str]) -> int:
        node_sum = sum(node_meta[n]["latency_ms"] for n in path)
        edge_sum = sum(G[path[i]][path[i + 1]]["weight_ms"] for i in range(len(path) - 1))
        return int(node_sum + edge_sum)

    # Choose question type by difficulty
    if difficulty == Difficulty.easy:
        q_type = rng.choice(["bottleneck_node", "direct_hop_latency"])
    elif difficulty == Difficulty.medium:
        q_type = rng.choice(["max_path_latency", "downstream_count"])
    else:
        q_type = rng.choice(["min_healthy_path", "failure_disconnect_count"])

    if q_type == "bottleneck_node":
        # Ensure unique max latency node
        max_lat = max(m["latency_ms"] for m in node_meta.values())
        top_nodes = [nid for nid, m in node_meta.items() if m["latency_ms"] == max_lat]
        if len(top_nodes) > 1:
            node_meta[top_nodes[0]]["latency_ms"] += 7
            G.nodes[top_nodes[0]]["latency_ms"] = node_meta[top_nodes[0]]["latency_ms"]
            max_lat = node_meta[top_nodes[0]]["latency_ms"]
        bottleneck = [nid for nid, m in node_meta.items() if m["latency_ms"] == max_lat][0]
        question = (
            "In this microservice topology DAG, which single node has the highest "
            "individual processing latency (ms)?"
        )
        answer = bottleneck
        answer_type = "string"
        reasoning = [
            "Inspect the latency (ms) reported inside every node card:",
            *[f"  {nid}: {m['latency_ms']}ms ({m['status']})" for nid, m in node_meta.items()],
            f"The highest individual node latency is {max_lat}ms at node {bottleneck}.",
        ]
        referenced = list(node_meta.keys())

    elif q_type == "direct_hop_latency":
        u, v, w = rng.choice(edges_list)
        total = node_meta[u]["latency_ms"] + w + node_meta[v]["latency_ms"]
        question = (
            f"What is the total combined latency (in ms) for the single direct hop "
            f"from {u} to {v} (sum of {u} latency + edge weight + {v} latency)?"
        )
        answer = str(total)
        answer_type = "number"
        reasoning = [
            f"Node {u} latency = {node_meta[u]['latency_ms']} ms.",
            f"Directed edge {u} -> {v} weight = {w} ms.",
            f"Node {v} latency = {node_meta[v]['latency_ms']} ms.",
            f"Total = {node_meta[u]['latency_ms']} + {w} + {node_meta[v]['latency_ms']} = {total} ms.",
        ]
        referenced = [u, v]

    elif q_type == "max_path_latency":
        all_paths = list(nx.all_simple_paths(G, "INGRESS", "EGRESS"))
        scored = [(path_total_latency(p), p) for p in all_paths]
        scored.sort(key=lambda x: x[0], reverse=True)
        best_lat, best_path = scored[0]
        question = (
            "Considering all directed paths from INGRESS to EGRESS (regardless of node status), "
            "what is the MAXIMUM total path latency in ms (sum of all node latencies plus all edge weights along the path)?"
        )
        answer = str(best_lat)
        answer_type = "number"
        reasoning = [
            f"Enumerate directed paths from INGRESS to EGRESS ({len(all_paths)} total).",
            f"Highest-latency path: {' -> '.join(best_path)}.",
            f"Node latencies: {[node_meta[n]['latency_ms'] for n in best_path]}.",
            f"Edge weights: {[G[best_path[i]][best_path[i+1]]['weight_ms'] for i in range(len(best_path)-1)]}.",
            f"Total maximum latency = {best_lat} ms.",
        ]
        referenced = ["INGRESS", "EGRESS", *best_path]

    elif q_type == "downstream_count":
        # Pick an intermediate node (layers 1..len-2)
        mid_nodes = [nid for l in layers[1:-1] for nid in l]
        target = rng.choice(mid_nodes)
        desc = sorted(nx.descendants(G, target))
        question = (
            f"How many distinct downstream nodes are reachable from node {target} via "
            f"directed edges (excluding {target} itself)?"
        )
        answer = str(len(desc))
        answer_type = "number"
        reasoning = [
            f"Start traversal at node {target} and follow all outgoing directed edges.",
            f"Reachable downstream nodes: {desc}.",
            f"Count = {len(desc)}.",
        ]
        referenced = [target, *desc]

    elif q_type == "min_healthy_path":
        # Exclude FAILED nodes (allow HEALTHY and DEGRADED)
        valid_nodes = [nid for nid, m in node_meta.items() if m["status"] != "FAILED"]
        sub_G = G.subgraph(valid_nodes)
        valid_paths = list(nx.all_simple_paths(sub_G, "INGRESS", "EGRESS"))
        scored = [(path_total_latency(p), p) for p in valid_paths]
        scored.sort(key=lambda x: x[0])
        best_lat, best_path = scored[0]
        question = (
            "Excluding any nodes marked FAILED, what is the MINIMUM total end-to-end latency in ms "
            "from INGRESS to EGRESS (sum of node latencies and edge weights along the valid path)?"
        )
        answer = str(best_lat)
        answer_type = "number"
        reasoning = [
            f"Filter out FAILED nodes: {[nid for nid, m in node_meta.items() if m['status'] == 'FAILED']}.",
            f"Valid paths from INGRESS to EGRESS: {len(valid_paths)}.",
            f"Minimum-latency valid path: {' -> '.join(best_path)}.",
            f"Total latency = {best_lat} ms.",
        ]
        referenced = ["INGRESS", "EGRESS", *best_path]

    else:  # failure_disconnect_count
        mid_nodes = [nid for l in layers[1:-1] for nid in l]
        target = rng.choice(mid_nodes)
        rem_nodes = [n for n in G.nodes if n != target]
        sub_G = G.subgraph(rem_nodes)
        reachable = nx.descendants(sub_G, "INGRESS") | {"INGRESS"}
        disconnected = sorted([n for n in rem_nodes if n not in reachable])
        question = (
            f"If node {target} fails completely and cannot forward any traffic, how many "
            f"other nodes in the topology become completely unreachable from INGRESS (excluding {target} itself)?"
        )
        answer = str(len(disconnected))
        answer_type = "number"
        reasoning = [
            f"Remove node {target} and all its incident edges from the graph.",
            f"Run reachability from INGRESS; reachable nodes = {sorted(reachable)}.",
            f"Remaining nodes disconnected from INGRESS (excluding {target}): {disconnected}.",
            f"Disconnected count = {len(disconnected)}.",
        ]
        referenced = ["INGRESS", target, *disconnected]

    # Render topology graph cleanly using matplotlib + networkx positions
    dpi = 150
    if dense_mode:
        width_in = 12.8 + layout_attempt * 1.1
        height_in = 8.4 + layout_attempt * 0.8
    else:
        width_in = 11.6 + layout_attempt * 0.8
        height_in = 7.4 + layout_attempt * 0.5
    img_w = int(round(width_in * dpi))
    img_h = int(round(height_in * dpi))

    fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=dpi)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0f172a")
    fig.subplots_adjust(left=0.03, right=0.97, top=0.86, bottom=0.06)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    n_layers = len(layers)
    pos: dict[str, tuple[float, float]] = {}
    x_margin = 0.055 if n_layers >= 6 else 0.08
    for l_idx, layer_nodes in enumerate(layers):
        x = x_margin + ((1.0 - 2.0 * x_margin) * l_idx / max(1, n_layers - 1))
        m = len(layer_nodes)
        for r_idx, nid in enumerate(layer_nodes):
            if m == 1:
                y = 0.50
            else:
                jitter = (0.015 * ((r_idx % 2) * 2 - 1)) if layout_attempt > 0 else 0.0
                span = 0.74 if max(layer_sizes) >= 4 else 0.62
                y_start = (1.0 - span) / 2.0
                y = y_start + (span * (m - 1 - r_idx) / (m - 1)) + jitter
            pos[nid] = (x, y)

    card_w = 0.088 if n_layers >= 6 else (0.135 if n_layers <= 4 else 0.122)
    card_h = 0.106 if max(layer_sizes) >= 4 else (0.145 if max(layer_sizes) <= 2 else 0.128)
    node_pad = 0.006 if n_layers >= 6 else 0.008

    artists_to_track: list[tuple[str, object, str, bool]] = []

    # Pre-register node card rectangles in axes coordinates (including FancyBboxPatch pad)
    occupied_rects: list[tuple[float, float, float, float]] = [
        (
            cx - card_w / 2.0 - node_pad - 0.004,
            cy - card_h / 2.0 - node_pad - 0.004,
            cx + card_w / 2.0 + node_pad + 0.004,
            cy + card_h / 2.0 + node_pad + 0.004,
        )
        for cx, cy in pos.values()
    ]

    def _rect_overlap_area(rx0: float, ry0: float, rx1: float, ry1: float) -> float:
        if rx0 < 0.015 or ry0 < 0.025 or rx1 > 0.985 or ry1 > 0.96:
            return 1e6
        total = 0.0
        for ox0, oy0, ox1, oy1 in occupied_rects:
            ix0 = max(rx0, ox0)
            iy0 = max(ry0, oy0)
            ix1 = min(rx1, ox1)
            iy1 = min(ry1, oy1)
            if ix1 > ix0 and iy1 > iy0:
                total += (ix1 - ix0) * (iy1 - iy0)
        return total

    lbl_half_w = 0.023 if n_layers >= 6 else 0.029
    lbl_half_h = 0.020 if n_layers >= 6 else 0.023

    # Draw edges first with slight curvature and collision-free offset labels
    for e_idx, (u, v, w) in enumerate(edges_list):
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        start = (x1 + card_w / 2.0 + node_pad, y1)
        end = (x2 - card_w / 2.0 - node_pad, y2)
        rad = 0.08 if (e_idx % 2 == 0 and abs(y2 - y1) > 0.05) else -0.06
        if abs(y2 - y1) < 0.02:
            rad = 0.0

        arrow = patches.FancyArrowPatch(
            start,
            end,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6.5,head_width=4.0",
            color="#64748b",
            linewidth=1.8,
            zorder=2,
        )
        ax.add_patch(arrow)

        dx = end[0] - start[0]
        dy = end[1] - start[1]
        base_t = 0.42 + ((e_idx + layout_attempt) % 3) * 0.08
        t_candidates = [base_t, 0.50, 0.38, 0.62, 0.30, 0.70, 0.22, 0.78]
        y_offsets = (
            [0.012, -0.014, 0.036, -0.036, 0.064, -0.064, 0.095, -0.095]
            if e_idx % 2 == 0
            else [-0.014, 0.012, -0.036, 0.036, -0.064, 0.064, -0.095, 0.095]
        )
        x_offsets = [0.0, -0.012, 0.012]

        chosen_lx, chosen_ly = start[0] + 0.5 * dx, start[1] + 0.5 * dy
        best_area = float("inf")
        placed = False
        for t_frac in t_candidates:
            bulge = rad * 0.45 * (1.0 - 4.0 * (t_frac - 0.5) ** 2)
            bx = start[0] + t_frac * dx - dy * bulge
            by = start[1] + t_frac * dy + dx * bulge
            for x_off in x_offsets:
                for y_off in y_offsets:
                    cand_x, cand_y = bx + x_off, by + y_off
                    area = _rect_overlap_area(
                        cand_x - lbl_half_w, cand_y - lbl_half_h, cand_x + lbl_half_w, cand_y + lbl_half_h
                    )
                    if area < best_area:
                        best_area = area
                        chosen_lx, chosen_ly = cand_x, cand_y
                    if area == 0.0:
                        placed = True
                        break
                if placed:
                    break
            if placed:
                break

        occupied_rects.append(
            (chosen_lx - lbl_half_w, chosen_ly - lbl_half_h, chosen_lx + lbl_half_w, chosen_ly + lbl_half_h)
        )

        elbl = ax.text(
            chosen_lx,
            chosen_ly,
            f"{w}ms",
            ha="center",
            va="center",
            fontsize=7.0 if n_layers >= 6 else 8.0,
            fontweight="bold",
            color="#e2e8f0",
            bbox=dict(
                boxstyle=f"round,pad={0.16 if n_layers >= 6 else 0.22}",
                facecolor="#1e293b",
                edgecolor="#475569",
                linewidth=0.8,
            ),
            zorder=4,
        )
        artists_to_track.append((f"edge_{u}_{v}", elbl, "edge_label", True))

    # Draw node cards
    for nid, meta in node_meta.items():
        cx, cy = pos[nid]
        bg_col, border_col, txt_col = STATUS_COLORS[meta["status"]]
        box = patches.FancyBboxPatch(
            (cx - card_w / 2.0, cy - card_h / 2.0),
            card_w,
            card_h,
            boxstyle=f"round,pad={node_pad},rounding_size=0.015",
            facecolor=bg_col,
            edgecolor=border_col,
            linewidth=2.2,
            zorder=5,
        )
        ax.add_patch(box)
        artists_to_track.append((f"node_box_{nid}", box, "node", True))

        # Node internal text (check_overlap=False against its own node_box, we check node_boxes & edge_labels)
        t_id = ax.text(
            cx,
            cy + card_h * 0.24,
            nid,
            ha="center",
            va="center",
            fontsize=8.4 if n_layers >= 6 else 9.5,
            fontweight="bold",
            color="#f8fafc",
            zorder=6,
        )
        t_status = ax.text(
            cx,
            cy - card_h * 0.02,
            meta["status"],
            ha="center",
            va="center",
            fontsize=7.0 if n_layers >= 6 else 7.8,
            fontweight="bold",
            color=txt_col,
            zorder=6,
        )
        t_metrics = ax.text(
            cx,
            cy - card_h * 0.28,
            f"{meta['latency_ms']}ms | {meta['throughput_rps']} rps",
            ha="center",
            va="center",
            fontsize=6.8 if n_layers >= 6 else 7.6,
            color="#cbd5e1",
            zorder=6,
        )
        artists_to_track.append((f"node_title_{nid}", t_id, "node_text", False))
        artists_to_track.append((f"node_status_{nid}", t_status, "node_text", False))
        artists_to_track.append((f"node_metric_{nid}", t_metrics, "node_text", False))

    title_str = f"System Architecture DAG — {task_id.upper()}"
    sup = fig.suptitle(
        title_str,
        x=0.5,
        y=0.955,
        fontsize=14,
        fontweight="bold",
        color="#f8fafc",
    )
    artists_to_track.append(("title", sup, "title", True))

    legend_handles = [
        patches.Patch(facecolor="#064e3b", edgecolor="#10b981", linewidth=1.8, label="HEALTHY Node"),
        patches.Patch(facecolor="#451a03", edgecolor="#f59e0b", linewidth=1.8, label="DEGRADED Node"),
        patches.Patch(facecolor="#450a0a", edgecolor="#ef4444", linewidth=1.8, label="FAILED Node"),
        patches.Patch(facecolor="#1e293b", edgecolor="#475569", linewidth=1.0, label="Edge Weight (ms)"),
    ]
    leg = ax.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=True,
        facecolor="#1e293b",
        edgecolor="#334155",
        fontsize=9.0,
    )
    artists_to_track.append(("legend", leg, "legend", True))

    bboxes = extract_mpl_text_bboxes(fig, artists_to_track, img_w, img_h)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    image = Image.open(buf).convert("RGB")

    gt = GroundTruth(
        task_id=task_id,
        family=VisualFamily.topology_graph,
        difficulty=difficulty,
        seed=seed,
        layout_attempt=layout_attempt,
        title=title_str,
        image_width=image.width,
        image_height=image.height,
        entities=list(node_meta.keys()),
        data={
            "nodes": node_meta,
            "edges": [{"from": u, "to": v, "weight_ms": w} for u, v, w in edges_list],
            "layers": layers,
        },
        bounding_boxes=bboxes,
    )
    qa = QAPair(
        task_id=task_id,
        family=VisualFamily.topology_graph,
        difficulty=difficulty,
        question_type=q_type,
        question=question,
        answer=answer,
        answer_type=answer_type,
        unit="ms" if q_type in ("direct_hop_latency", "max_path_latency", "min_healthy_path") else "",
        tolerance=0.0,
        reasoning_steps=reasoning,
        referenced_entities=referenced,
    )
    return gt, qa, image
