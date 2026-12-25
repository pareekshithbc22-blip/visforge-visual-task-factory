# VisForge — Technical Explanation & Engineering Report

## 1. Design Decisions & Ground-Truth-First Architecture

VisForge enforces a strict separation between **semantic state generation**, **visual rendering**, **mathematical Q&A derivation**, and **quality validation**:

1. **Seeded / Live-Timestamped World State (`ground_truth.json` first)**
   - Batch tasks use isolated `random.Random(task_seed)` instances derived deterministically from the root `seed` (`seed * 10007 + idx * 97 + 13`).
   - Tasks added through the optional stream call (`/api/batches/{batch_id}/stream-eval`) derive unique real-time seeds from current UTC millisecond timestamps (`int(time.time() * 1000) % 2_000_000_000 + len(tasks) * 7919`) so streamed visuals never repeat.
   - Stratified round-robin scheduling (`build_stratified_schedule`) across the Cartesian product `families × difficulties` guarantees balanced coverage across all 33 `(11 families × 3 difficulties)` combinations (`33` tasks = `1` per pair on startup).

2. **Programmatic Rendering Across 11 Visual Domains (Zero LLM/Diffusion Drawing)**
   - **Financial & Telemetry Charts (`financial_chart.py`)**: 150 DPI `matplotlib` multi-panel charts with grouped bars, composite trend line, quota threshold, and distractor subplot.
   - **System Topology DAGs (`topology_graph.py`)**: `networkx.DiGraph` + `matplotlib` patches with collision-free edge weight badges.
   - **Warehouse Spatial Grids (`spatial_grid.py`)**: Pixel-accurate `Pillow` multi-shape inventory grids using bundled `DejaVuSans` fonts.
   - **3D Isometric & Spatial Charts (`visual_3d.py`)**: `matplotlib` `Axes3D` (`bar3d` & `scatter3d`) with `proj3d.proj_transform` 2D-projected collision-free pill labels.
   - **Electronic Circuit Schematics (`circuit_schematic.py`)**: DC parallel/series resistor networks, visible `OPEN`/`CLOSED` switches (`S1..Sn`), and LED states (`Pillow`).
   - **ICU Medical Telemetry Monitor (`medical_monitor.py`)**: Clinical dark-grid ECG waveforms with labeled peaks (`P1..Pn`) + `HR`/`SpO2`/`BP`/`TEMP` alarm cards (`matplotlib`).
   - **Architectural Blueprints (`blueprint_cad.py`)**: Multi-room meter floorplans with door swing arcs, `N/S/E/W` compass rose, and safety sensors (`Pillow`).
   - **Commercial Invoices (`invoice_doc.py`)**: Multi-column vendor line-item ledger with status stamps (`PAID`/`DUE`/`OVERDUE`), category subtotals, tax %, and discounts (`Pillow`).
   - **Top-Down Traffic Intersections (`traffic_scene.py`)**: Signalized 4-way intersection (`RED`/`GREEN`/`YELLOW`) with speed limit sign and labeled vehicles (`Pillow`).
   - **Retail Shelf Displays (`retail_shelf.py`)**: Multi-tier supermarket shelves with shaded product packages, `% OFF` stickers, and `OUT OF STOCK` gaps (`Pillow`).
   - **Engineering Kanban Boards (`kanban_board.py`)**: 4-column Agile board (`Backlog`–`Done`) with `P0`–`P3` priorities, assignees, story points, and `BLOCKED`/`OVERDUE` tags (`Pillow`).

3. **Mathematically Computed, Unambiguous Q&A (`qa.json`)**
   - Answers and `reasoning_steps` are computed directly over `ground_truth` (`networkx.all_simple_paths`, `nx.descendants`, conditional spatial filtering, 3D slice sums, and signed coordinate deltas with explicit subtraction order such as `highest-Z '<cluster_a>' minus lowest-Z '<cluster_b>'`).

4. **Simultaneous Real-Time Generate-Validate-Evaluate Pipeline**
   - `POST /api/batches/{batch_id}/stream-eval` executes generation, 4-stage validation (with up to 3 auto-retries), and parallel multi-model API grading (`evaluate_single_task_models` via `ThreadPoolExecutor`) in a single request, updating `batch_manifest.json`, `benchmark_report.json`, `benchmark_report.csv`, and `evaluation_findings.md`.
   - Tab 1 provides a configurable interval scheduler (`300s` default 5-minute interval, `60s`, `15s`, `5s` demo mode) with live `MM:SS` countdown, a persistent cross-tab header pill, and a live Telemetry Feed with Chart.js accuracy sparkline.

---

## 2. Core Assumptions

- **Canonical Answer Normalization**: Questions target unambiguous numeric scalars or identifiers (`node ID`, `period`, `row label`), enabling deterministic grading via `normalize_answer` and `answers_match` with zero LLM-as-a-judge drift.
- **Explicit Visual Legend Grounding**: Every shape, color, priority badge, status color, cluster marker, and threshold line referenced in a question is rendered inside the image legend or axis labels.
- **Bounded Layout Retry Budget**: Dense layouts retry up to `MAX_LAYOUT_ATTEMPTS = 3` times with expanded canvas dimensions and perturbed view angles/spacing before failing.
- **Portable Filesystem Bundles**: Batches persist as self-contained folders under `outputs/batches/<batch_id>/` and export cleanly via `GET /api/batches/{batch_id}/export` (including `evaluation_findings.md`).

---

## 3. Multi-Provider Model Catalog & Evaluation Harness

`factory/evaluator.py` supports **20 external AI providers + 1 built-in offline baseline** (`32` registered models + arbitrary custom `provider + model_id` inputs):

- **Direct SDK / REST Backends**: Google Gemini (`google-genai`), Anthropic Messages API (`httpx` with `x-api-key` + base64 PNG), and Built-in Offline (`heuristic-baseline`).
- **Unified OpenAI-Compatible Multimodal Gateway (`_run_openai_compatible`)**: OpenAI, OpenRouter, Groq, Mistral AI, Together AI, Fireworks AI, xAI Grok, DeepSeek, Hugging Face Router, NVIDIA NIM, Cerebras, SambaNova, DeepInfra, Hyperbolic, Replicate, Cohere, Perplexity, and Azure OpenAI / Custom Endpoint.
- **Fault Isolation**: `_eval_single` isolates every `(model, task)` call with `try/except`, recording `status: "ok" | "error"` so missing keys, rate limits, or network errors on one provider never crash batch evaluation or other models.
- **Automated Strengths & Weaknesses Diagnostics**: `_build_and_save_benchmark_summary` computes `diagnostic_findings` (strongest/weakest visual family, easy-to-hard accuracy drop-off, top failure modes) and writes `evaluation_findings.md`.

---

## 4. Meaningful Task Variation Strategy

| Visual Family | Easy | Medium | Hard | Adversarial Traps |
|---|---|---|---|---|
| `financial_chart` | Exact lookup, 2-bar delta | YoY delta, max gap period | Threshold exceedance, spread delta | Distractor subplot, crossing trend |
| `topology_graph` | Bottleneck node, direct hop | Max latency, downstream count | Healthy-only min path, disconnect impact | Diamond branches, `FAILED` nodes |
| `spatial_grid` | Shape+color count, row sum | Relative neighbor, row density | Conditional sum, orthogonal P1 sum | 4 shapes × 4 colors × 3 priorities |
| `visual_3d` | Global 3D peak, cluster count | Y-row 3D slice sum | Signed 3D bar/Z-axis cluster delta | Isometric occlusion, subtraction order |
| `circuit_schematic` | Active LED lookup | Parallel equivalent resistance (`Ohms`) | Circuit total current (`Amps`) | Series split + open-branch distractors |
| `medical_monitor` | Count ECG peaks > limit | Systolic–diastolic Pulse Pressure | Identify alarm-violating vital | Multiple normal vitals + narrow R-waves |
| `blueprint_cad` | Room `W×H` area (`m²`) | Sensor-filtered room area sum | BFS door-to-door hop count | Multi-room walls, decoy sensors |
| `invoice_doc` | Invoice stamp (`PAID`/`DUE`/`OVERDUE`) | Category line-item subtotal | Net Payable (`Subtotal + Tax - Disc`) | Mixed categories & discount offsets |
| `traffic_scene` | Approach vehicle count | Strictly busiest approach | Vehicles facing `RED` signal | 4 signal arms + speed limit sign |
| `retail_shelf` | Stocked product count | Cheapest item after `% OFF` | Total shelf value after `% OFF` | Empty `OUT OF STOCK` gaps + stickers |
| `kanban_board` | Blocked `P0`/`P1` card count | Assignee total story points | Highest-workload Kanban column | Mixed columns, priorities & status pills |

---

## 5. Validation Gate & Mutation-Testing Evidence

### Automated 4-Stage Validation Gate (`factory/validator.py`)
1. **`resolution_check`**: Enforces `>= 1000×680` px across all 11 visual families.
2. **`contrast_check`**: Enforces grayscale luminance `std >= 18.0` and dynamic range `>= 80.0`.
3. **`overlap_check`**: Checks non-empty active bounding boxes, pairwise bounding-box intersection (`<= 2 px` tolerance), and canvas-bounds clipping (`[0, W] × [0, H]`) across all 11 families.
4. **`grounding_check`**: Verifies all `qa.referenced_entities` exist in `ground_truth.entities` with non-empty answer and reasoning proof.

### Live 5-Case Mutation Audit (`POST /api/validator/mutation-test`) & Verified Results
- **Live 5-Case Mutation Audit**: Deliberately injects **(1)** overlapping label bounding boxes, **(2)** an off-canvas clipped bounding box (`x1 > image_width`), **(3)** a flat `#1e293b` blank `1200×800` render, **(4)** a fabricated `PHANTOM-ENTITY-999` Q&A entity, and **(5)** an empty whitespace ground-truth answer, proving `validator.py` catches and rejects **5/5 (100%)**.
- **`pytest -v` (`tests/test_factory.py`)**: Parameterized across all 11 families verifying determinism, baseline 4-gate validation pass, overlap rejection, stratified `11 × 3` batch distribution (`count=33` and `count=66`), 5-case `POST /api/validator/mutation-test`, human spot-check audit, `ranking_history`, and `stream-eval`.
