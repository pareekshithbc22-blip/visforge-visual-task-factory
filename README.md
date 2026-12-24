# VisForge — Adversarial Visual Task Factory & VLM Benchmark Studio

**VisForge** is a deterministic synthetic visual task factory, real-time continuous evaluation loop, and multimodal VLM benchmark studio built for the **Innodata AI Hackathon (Track 2: Visual Task Factory)**.

> **Core Engineering Principle:** Never use an LLM or diffusion model to draw images or guess ground-truth answers. Every image, label, and Q&A pair is deterministically derived from a seeded `ground_truth.json` world state, programmatically rendered in Python, verified by a 4-stage automated validation gate, and streamed into multi-provider VLM evaluations with a Green/Red per-question matrix.

---

## Architecture

```mermaid
flowchart LR
    S[Seed / Live UTC Timestamp<br/>+ Stratified 11x3 Scheduler] --> GT[Deterministic ground_truth.json]
    GT --> R1[financial_chart & medical_monitor<br/>matplotlib]
    GT --> R2[topology_graph<br/>networkx + matplotlib]
    GT --> R3[spatial_grid, circuit, blueprint,<br/>invoice, traffic, retail, kanban<br/>Pillow]
    GT --> R4[visual_3d<br/>matplotlib Axes3D + proj3d]
    R1 --> IMG[image.png + BoundingBoxes]
    R2 --> IMG
    R3 --> IMG
    R4 --> IMG
    GT --> QA[Exact Mathematical qa.json<br/>Answer + Step-by-Step Proof]
    IMG --> VAL{validator.py<br/>4-Stage Gate + 5-Case Mutation Audit}
    QA --> VAL
    VAL -- Fail (<=3 attempts) --> R1
    VAL -- Pass --> PKG[Task Package<br/>outputs/batches/<batch_id>/task_xxx/]
    PKG --> EVAL[evaluator.py<br/>20 External Providers + Offline Baseline<br/>Parallel ThreadPoolExecutor]
    EVAL --> OUT[Green/Red Per-Question Matrix<br/>5-Tab UI + Live Model Ranking<br/>evaluation_findings.md + ZIP]
```

---

## 11 Visual Task Families

1. **`financial_chart` (Multi-Panel Financial & Telemetry Charts)**: Grouped bar series + composite trend line + quota threshold + distractor telemetry subplot (`matplotlib`).
2. **`topology_graph` (Microservice & Circuit Architecture DAGs)**: Layered `networkx` DAGs with `HEALTHY`/`DEGRADED`/`FAILED` nodes and edge weight latencies.
3. **`spatial_grid` (2D Warehouse & Retail Inventory Grids)**: Multi-row geometric grids (`Crate`, `Sensor`, `Pallet`, `Drum`), colors, priorities (`P1`–`P3`), and quantities (`Pillow`).
4. **`visual_3d` (3D Isometric Bar Charts & Cluster Scatter Plots)**: `Axes3D` (`bar3d` & `scatter3d`) with `proj3d`-projected non-overlapping 2D pill labels.
5. **`circuit_schematic` (Electronic Circuit Schematics)**: DC parallel/series resistor networks, visible `OPEN`/`CLOSED` switches (`S1..Sn`), and lit/unlit LEDs (`active_led_lookup`, `equivalent_resistance`, `circuit_current_amps`).
6. **`medical_monitor` (Clinical ICU Vital-Signs Telemetry Monitor)**: Dark ECG grid waveform with thresholded R-peaks (`P1..Pn`) plus `HR`, `SpO2`, `BP`, and `TEMP` alarm panels (`count_peaks_above`, `vital_pulse_pressure`, `alarm_trigger_vital`).
7. **`blueprint_cad` (Architectural Floorplans & CAD Blueprints)**: Multi-room meter layouts with door swing arcs, `N/S/E/W` compass rose, and safety sensors (`room_area_lookup`, `sensor_area_sum`, `door_hop_count`).
8. **`invoice_doc` (Structured Commercial Invoices)**: Vendor ledger with `PAID`/`DUE`/`OVERDUE` stamp, multi-category line-item table, tax %, and discount (`invoice_stamp_lookup`, `category_subtotal`, `net_payable_calc`).
9. **`traffic_scene` (Top-Down Traffic Intersection Scenes)**: 4-way signalized junction (`RED`/`GREEN`/`YELLOW`), speed limit sign, and labeled vehicles (`Sedan`, `Truck`, `Bus`, `Bike`) (`count_approach_vehicles`, `busiest_approach`, `vehicles_facing_red`).
10. **`retail_shelf` (Supermarket Retail Shelf Displays)**: 3–4 shelf tiers with priced products, `% OFF` discount stickers, and `OUT OF STOCK` gaps (`stock_count_product`, `cheapest_discounted_product`, `shelf_discounted_total`).
11. **`kanban_board` (Engineering Agile Kanban Boards)**: 4 columns (`Backlog`, `In Progress`, `Review`, `Done`) with task cards showing Priority (`P0`–`P3`), Assignee, Story Points, and `BLOCKED`/`OVERDUE` tags (`count_blocked_high_priority`, `assignee_story_points`, `column_highest_points`).

---

## Key Capabilities

- **Balanced Stratified Generation & Dense/Adversarial Mode**: Stratified round-robin across `families × difficulties` guarantees uniform coverage across all 33 `(11 families × 3 difficulties)` combinations on startup (`batch_s42_n33_*`). Toggle **Dense / Adversarial Mode** (`--dense`) to increase series, DAG layers, grid density, 3D bars, and card/shelf complexity.
- **20 External AI Providers + Built-in Offline Baseline (32+ Models)**: Supports **Google Gemini**, **OpenAI**, **Anthropic**, **OpenRouter**, **Groq**, **Mistral AI**, **Together AI**, **Fireworks AI**, **xAI Grok**, **DeepSeek**, **Hugging Face**, **NVIDIA NIM**, **Cerebras**, **SambaNova**, **DeepInfra**, **Hyperbolic**, **Replicate**, **Cohere**, **Perplexity**, **Azure OpenAI / Custom**, custom `provider + model_id` entries, and `heuristic-baseline`.
- **Simultaneous 5-Minute Continuous Live Factory & Live Model Ranking (Tab 5)**: Runs real-time unique task generation → validation → parallel multi-model evaluation (`POST /api/batches/{batch_id}/stream-eval`) updating `ranking_history.json`, Gold/Silver/Bronze 3D Podium cards, cumulative leaderboard, and Chart.js accuracy trend charts automatically.
- **Live 5-Case Validator Mutation Audit (`POST /api/validator/mutation-test`)**: Deliberately injects (1) overlapping label bounding boxes, (2) off-canvas clipped bounding box (`x1 > image_width`), (3) uniform blank low-contrast render, (4) ungrounded Q&A entity, and (5) empty ground-truth answer, proving `validator.py` catches **5/5 (100%)**.
- **Green/Red Per-Question Matrix, Human Audit & Automated Insights**: Interactive matrix, Adversarial Failure Spotlight, `evaluation_findings.md`, and Tab 2 **Mark Human Verified** (`human_audit.json`) exported inside the batch ZIP.

---

## Red-Team Agent and other additions

- **Red-Team Agent (agentic AI)**: give it a goal and a model. It runs an observe, plan, act, learn loop on its own: it recalls earlier results from SQLite, a planner chooses the next tool (`probe`, `recheck` or `finish`), new images are drawn from code, the model is questioned, and the graded answers steer the next decision. The planner is a connected LLM when an API key is set, with strict JSON validation, and falls back to built-in rules otherwise. The planner only chooses *what* to test: images, answers, grading and all report numbers stay deterministic. Reports download as Markdown. Code: `factory/agent.py`.
- **Skill Map**: accuracy per model and visual family across all cycles, with 95% Wilson ranges. Click a cell to send the agent to investigate it.
- **Beat the AI**: a person answers the same questions under the same grading rules and is compared with the models.
- **Honest rankings**: the leaderboard shows the likely accuracy range and says when a model may tie with #1. `heuristic-baseline` is labelled **Simulated**: it knows the answers and errs at fixed rates, so it is for testing without API keys, not a real model.
- **Cycle control**: pause and resume (`POST /api/autonomous/pause`), automatic recovery after a failed stage or a server restart.
- **Reproducible baseline**: the simulator now gives the same answers in every process.

---

## Quickstart

### 1. Setup Environment
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```
Add any desired provider keys (e.g., `GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, `GROQ_API_KEY`, etc.) in `.env` or directly in the **API Key Manager Modal** in the UI. Offline evaluation works out-of-the-box with `heuristic-baseline`.

### Permanent storage online (optional)
Free hosts such as Render erase local files on every restart. Set `DATABASE_URL` to a Postgres connection string (a free one from [Neon](https://neon.com) is enough) and VisForge keeps API keys, tasks, images, rankings and reports there: they are saved after each change and brought back at startup. `GET /api/health` shows `"storage":"permanent"` when it is on. Without `DATABASE_URL`, everything stays in the local `outputs` folder. Code: `factory/cloud_store.py`.

### 2. Run Automated Tests
```bash
pytest -v
```

### 3. CLI Usage (100% Reproducible)
```bash
# Generate & validate 33 balanced tasks across all 11 families from seed=42
python cli.py generate --seed 42 --count 33

# Evaluate with built-in offline baseline (or pass --model gemini-2.5-flash)
python cli.py evaluate --model heuristic-baseline
```

### 4. Launch Mission Control Dashboard
```bash
uvicorn app:app --reload
```
Open `http://127.0.0.1:8000` in your browser to access the Studio (**Task Inspector**, **Model & API Hub**, **Evaluation Results**, **Ranking the Model**, **Red-Team Agent**, **Skill Map**, **Beat the AI**).

### 5. Run with Docker
```bash
docker build -t visforge .
docker run -p 8000:8000 --env-file .env visforge
# Or run the CLI inside Docker:
docker run --rm -v "${PWD}/outputs:/app/outputs" visforge python cli.py generate --seed 42 --count 33
```

For full architecture decisions, core assumptions, task variation design, and mutation-testing evidence, see [TECHNICAL_EXPLANATION.md](TECHNICAL_EXPLANATION.md).

---

## Alignment with Innodata Judging Criteria

| Judging Criterion | How VisForge Delivers |
|---|---|
| **1. Ground-Truth Correctness & Zero Hallucination** | World state (`ground_truth.json`) is generated first from a deterministic `seed`; `qa.json` answers and step-by-step proofs are mathematically computed from that state—never guessed by an LLM. |
| **2. Automated Quality & Readability Validation** | `validator.py` enforces 4 quantitative checks across all 11 families: resolution (`>= 1000x680`), luminance contrast & dynamic range, pairwise bounding-box anti-overlap & clipping (non-empty bboxes), and QA entity grounding—auto-retrying up to 3 attempts + 5-case Mutation Audit. |
| **3. Meaningful Visual & Reasoning Variation** | 11 distinct programmatic domains (`matplotlib`, `networkx`, `Pillow`, `Axes3D`) across `easy`, `medium`, and `hard` difficulty tiers with stratified `11 × 3` balancing and Dense/Adversarial mode. |
| **4. Adversarial VLM Diagnostic Value** | `evaluator.py` benchmarks 20 external providers + offline `heuristic-baseline` in parallel, generating a Green/Red Per-Question Matrix, Adversarial Failure Spotlight, and `evaluation_findings.md` Strengths & Weaknesses diagnostics. |
| **5. Reproducibility, Packaging & Engineering Polish** | Deterministic `config_hash`, standardized per-task bundles, `batch_manifest.json`, `benchmark_report.csv`/`.json`, `evaluation_findings.md`, one-click ZIP export, full CLI, Dockerfile, and `pytest` coverage. |
