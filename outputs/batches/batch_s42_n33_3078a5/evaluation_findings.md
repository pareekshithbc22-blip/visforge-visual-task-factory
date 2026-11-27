# VisForge Evaluation Findings — `batch_s42_n33_3078a5`

- **Evaluated At (UTC):** 2026-11-27T07:39:33.141445+00:00
- **Total Tasks:** 11
- **Models Evaluated:** gemini-3.5-flash-lite, gemini-flash-lite-latest, gemini-3.1-flash-lite-preview, gemini-3.1-flash-lite, nvidia/nemotron-3.5-super-vl-120b-a12b, nvidia/nemotron-3.5-bolt-e4b, heuristic-baseline
- **Adversarial Failure Cases:** 23

## Model Strengths & Weaknesses

| Model | Provider | Status | Accuracy (Answered) | Answered | Errors | Strongest Family | Weakest Family | Easy->Hard Drop-off | Top Failure Modes |
|---|---|---|---:|---:|---:|---|---|---:|---|
| `gemini-3.5-flash-lite` | gemini | OK | 63.64% | 7/11 | 0 | `medical_monitor` (100.0%) | `spatial_grid` (0.0%) | +100.0 pp | relative_above_right (1 miss), max_path_latency (1 miss), shelf_discounted_total (1 miss) |
| `gemini-flash-lite-latest` | gemini | OK | 63.64% | 7/11 | 0 | `medical_monitor` (100.0%) | `spatial_grid` (0.0%) | +100.0 pp | relative_above_right (1 miss), max_path_latency (1 miss), shelf_discounted_total (1 miss) |
| `gemini-3.1-flash-lite-preview` | gemini | OK | 80.0% | 4/5 | 6 | `spatial_grid` (100.0%) | `retail_shelf` (0.0%) | +100.0 pp | shelf_discounted_total (1 miss), API/key errors (6) |
| `gemini-3.1-flash-lite` | gemini | OK | 100.0% | 5/5 | 6 | `medical_monitor` (100.0%) | `medical_monitor` (100.0%) | +0.0 pp | API/key errors (6) |
| `nvidia/nemotron-3.5-super-vl-120b-a12b` | nvidia | OK | 63.64% | 7/11 | 0 | `medical_monitor` (100.0%) | `spatial_grid` (0.0%) | +100.0 pp | relative_above_right (1 miss), max_path_latency (1 miss), shelf_discounted_total (1 miss) |
| `nvidia/nemotron-3.5-bolt-e4b` | nvidia | OK | 36.36% | 4/11 | 0 | `invoice_doc` (100.0%) | `spatial_grid` (0.0%) | +66.7 pp | relative_above_right (1 miss), max_path_latency (1 miss), count_peaks_above (1 miss) |
| `heuristic-baseline` | offline | OK | 72.73% | 8/11 | 0 | `topology_graph` (100.0%) | `spatial_grid` (0.0%) | +100.0 pp | relative_above_right (1 miss), shelf_discounted_total (1 miss), assignee_story_points (1 miss) |

## Sample Adversarial Failure Cases

- **task_001** (`gemini-3.5-flash-lite`, spatial_grid/medium, `relative_above_right`): Expected `3` vs Got `2`
- **task_002** (`gemini-3.5-flash-lite`, topology_graph/medium, `max_path_latency`): Expected `209` vs Got `185`
- **task_005** (`gemini-3.5-flash-lite`, retail_shelf/hard, `shelf_discounted_total`): Expected `26` vs Got `39.00`
- **task_012** (`gemini-3.5-flash-lite`, kanban_board/medium, `assignee_story_points`): Expected `21` vs Got `26`
- **task_001** (`gemini-flash-lite-latest`, spatial_grid/medium, `relative_above_right`): Expected `3` vs Got `2`
- **task_002** (`gemini-flash-lite-latest`, topology_graph/medium, `max_path_latency`): Expected `209` vs Got `212`
- **task_005** (`gemini-flash-lite-latest`, retail_shelf/hard, `shelf_discounted_total`): Expected `26` vs Got `38.00`
- **task_012** (`gemini-flash-lite-latest`, kanban_board/medium, `assignee_story_points`): Expected `21` vs Got `23`
- **task_005** (`gemini-3.1-flash-lite-preview`, retail_shelf/hard, `shelf_discounted_total`): Expected `26` vs Got `24.00`
- **task_001** (`nvidia/nemotron-3.5-super-vl-120b-a12b`, spatial_grid/medium, `relative_above_right`): Expected `3` vs Got ``
- **task_002** (`nvidia/nemotron-3.5-super-vl-120b-a12b`, topology_graph/medium, `max_path_latency`): Expected `209` vs Got ``
- **task_005** (`nvidia/nemotron-3.5-super-vl-120b-a12b`, retail_shelf/hard, `shelf_discounted_total`): Expected `26` vs Got ``
