"""Pytest suite for VisForge determinism, validation gate, pipeline, evaluator, and FastAPI."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module
from factory.evaluator import evaluate_batch
from factory.generators import GENERATOR_REGISTRY
from factory.pipeline import run_batch_pipeline
from factory.schemas import BoundingBox, Difficulty, TaskConfig, VisualFamily
from factory.validator import validate_task


@pytest.mark.parametrize("family", list(VisualFamily))
def test_determinism_and_validation_all_11_families(tmp_path: Path, family: VisualFamily) -> None:
    """Generating twice with the same seed is deterministic and passes all 4 validation gates."""
    gen_fn = GENERATOR_REGISTRY[family]
    for diff in Difficulty:
        gt1, qa1, img1 = gen_fn(seed=42, difficulty=diff, task_id=f"det_{family.value}")
        gt2, qa2, img2 = gen_fn(seed=42, difficulty=diff, task_id=f"det_{family.value}")

        assert gt1.model_dump() == gt2.model_dump(), f"Non-deterministic GroundTruth for {family}/{diff}"
        assert qa1.model_dump() == qa2.model_dump(), f"Non-deterministic QAPair for {family}/{diff}"
        assert img1.size == img2.size
        assert img1.width >= 1000 and img1.height >= 680

        img_path = tmp_path / f"{family.value}_{diff.value}.png"
        img1.save(img_path, format="PNG")
        rep = validate_task(img_path, gt1, qa1)
        assert rep.passed, f"Validation failed for {family}/{diff}: {rep.failure_reasons}"


@pytest.mark.parametrize("family", list(VisualFamily))
def test_validation_gate_rejects_overlapping_bounding_boxes(tmp_path: Path, family: VisualFamily) -> None:
    """Injecting overlapping bounding boxes must trigger validation failure across every family."""
    gen_fn = GENERATOR_REGISTRY[family]
    gt, qa, img = gen_fn(seed=42, difficulty=Difficulty.easy, task_id="overlap_test")
    img_path = tmp_path / f"{family.value}_overlap.png"
    img.save(img_path, format="PNG")

    ok_report = validate_task(img_path, gt, qa)
    assert ok_report.passed, f"Expected baseline {family} layout to pass, got: {ok_report.failure_reasons}"

    gt_bad = gt.model_copy(deep=True)
    gt_bad.bounding_boxes.extend(
        [
            BoundingBox(label="injected_a", x0=100.0, y0=100.0, x1=260.0, y1=160.0, kind="text"),
            BoundingBox(label="injected_b", x0=180.0, y0=120.0, x1=320.0, y1=180.0, kind="text"),
        ]
    )

    bad_report = validate_task(img_path, gt_bad, qa)
    assert not bad_report.passed
    assert bad_report.overlap_count >= 1
    overlap_check = next(c for c in bad_report.checks if c.name == "overlap_check")
    assert not overlap_check.passed
    assert any("injected_a" in r and "injected_b" in r for r in bad_report.failure_reasons)


def test_stratified_generation_covers_all_family_difficulty_pairs(tmp_path: Path) -> None:
    """Stratified round-robin must cover every (family, difficulty) pair evenly across all 11 families."""
    from collections import Counter

    assert len(list(VisualFamily)) == 11
    cfg33 = TaskConfig(seed=42, count=33)
    m33 = run_batch_pipeline(cfg33, output_root=tmp_path)
    pairs33 = Counter((t.family, t.difficulty) for t in m33.tasks)
    assert len(pairs33) == 33, f"Expected all 33 (11 families x 3 difficulties), got {len(pairs33)}"
    assert all(cnt == 1 for cnt in pairs33.values())
    assert m33.passed_count == 33

    cfg66 = TaskConfig(seed=99, count=66)
    m66 = run_batch_pipeline(cfg66, output_root=tmp_path)
    pairs66 = Counter((t.family, t.difficulty) for t in m66.tasks)
    assert len(pairs66) == 33
    assert all(cnt == 2 for cnt in pairs66.values()), f"Expected exact 2 per pair, got {pairs66}"


def test_end_to_end_pipeline_evaluator_and_api(tmp_path: Path, monkeypatch) -> None:
    """End-to-end test: pipeline -> validator -> evaluator -> FastAPI TestClient."""
    monkeypatch.setattr(app_module, "OUTPUT_ROOT", tmp_path)

    cfg = TaskConfig(
        seed=42,
        count=12,
        families=[
            VisualFamily.financial_chart,
            VisualFamily.topology_graph,
            VisualFamily.spatial_grid,
            VisualFamily.visual_3d,
        ],
        difficulties=[Difficulty.easy, Difficulty.medium, Difficulty.hard],
    )
    manifest = run_batch_pipeline(cfg, output_root=tmp_path)
    assert manifest.total_requested == 12
    assert manifest.passed_count == 12, f"Expected all 12 tasks to pass validation: {manifest}"
    assert manifest.pass_rate == 100.0

    # Evaluator (offline baseline, full 12 tasks via max_tasks=None)
    summary = evaluate_batch(
        batch_id=manifest.batch_id,
        models=["heuristic-baseline"],
        output_root=tmp_path,
        max_tasks=None,
    )
    assert summary.total_tasks == 12
    assert "heuristic-baseline" in summary.overall_accuracy
    batch_dir = tmp_path / manifest.batch_id
    assert (batch_dir / "benchmark_report.json").exists()
    assert (batch_dir / "benchmark_report.csv").exists()

    # FastAPI TestClient
    client = TestClient(app_module.app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "VisForge" in r_home.text

    r_gen = client.post(
        "/api/generate",
        json={
            "seed": 77,
            "count": 3,
            "families": ["financial_chart", "topology_graph", "spatial_grid"],
            "difficulties": ["medium"],
        },
    )
    assert r_gen.status_code == 200
    gen_data = r_gen.json()
    bid = gen_data["batch_id"]
    assert gen_data["passed_count"] == 3

    r_batches = client.get("/api/batches")
    assert r_batches.status_code == 200
    assert any(b["batch_id"] == bid for b in r_batches.json())

    r_batch = client.get(f"/api/batches/{bid}")
    assert r_batch.status_code == 200

    r_task = client.get(f"/api/batches/{bid}/tasks/task_001")
    assert r_task.status_code == 200
    assert r_task.json()["validation"]["passed"] is True

    r_img = client.get(f"/api/batches/{bid}/tasks/task_001/image")
    assert r_img.status_code == 200
    assert r_img.headers["content-type"] == "image/png"

    r_eval = client.post(
        "/api/evaluate",
        json={"batch_id": bid, "models": ["heuristic-baseline"]},
    )
    assert r_eval.status_code == 200
    eval_data = r_eval.json()
    assert eval_data["total_tasks"] == 3
    assert len(eval_data["model_summaries"]) == 1
    assert len(eval_data["diagnostic_findings"]) == 1
    assert len(eval_data["question_matrix"]) == 3
    assert "heuristic-baseline" in eval_data["question_matrix"][0]["results"]
    assert (tmp_path / bid / "evaluation_findings.md").exists()

    # Config endpoint + Multi-model catalog & safe error isolation for unconfigured/custom models
    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    cfg_data = r_cfg.json()
    assert "readiness_files" in cfg_data
    assert cfg_data["readiness_files"]["sample_outputs"] is True

    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    models_data = r_models.json()
    assert models_data["total_external"] == 5
    assert models_data["total_providers"] == 6
    assert models_data["total_models"] >= 10

    # Continuous Stream Mode append endpoint
    r_stream = client.post(
        f"/api/batches/{bid}/stream",
        json={"count": 2},
    )
    assert r_stream.status_code == 200
    stream_data = r_stream.json()
    assert stream_data["manifest"]["total_requested"] == 5
    assert len(stream_data["appended"]) == 2
    assert stream_data["appended"][0]["task_id"] == "task_004"

    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    r_multi_eval = client.post(
        "/api/evaluate",
        json={
            "batch_id": bid,
            "models": [
                {"provider": "offline", "model_id": "heuristic-baseline"},
                {"provider": "nvidia", "model_id": "nvidia/nemotron-3.5-super-vl-120b-a12b"},
                {"provider": "openrouter", "model_id": "custom/test-vlm"},
            ],
        },
    )
    assert r_multi_eval.status_code == 200
    multi_data = r_multi_eval.json()
    assert len(multi_data["model_summaries"]) == 3
    assert multi_data["question_matrix"][0]["results"]["nvidia/nemotron-3.5-super-vl-120b-a12b"]["status"] == "error"
    assert multi_data["question_matrix"][0]["results"]["custom/test-vlm"]["status"] == "error"

    r_zip = client.get(f"/api/batches/{bid}/export")
    assert r_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_zip.content), "r") as zf:
        names = zf.namelist()
        assert any(n.endswith("batch_manifest.json") for n in names)
        assert any(n.endswith("benchmark_report.csv") for n in names)
        assert any(n.endswith("task_001/image.png") for n in names)

    # Continuous Stream Mode + Ranking History + Human Spot-Check Audit
    r_verify = client.post(
        f"/api/batches/{bid}/tasks/task_001/verify",
        json={"verified": True, "reviewer": "QA Lead", "notes": "Checked grounded bbox"},
    )
    assert r_verify.status_code == 200
    assert r_verify.json()["verified_count"] == 1
    assert (tmp_path / bid / "human_audit.json").exists()

    # Simultaneous Generate + Validate + Parallel Evaluate Loop
    r_stream_eval = client.post(
        f"/api/batches/{bid}/stream-eval",
        json={
            "auto_eval": True,
            "models": [
                {"provider": "offline", "model_id": "heuristic-baseline"},
                {"provider": "gemini", "model_id": "gemini-3.8-flash"},
            ],
        },
    )
    assert r_stream_eval.status_code == 200
    se_data = r_stream_eval.json()
    assert se_data["manifest"]["total_requested"] == 6
    assert se_data["task_summary"]["task_id"] == "task_006"
    assert se_data["validation"]["passed"] is True
    assert len(se_data["eval_results"]) == 2
    assert se_data["benchmark_summary"]["total_tasks"] == 1
    assert len(se_data["benchmark_summary"]["ranking_history"]) >= 1

    r_rankings = client.get(f"/api/batches/{bid}/rankings?mode=live")
    assert r_rankings.status_code == 200
    rank_data = r_rankings.json()
    assert len(rank_data["history"]) >= 1
    assert rank_data["latest"]["trigger"] == "stream_cycle"

    r_manual_rankings = client.get(f"/api/batches/{bid}/rankings?mode=manual")
    assert r_manual_rankings.status_code == 200
    assert len(r_manual_rankings.json()["history"]) == 2

    r_zip2 = client.get(f"/api/batches/{bid}/export")
    assert r_zip2.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_zip2.content), "r") as zf:
        names2 = zf.namelist()
        assert any(n.endswith("ranking_history.json") for n in names2)
        assert any(n.endswith("human_audit.json") for n in names2)

    # Dense / Adversarial mode via API across all 11 families
    r_dense = client.post(
        "/api/generate",
        json={
            "seed": 55,
            "count": 11,
            "families": [f.value for f in VisualFamily],
            "difficulties": ["hard"],
            "dense_mode": True,
        },
    )
    assert r_dense.status_code == 200
    dense_data = r_dense.json()
    assert dense_data["config"]["dense_mode"] is True
    assert dense_data["passed_count"] == 11

    # Live 5-Case Validator Mutation Self-Test endpoint
    r_mut = client.post("/api/validator/mutation-test")
    assert r_mut.status_code == 200
    mut_data = r_mut.json()
    assert mut_data["all_caught"] is True
    assert mut_data["total_cases"] == 5
    assert mut_data["caught_count"] == 5


def test_sqlite_persistence_api_keys_tasks_and_eval_results(tmp_path: Path, monkeypatch) -> None:
    """API keys, generated tasks/Q&As, eval verdicts, and ranking snapshots persist cleanly in SQLite."""
    from factory.db import (
        get_batch_eval_results,
        get_batch_tasks,
        get_ranking_snapshots,
        hydrate_env_from_db,
        load_api_keys,
    )

    db_file = tmp_path / "visforge_test.db"
    monkeypatch.setenv("VISFORGE_DB_PATH", str(db_file))
    monkeypatch.setattr(app_module, "OUTPUT_ROOT", tmp_path / "batches")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    client = TestClient(app_module.app)

    # Save an API key persistently via POST /api/config/keys
    r_save = client.post(
        "/api/config/keys",
        json={"api_keys": {"gemini": "test-sqlite-gemini-key-123"}},
    )
    assert r_save.status_code == 200
    assert r_save.json()["configured_map"]["gemini"] is True
    assert load_api_keys(db_path=db_file)["gemini"] == "test-sqlite-gemini-key-123"

    # Simulate process restart: wipe env var, re-hydrate from SQLite DB
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    hydrated = hydrate_env_from_db(app_module.ENV_VAR_MAP, db_path=db_file)
    assert hydrated >= 1
    assert app_module.os.getenv("GEMINI_API_KEY") == "test-sqlite-gemini-key-123"
    r_cfg_after = client.get("/api/config")
    assert r_cfg_after.status_code == 200
    assert r_cfg_after.json()["has_gemini_key"] is True

    # Generate + Evaluate + check SQLite tasks, eval_results, and ranking_snapshots
    r_gen = client.post(
        "/api/generate",
        json={"seed": 11, "count": 2, "families": ["circuit_schematic"], "difficulties": ["easy", "hard"]},
    )
    assert r_gen.status_code == 200
    bid = r_gen.json()["batch_id"]
    db_tasks = get_batch_tasks(bid, db_path=db_file)
    assert len(db_tasks) == 2

    r_eval = client.post("/api/evaluate", json={"batch_id": bid, "models": ["heuristic-baseline"]})
    assert r_eval.status_code == 200
    db_evals = get_batch_eval_results(bid, db_path=db_file)
    assert len(db_evals) == 2
    db_ranks = get_ranking_snapshots(bid, db_path=db_file)
    assert len(db_ranks) == 1

    # Clean up key in test DB
    client.post("/api/config/keys", json={"api_keys": {"gemini": ""}})


def test_bot_ask_live_telemetry_and_qa(tmp_path: Path, monkeypatch) -> None:
    """POST /api/bot/ask must answer live leaderboard, provider rank, task count, and validation queries accurately."""
    db_file = tmp_path / "visforge_bot.db"
    monkeypatch.setenv("VISFORGE_DB_PATH", str(db_file))
    monkeypatch.setattr(app_module, "OUTPUT_ROOT", tmp_path / "batches")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    client = TestClient(app_module.app)
    r_gen = client.post(
        "/api/generate",
        json={"seed": 19, "count": 3, "families": ["financial_chart", "circuit_schematic", "traffic_scene"], "difficulties": ["easy"]},
    )
    assert r_gen.status_code == 200
    bid = r_gen.json()["batch_id"]

    r_eval = client.post("/api/evaluate", json={"batch_id": bid, "models": ["heuristic-baseline"]})
    assert r_eval.status_code == 200

    r_top = client.post("/api/bot/ask", json={"question": "Who is #1 right now?", "active_batch_id": bid})
    assert r_top.status_code == 200
    assert "heuristic-baseline" in r_top.json()["answer"]
    assert r_top.json()["suggested_tab"] == "ranking"

    r_gem = client.post("/api/bot/ask", json={"question": "What is Gemini's rank?", "active_batch_id": bid})
    assert r_gem.status_code == 200
    assert "gemini" in r_gem.json()["answer"].lower()
    assert r_gem.json()["suggested_action"] == "open_keys"

    r_tasks = client.post("/api/bot/ask", json={"question": "How many tasks passed?", "active_batch_id": bid})
    assert r_tasks.status_code == 200
    assert "3/3" in r_tasks.json()["answer"]

    r_val = client.post("/api/bot/ask", json={"question": "How does validation work?", "active_batch_id": bid})
    assert r_val.status_code == 200
    assert "1000×680" in r_val.json()["answer"]

    r_open = client.post("/api/bot/ask", json={"question": "Tell me an interesting summary of this session.", "active_batch_id": bid})
    assert r_open.status_code == 200
    assert bid in r_open.json()["answer"]


def test_fast_sample_cap_api_error_separation_and_reset_eval(tmp_path: Path, monkeypatch) -> None:
    """Verify max_tasks=11 stratified cap, API_ERROR separation from 0% accuracy, Z.ai URL, and reset-eval."""
    from factory.db import get_batch_eval_results, get_ranking_snapshots
    from factory.evaluator import PROVIDER_INFO

    assert PROVIDER_INFO["zhipu"]["base_url"] == "https://api.z.ai/api/paas/v4"
    assert PROVIDER_INFO["siliconflow"]["base_url"] == "https://api.siliconflow.com/v1"
    for removed in ("groq", "mistral", "cohere", "huggingface", "cloudflare"):
        assert removed not in PROVIDER_INFO

    db_file = tmp_path / "visforge_reset.db"
    monkeypatch.setenv("VISFORGE_DB_PATH", str(db_file))
    monkeypatch.setattr(app_module, "OUTPUT_ROOT", tmp_path / "batches")
    monkeypatch.delenv("ZHIPU_API_KEY", raising=False)

    client = TestClient(app_module.app)

    # Generate 22 tasks across all 11 families (2 per family)
    r_gen = client.post(
        "/api/generate",
        json={"seed": 71, "count": 22, "families": [f.value for f in VisualFamily], "difficulties": ["easy", "hard"]},
    )
    assert r_gen.status_code == 200
    bid = r_gen.json()["batch_id"]

    # Evaluate with max_tasks=11 (default fast cap) + an unconfigured external model (zhipu)
    r_eval = client.post(
        "/api/evaluate",
        json={
            "batch_id": bid,
            "max_tasks": 11,
            "models": [
                {"provider": "offline", "model_id": "heuristic-baseline"},
                {"provider": "zhipu", "model_id": "glm-4.6v-flash"},
            ],
        },
    )
    assert r_eval.status_code == 200
    ev = r_eval.json()
    assert ev["total_tasks"] == 11
    assert len(ev["question_matrix"]) == 11
    covered_fams = {row["family"] for row in ev["question_matrix"]}
    assert len(covered_fams) == 11

    by_model = {m["model"]: m for m in ev["model_summaries"]}
    assert by_model["heuristic-baseline"]["status"] == "OK"
    assert by_model["heuristic-baseline"]["answered_count"] == 11
    assert by_model["glm-4.6v-flash"]["status"] == "API_ERROR"
    assert by_model["glm-4.6v-flash"]["answered_count"] == 0
    assert by_model["glm-4.6v-flash"]["error_count"] == 11
    assert "ZHIPU_API_KEY" in (by_model["glm-4.6v-flash"]["sample_error"] or "")

    assert len(get_batch_eval_results(bid, db_path=db_file)) == 22
    assert len(get_ranking_snapshots(bid, db_path=db_file)) == 1

    # Reset rankings & eval data while keeping batch tasks
    r_reset = client.post(f"/api/batches/{bid}/reset-eval", json={"create_fresh_11": False})
    assert r_reset.status_code == 200
    reset_data = r_reset.json()
    assert reset_data["reset"] is True
    assert get_batch_eval_results(bid, db_path=db_file) == []
    assert get_ranking_snapshots(bid, db_path=db_file) == []
    batch_dir = (tmp_path / "batches" / bid)
    assert not (batch_dir / "benchmark_report.json").exists()
    assert not (batch_dir / "ranking_history.json").exists()

    # Reset with create_fresh_11=True spins up a fresh 11-task batch
    r_fresh = client.post(f"/api/batches/{bid}/reset-eval", json={"create_fresh_11": True})
    assert r_fresh.status_code == 200
    fresh_data = r_fresh.json()
    assert fresh_data["fresh_manifest"]["total_requested"] == 11
    assert fresh_data["fresh_manifest"]["passed_count"] == 11


def test_live_vision_model_discovery_endpoint(tmp_path: Path, monkeypatch) -> None:
    """GET /api/models/discover must filter live Gemini, $0 OpenRouter vision, and NVIDIA NIM vision models."""
    import httpx
    from factory import evaluator as ev_mod

    db_file = tmp_path / "visforge_discover.db"
    monkeypatch.setenv("VISFORGE_DB_PATH", str(db_file))
    monkeypatch.setattr(app_module, "OUTPUT_ROOT", tmp_path / "batches")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    def _fake_get(url: str, *args, **kwargs):
        if "generativelanguage.googleapis.com" in url:
            return _FakeResp(
                {
                    "models": [
                        {
                            "name": "models/gemini-3.8-flash-live",
                            "displayName": "Gemini 3.8 Flash Live",
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/text-embedding-004",
                            "displayName": "Embedding",
                            "supportedGenerationMethods": ["embedContent"],
                        },
                    ]
                }
            )
        if "openrouter.ai" in url:
            return _FakeResp(
                {
                    "data": [
                        {
                            "id": "vendor/live-free-vl",
                            "name": "Live Free VL",
                            "pricing": {"prompt": "0"},
                            "architecture": {"input_modalities": ["text", "image"]},
                        },
                        {
                            "id": "vendor/paid-vl",
                            "name": "Paid VL",
                            "pricing": {"prompt": "0.002"},
                            "architecture": {"input_modalities": ["text", "image"]},
                        },
                        {
                            "id": "vendor/free-text-only",
                            "name": "Free Text Only",
                            "pricing": {"prompt": "0"},
                            "architecture": {"input_modalities": ["text"]},
                        },
                    ]
                }
            )
        if "integrate.api.nvidia.com" in url:
            return _FakeResp(
                {
                    "data": [
                        {"id": "nvidia/nemotron-3.5-super-vl-120b-a12b"},
                        {"id": "nvidia/nv-embedqa-e5-v5"},
                        {"id": "qwen/qwen3-vl-30b"},
                    ]
                }
            )
        raise AssertionError(f"Unexpected URL: {url}")

    from types import SimpleNamespace
    from google import genai as genai_mod

    probe_calls: list[tuple[str, str | None]] = []

    class _FakeGenaiModels:
        def __init__(self, api_version: str | None) -> None:
            self._api_version = api_version

        def generate_content(self, model: str, contents):
            probe_calls.append((model, self._api_version))
            if model in ("gemini-3.8-flash-live", "gemini-3.5-flash-lite"):
                return SimpleNamespace(text="1")
            raise RuntimeError("404 models/gemini-3.8-flash is not found for API version v1beta")

    class _FakeGenaiClient:
        def __init__(self, api_key: str, http_options=None) -> None:
            api_ver = getattr(http_options, "api_version", None) if http_options is not None else None
            self.models = _FakeGenaiModels(api_ver)

    monkeypatch.setattr(httpx, "get", _fake_get)
    monkeypatch.setattr(genai_mod, "Client", _FakeGenaiClient)
    try:
        client = TestClient(app_module.app)
        r_disc = client.get("/api/models/discover")
        assert r_disc.status_code == 200
        data = r_disc.json()
        assert data["sources"]["gemini"]["ok"] is True
        assert data["sources"]["openrouter"]["ok"] is True
        assert data["sources"]["nvidia"]["ok"] is True
        assert data["probed_now"] >= 1
        assert probe_calls and all(ver == "v1beta" for _, ver in probe_calls)

        disc_ids = {m["model_id"] for m in data["discovered_models"]}
        assert "gemini-3.8-flash-live" in disc_ids
        assert "vendor/live-free-vl" in disc_ids
        assert "vendor/paid-vl" not in disc_ids
        assert "vendor/free-text-only" not in disc_ids
        assert "qwen/qwen3-vl-30b" in disc_ids
        assert "nvidia/nv-embedqa-e5-v5" not in disc_ids

        # All free models remain in catalog payload, tagged Ready vs No Vision / Quota 0
        cat_by_id = {m["model_id"]: m for m in data["catalog"]["models"]}
        assert cat_by_id["gemini-3.8-flash-live"]["ready"] is True
        assert cat_by_id["gemini-3.8-flash"]["probed"] is True
        assert cat_by_id["gemini-3.8-flash"]["ready"] is False
        assert "No Vision" in cat_by_id["gemini-3.8-flash"]["status_reason"]
        assert "vendor/live-free-vl" in cat_by_id

        # Second call reads cached probe verdicts from SQLite without re-probing
        first_call_count = len(probe_calls)
        r_disc2 = client.get("/api/models/discover")
        assert r_disc2.status_code == 200
        assert r_disc2.json()["probed_now"] == 0
        assert len(probe_calls) == first_call_count
    finally:
        ev_mod._DISCOVERED_MODELS_CACHE.clear()


def test_gemini_v1beta_retries_self_heal_and_cache_version(tmp_path: Path, monkeypatch) -> None:
    """Verify v1beta usage, up-to-2 backoff retries on 429/503, self-healing verified_models, and versioned cache invalidation."""
    from types import SimpleNamespace
    from google import genai as genai_mod
    from factory import evaluator as ev_mod
    from factory.db import get_verified_models, save_verified_models, sync_probe_cache_version
    from factory.generators import GENERATOR_REGISTRY
    from factory.schemas import ModelSpec, TaskPackage

    db_file = tmp_path / "visforge_v1beta.db"
    monkeypatch.setenv("VISFORGE_DB_PATH", str(db_file))
    gen_fn = GENERATOR_REGISTRY[VisualFamily.spatial_grid]
    gt, qa, img = gen_fn(seed=7, difficulty=Difficulty.easy, task_id="v1beta_task")
    img_path = tmp_path / "v1beta_task.png"
    img.save(img_path, format="PNG")
    pkg = TaskPackage(
        task_id="v1beta_task",
        family=VisualFamily.spatial_grid,
        difficulty=Difficulty.easy,
        seed=7,
        attempts=1,
        image_path=str(img_path),
        ground_truth=gt,
        qa=qa,
        validation=validate_task(img_path, gt, qa),
    )

    sleeps: list[float] = []
    monkeypatch.setattr(ev_mod.time, "sleep", lambda sec: sleeps.append(sec))

    calls: list[tuple[str, str | None]] = []

    class _FakeGenaiModels:
        def __init__(self, api_version: str | None) -> None:
            self._api_version = api_version

        def generate_content(self, model: str, contents):
            calls.append((model, self._api_version))
            if model == "gemini-dead-404":
                raise RuntimeError("404 NOT_FOUND for api_version v1beta")
            if len(calls) == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            if len(calls) == 2:
                raise RuntimeError("503 Service Unavailable")
            return SimpleNamespace(text=qa.answer)

    class _FakeGenaiClient:
        def __init__(self, api_key: str, http_options=None) -> None:
            timeout_ms = getattr(http_options, "timeout", 0) if http_options is not None else 0
            assert timeout_ms >= 10000, f"Gemini requires >=10s deadline, got {timeout_ms}ms"
            self.models = _FakeGenaiModels(getattr(http_options, "api_version", None))

    monkeypatch.setattr(genai_mod, "Client", _FakeGenaiClient)

    # 1. Transient 429 + 503 retries twice (2.0s, 4.0s) when max_retries=2 explicitly passed and succeeds via v1beta
    res_ok = ev_mod._eval_single(
        ModelSpec(provider="gemini", model_id="gemini-3-flash-preview"),
        pkg,
        keys={"gemini": "test-gem-key"},
        openai_base_url=None,
        max_retries=2,
    )
    assert res_ok.status == "ok"
    assert res_ok.is_correct is True
    assert sleeps == [2.0, 4.0]
    assert all(ver == "v1beta" for _, ver in calls)

    # 2. Seed Ready status then trigger permanent 404 -> self-heals ready=False in SQLite
    save_verified_models(
        [{"provider": "gemini", "model_id": "gemini-dead-404", "ready": True, "status_reason": "stale"}]
    )
    res_err = ev_mod._eval_single(
        ModelSpec(provider="gemini", model_id="gemini-dead-404"),
        pkg,
        keys={"gemini": "test-gem-key"},
        openai_base_url=None,
    )
    assert res_err.status == "error"
    cached = get_verified_models()
    assert cached[("gemini", "gemini-dead-404")]["ready"] is False

    # 3. Cache version bump invalidates stale verified_models; matching version preserves it
    assert sync_probe_cache_version("v-next-1") is True
    assert get_verified_models() == {}
    save_verified_models(
        [{"provider": "gemini", "model_id": "gemini-3-flash-preview", "ready": True, "status_reason": "OK"}]
    )
    assert sync_probe_cache_version("v-next-1") is False
    assert ("gemini", "gemini-3-flash-preview") in get_verified_models()


def test_live_vs_manual_ranking_tab_isolation(tmp_path: Path, monkeypatch) -> None:
    """Automatic Live Rankings (Tab 5) and Manual Comparison Rankings (Tab 6) stay strictly isolated."""
    db_file = tmp_path / "visforge_modes.db"
    monkeypatch.setenv("VISFORGE_DB_PATH", str(db_file))
    monkeypatch.setattr(app_module, "OUTPUT_ROOT", tmp_path / "batches")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    client = TestClient(app_module.app)
    r_gen = client.post(
        "/api/generate",
        json={"seed": 31, "count": 2, "families": ["financial_chart", "spatial_grid"], "difficulties": ["easy"]},
    )
    assert r_gen.status_code == 200
    bid = r_gen.json()["batch_id"]

    # Manual benchmark writes ONLY to manual_* and leaves live rankings empty
    r_manual = client.post("/api/evaluate", json={"batch_id": bid, "models": ["heuristic-baseline"]})
    assert r_manual.status_code == 200
    assert (tmp_path / "batches" / bid / "manual_ranking_history.json").exists()
    assert (tmp_path / "batches" / bid / "manual_benchmark_report.json").exists()
    assert not (tmp_path / "batches" / bid / "live_ranking_history.json").exists()

    r_live_empty = client.get(f"/api/batches/{bid}/rankings?mode=live")
    assert r_live_empty.status_code == 200
    assert r_live_empty.json()["history"] == []

    r_man_1 = client.get(f"/api/batches/{bid}/rankings?mode=manual")
    assert r_man_1.status_code == 200
    assert len(r_man_1.json()["history"]) == 1

    # Stream Auto-Pilot cycle writes ONLY to live_* and never overwrites manual history
    r_stream = client.post(
        f"/api/batches/{bid}/stream-eval",
        json={"auto_eval": True, "models": [{"provider": "offline", "model_id": "heuristic-baseline"}]},
    )
    assert r_stream.status_code == 200
    assert (tmp_path / "batches" / bid / "live_ranking_history.json").exists()
    assert (tmp_path / "batches" / bid / "live_benchmark_report.json").exists()

    r_live_1 = client.get(f"/api/batches/{bid}/rankings?mode=live")
    assert r_live_1.status_code == 200
    assert len(r_live_1.json()["history"]) == 1
    assert r_live_1.json()["latest"]["trigger"] == "stream_cycle"

    r_man_still = client.get(f"/api/batches/{bid}/rankings?mode=manual")
    assert len(r_man_still.json()["history"]) == 1
    assert r_man_still.json()["latest"]["trigger"] == "initial_eval"

    # Scoped manual reset keeps live rankings intact
    r_reset_man = client.post(f"/api/batches/{bid}/reset-eval", json={"scope": "manual"})
    assert r_reset_man.status_code == 200
    assert client.get(f"/api/batches/{bid}/rankings?mode=manual").json()["history"] == []
    assert len(client.get(f"/api/batches/{bid}/rankings?mode=live").json()["history"]) == 1


def test_reasoning_answer_extraction_and_rate_limit_retry(tmp_path: Path, monkeypatch) -> None:
    """Verify <think> stripping, 'The answer is X' extraction, 429 3s retry, and SiliconFlow .com->.cn fallback."""
    from types import SimpleNamespace
    from factory import evaluator as ev_mod
    from factory.generators import GENERATOR_REGISTRY
    from factory.schemas import ModelSpec, TaskPackage

    assert ev_mod.normalize_answer("<think>Counting rows... 18+24=42</think>\nThe answer is 42.", "number") == "42"
    assert ev_mod.normalize_answer("<think>Inspecting edges</think>\n**Final Answer: GW-2**", "string") == "GW-2"
    assert ev_mod.normalize_answer("<reasoning>Delta</reasoning>\n-6", "number") == "-6"

    gen_fn = GENERATOR_REGISTRY[VisualFamily.spatial_grid]
    gt, qa, img = gen_fn(seed=5, difficulty=Difficulty.easy, task_id="reason_test")
    img_path = tmp_path / "reason_test.png"
    img.save(img_path, format="PNG")
    pkg = TaskPackage(
        task_id="reason_test",
        family=VisualFamily.spatial_grid,
        difficulty=Difficulty.easy,
        seed=5,
        attempts=1,
        image_path=str(img_path),
        ground_truth=gt,
        qa=qa,
        validation=validate_task(img_path, gt, qa),
    )

    sleeps: list[float] = []
    monkeypatch.setattr(ev_mod.time, "sleep", lambda sec: sleeps.append(sec))

    import openai as openai_mod

    attempts: list[str] = []

    class _FakeCompletions:
        def __init__(self, base_url: str | None) -> None:
            self._base_url = base_url or ""

        def create(self, **kwargs):
            attempts.append(self._base_url)
            # Fail once on .com with 429, fail second attempt on .com with connection error, succeed on .cn!
            if "siliconflow.com" in self._base_url and len(attempts) == 1:
                raise RuntimeError("Error code: 429 - Too Many Requests")
            if "siliconflow.com" in self._base_url:
                raise RuntimeError("Connection reset on .com")
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=f"<think>Checking target</think>\nThe answer is {qa.answer}.")
                    )
                ]
            )

    class _FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=_FakeCompletions(kwargs.get("base_url")))

    monkeypatch.setattr(openai_mod, "OpenAI", _FakeOpenAI)

    res = ev_mod._eval_single(
        ModelSpec(provider="siliconflow", model_id="Qwen/Qwen2.5-VL-72B-Instruct"),
        pkg,
        keys={"siliconflow": "test-sf-key"},
        openai_base_url=None,
    )
    assert res.status == "ok"
    assert res.is_correct is True
    assert sleeps == [0.4]
    assert any("siliconflow.com" in u for u in attempts)
    assert any("siliconflow.cn" in u for u in attempts)


def test_15min_discovery_window_and_sync_to_ready(tmp_path: Path, monkeypatch) -> None:
    """Verify /discovery-window records snapshots, stream-eval sync_to_ready=True tracks only Ready models, and Tab 5 stays in sync."""
    from types import SimpleNamespace
    import httpx
    from google import genai as genai_mod
    from factory import evaluator as ev_mod
    from factory.db import save_verified_models

    db_file = tmp_path / "visforge_window.db"
    monkeypatch.setenv("VISFORGE_DB_PATH", str(db_file))
    monkeypatch.setattr(app_module, "OUTPUT_ROOT", tmp_path / "batches")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    for k in ("OPENROUTER_API_KEY", "NVIDIA_API_KEY", "SILICONFLOW_API_KEY", "ZHIPU_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    class _FakeGetResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    def _fake_get(url: str, *args, **kwargs):
        if "generativelanguage.googleapis.com" in url:
            return _FakeGetResp(
                {
                    "models": [
                        {
                            "name": "models/gemini-3-flash-preview",
                            "displayName": "Gemini 3 Flash Preview",
                            "supportedGenerationMethods": ["generateContent"],
                        }
                    ]
                }
            )
        if "openrouter.ai" in url or "integrate.api.nvidia.com" in url:
            return _FakeGetResp({"data": []})
        raise AssertionError(f"Unexpected GET URL: {url}")

    class _FakeGenaiModels:
        def generate_content(self, model: str, contents):
            if model == "gemini-3-flash-preview":
                return SimpleNamespace(text="1")
            raise RuntimeError("404 NOT_FOUND")

    class _FakeGenaiClient:
        def __init__(self, api_key: str, http_options=None) -> None:
            self.models = _FakeGenaiModels()

    monkeypatch.setattr(httpx, "get", _fake_get)
    monkeypatch.setattr(genai_mod, "Client", _FakeGenaiClient)

    try:
        client = TestClient(app_module.app)
        r_gen = client.post(
            "/api/generate",
            json={"seed": 41, "count": 2, "families": ["spatial_grid"], "difficulties": ["easy"]},
        )
        assert r_gen.status_code == 200
        bid = r_gen.json()["batch_id"]

        # 1. Run 15-minute discovery window cycle
        r_win = client.post(
            f"/api/batches/{bid}/discovery-window",
            json={"force_reprobe": True},
        )
        assert r_win.status_code == 200
        win_data = r_win.json()
        snap = win_data["window_snapshot"]
        assert snap["window_id"] == 1
        active_ids = {m["model_id"] for m in snap["active_ready_models"]}
        assert "gemini-3-flash-preview" in active_ids
        assert "heuristic-baseline" in active_ids
        assert "gemini-3.8-flash" not in active_ids
        assert set(win_data["benchmark_summary"]["models"]) == active_ids

        # 2. If a previously Ready model loses readiness, stream-eval(sync_to_ready=True) drops it from Tab 5!
        save_verified_models(
            [{"provider": "gemini", "model_id": "gemini-3-flash-preview", "ready": False, "status_reason": "Quota 0"}],
            db_path=db_file,
        )
        r_se = client.post(
            f"/api/batches/{bid}/stream-eval",
            json={"auto_eval": True, "sync_to_ready": True},
        )
        assert r_se.status_code == 200
        se_data = r_se.json()
        assert se_data["benchmark_summary"]["models"] == ["heuristic-baseline"]
        # Window #1 historical record remains preserved!
        r_hist = client.get(f"/api/batches/{bid}/discovery-windows")
        assert r_hist.status_code == 200
        assert len(r_hist.json()["windows"]) == 1
    finally:
        ev_mod._DISCOVERED_MODELS_CACHE.clear()


def test_two_phase_autonomous_prep_and_equal_eval_step(tmp_path: Path, monkeypatch) -> None:
    """Phase 1 generates a stratified batch + locks Ready models; Phase 2 grades ALL locked models on identical task chunks."""
    import copy
    from types import SimpleNamespace
    import httpx
    from google import genai as genai_mod
    from factory import evaluator as ev_mod

    db_file = tmp_path / "visforge_autonomous.db"
    monkeypatch.setenv("VISFORGE_DB_PATH", str(db_file))
    monkeypatch.setattr(app_module, "OUTPUT_ROOT", tmp_path / "batches")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    for k in ("OPENROUTER_API_KEY", "NVIDIA_API_KEY", "SILICONFLOW_API_KEY", "ZHIPU_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    orig_state = copy.deepcopy(app_module._AUTONOMOUS_STATE)
    ev_mod._DISCOVERED_MODELS_CACHE.clear()

    class _FakeGetResp:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    def _fake_get(url: str, *args, **kwargs):
        if "generativelanguage.googleapis.com" in url:
            return _FakeGetResp(
                {
                    "models": [
                        {
                            "name": "models/gemini-3-flash-preview",
                            "displayName": "Gemini 3 Flash Preview",
                            "supportedGenerationMethods": ["generateContent"],
                        }
                    ]
                }
            )
        if "openrouter.ai" in url or "integrate.api.nvidia.com" in url:
            return _FakeGetResp({"data": []})
        raise AssertionError(f"Unexpected GET URL: {url}")

    class _FakeGenaiModels:
        def generate_content(self, model: str, contents):
            if model == "gemini-3-flash-preview":
                return SimpleNamespace(text="1")
            raise RuntimeError("404 NOT_FOUND")

    class _FakeGenaiClient:
        def __init__(self, api_key: str, http_options=None) -> None:
            self.models = _FakeGenaiModels()

    monkeypatch.setattr(httpx, "get", _fake_get)
    monkeypatch.setattr(genai_mod, "Client", _FakeGenaiClient)

    try:
        client = TestClient(app_module.app)

        # Phase 1: Prep (count=11 -> stratified across all 11 families, synchronous for test determinism)
        r_prep = client.post(
            "/api/autonomous/prep",
            json={"count": 11, "seed": 99, "difficulties": ["medium"], "force_reprobe": True, "background": False},
        )
        assert r_prep.status_code == 200
        prep = r_prep.json()
        assert prep["prep_status"] == "ready"
        assert prep["total_tasks"] == 11
        assert prep["tasks_generated"] == 11
        bid = prep["batch_id"]
        locked = prep["locked_models"]
        locked_ids = [m["model_id"] for m in locked]
        assert "gemini-3-flash-preview" in locked_ids
        assert "heuristic-baseline" in locked_ids
        assert len(prep["manifest"]["tasks"]) == 11
        assert len({t["family"] for t in prep["manifest"]["tasks"]}) == 11

        r_status = client.get("/api/autonomous/status")
        assert r_status.status_code == 200
        assert r_status.json()["batch_id"] == bid
        assert r_status.json()["evaluated_count"] == 0

        # Phase 2 Step 1: evaluate first 6 tasks simultaneously across ALL locked models
        r_step1 = client.post(
            "/api/autonomous/eval-step",
            json={"batch_id": bid, "chunk_size": 6},
        )
        assert r_step1.status_code == 200
        step1 = r_step1.json()
        assert len(step1["chunk_evaluated"]) == 6
        assert step1["evaluated_count"] == 6
        assert step1["remaining_count"] == 5
        assert step1["is_complete"] is False
        # Strict equal-denominator invariant across all locked models
        summaries_1 = {s["model"]: s for s in step1["benchmark_summary"]["model_summaries"]}
        assert set(summaries_1.keys()) == set(locked_ids)
        for m in locked_ids:
            assert summaries_1[m]["total_count"] == 6

        # Phase 2 Step 2: evaluate remaining 5 tasks -> completes 11/11 equal denominator
        r_step2 = client.post(
            "/api/autonomous/eval-step",
            json={"batch_id": bid, "chunk_size": 6},
        )
        assert r_step2.status_code == 200
        step2 = r_step2.json()
        assert len(step2["chunk_evaluated"]) == 5
        assert step2["evaluated_count"] == 11
        assert step2["remaining_count"] == 0
        assert step2["is_complete"] is True
        summaries_2 = {s["model"]: s for s in step2["benchmark_summary"]["model_summaries"]}
        for m in locked_ids:
            assert summaries_2[m]["total_count"] == 11

        # Verify Bot Q&A routes to the 4 updated tab IDs (inspector, hub, results, ranking)
        assert client.post("/api/bot/ask", json={"question": "How many tasks passed validation?", "active_batch_id": bid}).json()["suggested_tab"] == "inspector"
        assert client.post("/api/bot/ask", json={"question": "Which family is hardest?", "active_batch_id": bid}).json()["suggested_tab"] == "results"
        assert client.post("/api/bot/ask", json={"question": "Who is #1 on the leaderboard?", "active_batch_id": bid}).json()["suggested_tab"] == "ranking"
        assert client.post("/api/bot/ask", json={"question": "What is OpenRouter's rank?", "active_batch_id": bid}).json()["suggested_tab"] == "hub"
    finally:
        with app_module._AUTONOMOUS_LOCK:
            app_module._AUTONOMOUS_STATE.clear()
            app_module._AUTONOMOUS_STATE.update(orig_state)
        ev_mod._DISCOVERED_MODELS_CACHE.clear()


def test_three_stage_autonomous_cycle_persistent_phase_and_manual_creator(tmp_path: Path, monkeypatch) -> None:
    """Verify 3-stage cycle (Generate -> Upload 50/50 -> Collect & Rank), persistent Phase #N, Cycle N-1 ONLY, manual task creators, extra keys & cycle export."""
    import copy
    import csv
    from PIL import Image
    from factory import evaluator as ev_mod
    from factory.db import get_cycle_counter
    from factory.pipeline import MANUAL_BATCH_ID

    db_file = tmp_path / "visforge_3stage.db"
    monkeypatch.setenv("VISFORGE_DB_PATH", str(db_file))
    monkeypatch.setattr(app_module, "OUTPUT_ROOT", tmp_path / "batches")
    for k in ("GEMINI_API_KEY", "OPENROUTER_API_KEY", "NVIDIA_API_KEY", "SILICONFLOW_API_KEY", "ZHIPU_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    orig_state = copy.deepcopy(app_module._AUTONOMOUS_STATE)
    ev_mod._DISCOVERED_MODELS_CACHE.clear()

    try:
        client = TestClient(app_module.app)

        # Extra API key persistence
        r_key = client.post("/api/config/keys", json={"api_keys": {"custom_mistral_free": "extra-secret-123"}})
        assert r_key.status_code == 200
        extras = {e["provider"] for e in r_key.json().get("extra_keys", [])}
        assert "custom_mistral_free" in extras

        # Manual Prompt-to-Visual creator (isolated in manual_custom_tasks)
        r_mp = client.post(
            "/api/tasks/manual-prompt",
            json={"prompt": "Q4 hospital telemetry ICU heart monitor spike", "difficulty": "medium"},
        )
        assert r_mp.status_code == 200
        mp = r_mp.json()
        assert mp["batch_id"] == MANUAL_BATCH_ID
        assert mp["task"]["family"] == "medical_monitor"
        assert mp["task"]["validation"]["passed"] is True

        # Manual Image Upload creator (isolated in manual_custom_tasks)
        img_buf = io.BytesIO()
        Image.new("RGB", (640, 480), color=(30, 41, 59)).save(img_buf, format="PNG")
        img_buf.seek(0)
        r_mu = client.post(
            "/api/tasks/manual-upload",
            files={"image": ("probe.png", img_buf, "image/png")},
            data={"question": "What color is the panel?", "expected_answer": "slate"},
        )
        assert r_mu.status_code == 200
        mu = r_mu.json()
        assert mu["batch_id"] == MANUAL_BATCH_ID
        assert mu["task"]["qa"]["answer"] == "slate"

        # 3 sequential autonomous cycles verifying persistent Phase #N + Cycle N-1 ONLY
        # (use count=3 per cycle in test for speed; stage 1 default in production is 50)
        batch_ids = []
        for expected_phase in (1, 2, 3):
            r1 = client.post(
                "/api/autonomous/prep",
                json={"count": 3, "force_reprobe": False, "background": False},
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["phase_number"] == expected_phase
            assert get_cycle_counter(db_path=db_file) == expected_phase
            bid = d1["batch_id"]
            assert bid != MANUAL_BATCH_ID
            batch_ids.append(bid)

            # Stage 2: Upload 100% of batch tasks to every active model
            r2 = client.post(
                "/api/autonomous/upload",
                json={"batch_id": bid, "background": False},
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["upload_status"] == "done"
            for m_id, p_info in d2["upload_progress"].items():
                assert p_info["uploaded"] == 3
                assert p_info["total"] == 3

            # Stage 3: Collect & Rank
            r3 = client.post(
                "/api/autonomous/collect",
                json={"batch_id": bid},
            )
            assert r3.status_code == 200
            d3 = r3.json()
            assert d3["current_cycle_ranking"]["phase_number"] == expected_phase
            assert len(d3["cycle_trend_history"]) == expected_phase
            if expected_phase == 1:
                assert d3["previous_cycle_ranking"] is None
            else:
                # Previous Cycle Ranking strictly holds Cycle N-1 ONLY
                assert d3["previous_cycle_ranking"]["phase_number"] == expected_phase - 1

        # Unique batch seeds generated across cycles
        assert len(set(batch_ids)) == 3
        # Persistent cycle_counter remains 3 in SQLite even if in-memory state cleared (server restart simulation)
        assert get_cycle_counter(db_path=db_file) == 3

        # Cycle export JSON & CSV + Multi-page Tasks PDF & Results PDF
        rj = client.get(f"/api/batches/{batch_ids[-1]}/cycle-export?format=json")
        assert rj.status_code == 200
        assert len(rj.json()["questions"]) == 3

        rc = client.get(f"/api/batches/{batch_ids[-1]}/cycle-export?format=csv")
        assert rc.status_code == 200
        rows = list(csv.reader(io.StringIO(rc.text)))
        assert len(rows) == 4  # header + 3 tasks

        rt_pdf = client.get(f"/api/batches/{batch_ids[-1]}/export-tasks-pdf")
        assert rt_pdf.status_code == 200
        assert rt_pdf.headers["content-type"].startswith("application/pdf")
        assert rt_pdf.content.startswith(b"%PDF-")

        rr_pdf = client.get(f"/api/batches/{batch_ids[-1]}/export-results-pdf")
        assert rr_pdf.status_code == 200
        assert rr_pdf.headers["content-type"].startswith("application/pdf")
        assert rr_pdf.content.startswith(b"%PDF-")

        # 25/25 Scoring Fairness: partial timeouts/errors use total_count as denominator, NOT answered_count
        # Verifies: 15 correct / 25 total (10 errors) == 60.0%, NOT 100%
        from factory.schemas import ModelSpec
        fair_pkg = app_module.load_task_package(batch_ids[-1], "task_001", output_root=tmp_path / "batches")
        # Build 25 results: 15 correct, 10 timeout errors
        r_partial_25: list[ev_mod.EvalResult] = []
        for i in range(15):
            r_partial_25.append(ev_mod.EvalResult(
                task_id=f"fair_{i:03d}", model="fair-vlm-25", provider="gemini",
                family=fair_pkg.family, difficulty=fair_pkg.difficulty, question_type=fair_pkg.qa.question_type,
                question=fair_pkg.qa.question, expected_answer=fair_pkg.qa.answer,
                model_answer=fair_pkg.qa.answer, normalized_expected=fair_pkg.qa.answer,
                normalized_model=fair_pkg.qa.answer, is_correct=True,
                is_adversarial_failure=False, status="ok", latency_ms=800.0,
                reasoning_steps=[], raw_response=fair_pkg.qa.answer,
            ))
        for i in range(15, 25):
            r_partial_25.append(ev_mod.EvalResult(
                task_id=f"fair_{i:03d}", model="fair-vlm-25", provider="gemini",
                family=fair_pkg.family, difficulty=fair_pkg.difficulty, question_type=fair_pkg.qa.question_type,
                question=fair_pkg.qa.question, expected_answer=fair_pkg.qa.answer,
                model_answer="ERROR: timeout", normalized_expected=fair_pkg.qa.answer,
                normalized_model="", is_correct=False,
                is_adversarial_failure=False, status="error", latency_ms=35000.0,
                reasoning_steps=[], raw_response="", error="timeout",
            ))
        fair_sum_25 = ev_mod._build_and_save_benchmark_summary(
            batch_id=batch_ids[-1],
            specs=[ModelSpec(provider="gemini", model_id="fair-vlm-25")],
            packages=[fair_pkg],
            results=r_partial_25,
            output_root=tmp_path / "batches",
            mode="manual",
        )
        ms_25 = fair_sum_25.model_summaries[0]
        assert ms_25.correct_count == 15, f"expected 15 correct, got {ms_25.correct_count}"
        assert ms_25.total_count == 25, f"expected 25 total, got {ms_25.total_count}"
        assert ms_25.error_count == 10, f"expected 10 errors, got {ms_25.error_count}"
        assert ms_25.accuracy == 60.0, f"15/25 must equal 60.0%, got {ms_25.accuracy}%"

        # Legacy 2-result fairness test (1/2 = 50.0%)
        r_partial = [
            ev_mod.EvalResult(
                task_id="task_001", model="partial-vlm", provider="gemini",
                family=fair_pkg.family, difficulty=fair_pkg.difficulty, question_type=fair_pkg.qa.question_type,
                question=fair_pkg.qa.question, expected_answer=fair_pkg.qa.answer,
                model_answer=fair_pkg.qa.answer, normalized_expected=fair_pkg.qa.answer,
                normalized_model=fair_pkg.qa.answer, is_correct=True,
                is_adversarial_failure=False, status="ok", latency_ms=100.0,
                reasoning_steps=[], raw_response=fair_pkg.qa.answer,
            ),
            ev_mod.EvalResult(
                task_id="task_002", model="partial-vlm", provider="gemini",
                family=fair_pkg.family, difficulty=fair_pkg.difficulty, question_type=fair_pkg.qa.question_type,
                question=fair_pkg.qa.question, expected_answer=fair_pkg.qa.answer,
                model_answer="ERROR: timeout", normalized_expected=fair_pkg.qa.answer,
                normalized_model="", is_correct=False,
                is_adversarial_failure=False, status="error", latency_ms=25000.0,
                reasoning_steps=[], raw_response="", error="timeout",
            ),
        ]
        fair_sum = ev_mod._build_and_save_benchmark_summary(
            batch_id=batch_ids[-1],
            specs=[ModelSpec(provider="gemini", model_id="partial-vlm")],
            packages=[fair_pkg],
            results=r_partial,
            output_root=tmp_path / "batches",
            mode="manual",
        )
        assert fair_sum.model_summaries[0].correct_count == 1
        assert fair_sum.model_summaries[0].answered_count == 1
        assert fair_sum.model_summaries[0].total_count == 2
        assert fair_sum.model_summaries[0].accuracy == 50.0

        # Fast in-memory 960px JPEG payload compression preserves disk PNG resolution
        sample_png = tmp_path / "batches" / batch_ids[-1] / "task_001" / "image.png"
        jpg_bytes, mime = ev_mod._encode_fast_image_bytes(sample_png)
        assert mime == "image/jpeg"
        assert Image.open(io.BytesIO(jpg_bytes)).width == 960
        assert Image.open(sample_png).width >= 1000

        # Nova Graph Analysis, Speed & Summary queries
        r_graph = client.post("/api/bot/ask", json={"question": "Analyze the ranking graph", "active_batch_id": batch_ids[-1]})
        assert r_graph.status_code == 200
        assert r_graph.json()["suggested_tab"] == "ranking"
        assert "Evaluation Summary" in r_graph.json()["answer"]

        r_fast = client.post("/api/bot/ask", json={"question": "Which model is fastest?", "active_batch_id": batch_ids[-1]})
        assert r_fast.status_code == 200
        assert r_fast.json()["suggested_tab"] == "results"
        assert "heuristic-baseline" in r_fast.json()["answer"]

        r_sum = client.post("/api/bot/ask", json={"question": "Summarize the evaluation results", "active_batch_id": batch_ids[-1]})
        assert r_sum.status_code == 200
        assert r_sum.json()["suggested_tab"] == "results"
    finally:
        with app_module._AUTONOMOUS_LOCK:
            app_module._AUTONOMOUS_STATE.clear()
            app_module._AUTONOMOUS_STATE.update(orig_state)
        ev_mod._DISCOVERED_MODELS_CACHE.clear()
