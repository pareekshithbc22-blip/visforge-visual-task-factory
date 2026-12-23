"""Tests for the Red-Team Agent, skill map, pause/resume, human challenge and the reproducible baseline."""

from __future__ import annotations

import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

import app as app_module
from factory import agent as agent_module
from factory.agent import RedTeamRun, families_in_goal, parse_plan, wilson_interval
from factory.evaluator import evaluate_batch
from factory.pipeline import list_batches, run_batch_pipeline
from factory.schemas import ModelSpec, TaskConfig, VisualFamily

BASELINE = ModelSpec(provider="offline", model_id="heuristic-baseline")
# Pillow-drawn families: fast and stable on every operating system
FAST_GOAL = "Test spatial grid, invoice, traffic, retail and kanban skills"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(agent_module, "_CURRENT", None)
    return TestClient(app_module.app)


def _mission(tmp_path, **kw):
    run = RedTeamRun(goal=FAST_GOAL, target=BASELINE, output_root=tmp_path, seed=5, **{"rounds": 4, "tasks_per_round": 4, **kw})
    run.run()
    return run.snapshot()


def test_wilson_interval_known_values():
    assert wilson_interval(0, 0) == (0.0, 100.0)
    low, high = wilson_interval(5, 10)
    assert (low, high) == (23.7, 76.3)
    assert wilson_interval(10, 10)[1] == 100.0 and wilson_interval(10, 10)[0] > 70


def test_plan_validation_rejects_bad_plans():
    ok = parse_plan('<think>x</think>```json\n{"tool":"probe","families":["visual_3d","nope"],"difficulty":"hard","thought":"t"}\n```')
    assert ok["families"] == ["visual_3d"] and ok["difficulty"] == "hard"
    for bad in ("", "[]", '{"tool":"delete_everything"}', '{"tool":"probe","families":["nope"],"difficulty":"easy"}'):
        with pytest.raises(ValueError):
            parse_plan(bad)


def test_goal_focus():
    assert families_in_goal("Is it bad at circuits and invoices?") == ["circuit_schematic", "invoice_doc"]
    assert families_in_goal("Find the weakest skill") == []


def test_mission_adapts_and_reports_only_graded_numbers(tmp_path):
    m = _mission(tmp_path)
    assert m["status"] == "done"
    plans = [s for s in m["steps"] if s["kind"] == "plan"]
    assert plans and all(p["source"] == "built-in rules" for p in plans)
    asked = [i for s in m["steps"] if s["kind"] == "learn" and "again" not in s["title"] for i in s.get("items", [])]
    assert m["report"]["asked"] == sum(1 for i in asked if i["outcome"] != "error")
    assert m["report"]["correct"] == sum(1 for i in asked if i["outcome"] == "right")
    assert {i["family"] for i in asked} <= set(families_in_goal(FAST_GOAL))
    assert m["report"]["simulated"] is True
    # agent images never show up as a normal cycle batch
    assert list_batches(output_root=tmp_path) == []
    # the next mission remembers this one
    again = _mission(tmp_path, rounds=2)
    assert again["steps"][0]["title"].startswith("Remembered")


def test_llm_planner_is_used_and_falls_back(tmp_path, monkeypatch):
    planner = ModelSpec(provider="gemini", model_id="planner-x")
    monkeypatch.setattr(
        agent_module, "_call_planner_llm",
        lambda *_a: '{"thought":"Look at invoices.","tool":"probe","families":["invoice_doc"],"difficulty":"easy"}',
    )
    m = _mission(tmp_path, rounds=2, planner=planner)
    assert all(s["source"] == "planner-x" for s in m["steps"] if s["kind"] == "plan")
    assert [r["family"] for r in m["evidence"]] == ["invoice_doc"]

    monkeypatch.setattr(agent_module, "_call_planner_llm", lambda *_a: "sorry, no")
    m = _mission(tmp_path, rounds=3, planner=planner)
    assert m["status"] == "done"
    assert all(s["source"] == "built-in rules" for s in m["steps"] if s["kind"] == "plan")
    assert sum(1 for s in m["steps"] if s["kind"] == "note") == 2


def test_silent_model_is_not_reported_as_weak(tmp_path):
    run = RedTeamRun(goal=FAST_GOAL, target=ModelSpec(provider="zhipu", model_id="glm-x"), output_root=tmp_path, rounds=5, tasks_per_round=3, seed=1)
    run.keys = {}
    run.run()
    m = run.snapshot()
    assert m["report"]["asked"] == 0 and m["report"]["verdict"].startswith("No conclusion")
    assert m["round"] == 2


def test_agent_api(client, tmp_path):
    assert client.get("/api/agent/status").json() == {"mission": None}
    bad = client.post("/api/agent/start", json={"model": {"provider": "gemini", "model_id": "not-ready"}})
    assert bad.status_code == 400
    r = client.post("/api/agent/start", json={"goal": FAST_GOAL, "model": BASELINE.model_dump(), "rounds": 2, "tasks_per_round": 3})
    assert r.status_code == 200
    rid = r.json()["run_id"]
    for _ in range(300):
        m = client.get("/api/agent/status").json()["mission"]
        if m["finished_at"]:
            break
        __import__("time").sleep(0.1)
    assert m["status"] == "done"
    item = next(i for s in m["steps"] for i in s.get("items", []))
    assert client.get(f"/api/agent/images/{item['batch_id']}/{item['task_id']}").headers["content-type"] == "image/png"
    assert client.get("/api/agent/images/..%2F..%2Fx/task_001").status_code == 404
    assert client.get("/api/agent/missions").json()["missions"][0]["run_id"] == rid
    rep = client.get(f"/api/agent/missions/{rid}/report")
    assert "simulated baseline" in rep.text and "Evidence by skill" in rep.text
    assert client.get("/api/agent/missions/zzz").status_code == 404
    # targeted agent questions stay out of the skill map
    assert client.get("/api/insights/skills").json()["models"] == []


def test_skill_map_and_human_round(client, tmp_path):
    fams = [VisualFamily.invoice_doc, VisualFamily.kanban_board]
    batch = run_batch_pipeline(TaskConfig(seed=3, count=6, families=fams), output_root=tmp_path)
    evaluate_batch(batch.batch_id, models=["heuristic-baseline"], output_root=tmp_path, max_tasks=None)
    skills = client.get("/api/insights/skills").json()
    row = skills["models"][0]
    assert row["simulated"] and row["asked"] == batch.passed_count == sum(c["asked"] for c in row["families"].values())
    assert all(c["low"] <= c["accuracy"] <= c["high"] for c in row["families"].values())

    rnd = client.get("/api/human/round?count=3").json()
    assert len(rnd["tasks"]) == 3 and "answer" not in rnd["tasks"][0]
    truth = {t.task_id: t.answer for t in batch.tasks}
    tid = rnd["tasks"][0]["task_id"]
    ok = client.post("/api/human/answer", json={"batch_id": rnd["batch_id"], "task_id": tid, "answer": truth[tid]}).json()
    assert ok["correct"] is True and ok["models"][0]["model"] == "heuristic-baseline"
    no = client.post("/api/human/answer", json={"batch_id": rnd["batch_id"], "task_id": tid, "answer": "zzz"}).json()
    assert no["correct"] is False and no["score"] == {"asked": 2, "correct": 1}
    assert client.post("/api/human/answer", json={"batch_id": "../x", "task_id": tid, "answer": "1"}).status_code == 404


def test_pause_freezes_countdown(client, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(app_module.time, "time", lambda: clock[0])
    monkeypatch.setitem(app_module._AUTONOMOUS_STATE, "stage_started_at", 1000.0)
    monkeypatch.setitem(app_module._AUTONOMOUS_STATE, "stage_duration_sec", 180)
    monkeypatch.setitem(app_module._AUTONOMOUS_STATE, "paused", False)
    monkeypatch.setitem(app_module._AUTONOMOUS_STATE, "paused_at", None)
    left = lambda: client.get("/api/autonomous/status").json()["stage_countdown_sec"]
    clock[0] += 30
    assert client.post("/api/autonomous/pause", json={"paused": True}).json()["paused"] is True
    clock[0] += 500
    assert left() == 150
    assert client.post("/api/autonomous/pause", json={"paused": False}).json()["paused"] is False
    clock[0] += 10
    assert left() == 140


def test_baseline_is_the_same_in_every_process(tmp_path):
    code = (
        "from pathlib import Path\n"
        "from factory.pipeline import run_batch_pipeline\n"
        "from factory.evaluator import evaluate_batch\n"
        "from factory.schemas import TaskConfig, VisualFamily\n"
        "import sys\n"
        "b = run_batch_pipeline(TaskConfig(seed=9, count=6, families=[VisualFamily.kanban_board, VisualFamily.invoice_doc]), output_root=Path(sys.argv[1]))\n"
        "s = evaluate_batch(b.batch_id, output_root=Path(sys.argv[1]), max_tasks=None)\n"
        "print([r.model_answer for r in s.results])\n"
    )
    outs = []
    for seed in ("1", "2"):
        import os

        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": "."}
        outs.append(subprocess.run([sys.executable, "-c", code, str(tmp_path / seed)], capture_output=True, text=True, env=env, check=True).stdout)
    assert outs[0] == outs[1] and len(outs[0]) > 10
