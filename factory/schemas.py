"""Pydantic schemas defining VisForge data contracts."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class VisualFamily(str, Enum):
    financial_chart = "financial_chart"
    topology_graph = "topology_graph"
    spatial_grid = "spatial_grid"
    visual_3d = "visual_3d"
    circuit_schematic = "circuit_schematic"
    medical_monitor = "medical_monitor"
    blueprint_cad = "blueprint_cad"
    invoice_doc = "invoice_doc"
    traffic_scene = "traffic_scene"
    retail_shelf = "retail_shelf"
    kanban_board = "kanban_board"


class Difficulty(str, Enum):
    easy = "easy"
    medium = "medium"
    hard = "hard"


class TaskConfig(BaseModel):
    seed: int = Field(default=42, description="Deterministic root seed for generation.")
    count: int = Field(default=33, ge=1, le=200, description="Number of tasks to generate.")
    families: list[VisualFamily] = Field(
        default_factory=lambda: list(VisualFamily)
    )
    difficulties: list[Difficulty] = Field(
        default_factory=lambda: [
            Difficulty.easy,
            Difficulty.medium,
            Difficulty.hard,
        ]
    )
    dense_mode: bool = Field(
        default=False,
        description="Enable dense adversarial mode with higher visual complexity and tighter layouts.",
    )


class BoundingBox(BaseModel):
    """Axis-aligned pixel bounding box in top-left image coordinates (0, 0) -> (W, H)."""

    label: str
    x0: float
    y0: float
    x1: float
    y1: float
    kind: str = "text"
    check_overlap: bool = True


class GroundTruth(BaseModel):
    task_id: str
    family: VisualFamily
    difficulty: Difficulty
    seed: int
    layout_attempt: int = 0
    title: str
    image_width: int
    image_height: int
    entities: list[str]
    data: dict[str, Any]
    bounding_boxes: list[BoundingBox] = Field(default_factory=list)


class QAPair(BaseModel):
    task_id: str
    family: VisualFamily
    difficulty: Difficulty
    question_type: str
    question: str
    answer: str
    answer_type: str = "string"  # "number" | "string" | "list"
    unit: str = ""
    tolerance: float = 0.0
    reasoning_steps: list[str]
    referenced_entities: list[str]


class ValidationCheck(BaseModel):
    name: str
    passed: bool
    score: float
    details: str


class ValidationReport(BaseModel):
    task_id: str
    passed: bool
    checks: list[ValidationCheck]
    failure_reasons: list[str] = Field(default_factory=list)
    resolution: list[int] = Field(default_factory=list)
    contrast_std: float = 0.0
    overlap_count: int = 0
    missing_entities: list[str] = Field(default_factory=list)


class TaskPackage(BaseModel):
    task_id: str
    family: VisualFamily
    difficulty: Difficulty
    seed: int
    attempts: int
    ground_truth: GroundTruth
    qa: QAPair
    validation: ValidationReport
    image_path: str


class BatchTaskSummary(BaseModel):
    task_id: str
    family: VisualFamily
    difficulty: Difficulty
    seed: int
    attempts: int
    passed: bool
    question_type: str
    question: str
    answer: str
    overlap_count: int
    contrast_std: float
    resolution: list[int]


class BatchManifest(BaseModel):
    batch_id: str
    created_at: str
    config: TaskConfig
    config_hash: str
    total_requested: int
    passed_count: int
    failed_count: int
    total_retries: int
    pass_rate: float
    family_counts: dict[str, int]
    difficulty_counts: dict[str, int]
    tasks: list[BatchTaskSummary]


class ModelSpec(BaseModel):
    provider: str = Field(
        description="Provider key: gemini, openrouter, nvidia, siliconflow, zhipu, offline"
    )
    model_id: str = Field(description="Exact model identifier for the provider.")
    label: str | None = None


class EvalRequest(BaseModel):
    batch_id: str
    models: list[str | ModelSpec] = Field(default_factory=lambda: ["heuristic-baseline"])
    api_keys: dict[str, str] = Field(default_factory=dict)
    gemini_api_key: str | None = None
    openrouter_api_key: str | None = None
    groq_api_key: str | None = None
    openai_base_url: str | None = None
    openai_model: str = "openrouter/free"
    max_tasks: int | None = 11


class StreamAppendRequest(BaseModel):
    count: int = Field(default=1, ge=1, le=20)
    families: list[VisualFamily] | None = None
    difficulties: list[Difficulty] | None = None
    dense_mode: bool | None = None


class StreamEvalRequest(BaseModel):
    families: list[VisualFamily] | None = None
    difficulties: list[Difficulty] | None = None
    dense_mode: bool | None = None
    auto_eval: bool = True
    models: list[str | ModelSpec] | None = None
    sync_to_ready: bool = False
    api_keys: dict[str, str] = Field(default_factory=dict)
    openai_base_url: str | None = None


class DiscoveryWindowRequest(BaseModel):
    force_reprobe: bool = True
    families: list[VisualFamily] | None = None
    difficulties: list[Difficulty] | None = None
    dense_mode: bool | None = None
    api_keys: dict[str, str] = Field(default_factory=dict)
    openai_base_url: str | None = None


class AutonomousPrepRequest(BaseModel):
    count: int = Field(default=25, ge=1, le=200)
    seed: int | None = None
    families: list[VisualFamily] | None = None
    difficulties: list[Difficulty] | None = None
    dense_mode: bool = False
    force_reprobe: bool = True
    background: bool = True


class AutonomousUploadRequest(BaseModel):
    batch_id: str | None = None
    models: list[str | ModelSpec] | None = None
    api_keys: dict[str, str] = Field(default_factory=dict)
    background: bool = True


class AutonomousCollectRequest(BaseModel):
    batch_id: str | None = None
    models: list[str | ModelSpec] | None = None
    api_keys: dict[str, str] = Field(default_factory=dict)


class AutonomousEvalStepRequest(BaseModel):
    batch_id: str | None = None
    chunk_size: int = Field(default=7, ge=1, le=100)
    models: list[str | ModelSpec] | None = None
    api_keys: dict[str, str] = Field(default_factory=dict)
    openai_base_url: str | None = None


class ManualPromptTaskRequest(BaseModel):
    prompt: str = Field(min_length=2, description="Topic or visual prompt for on-demand task creation.")
    family: VisualFamily | None = None
    difficulty: Difficulty = Difficulty.medium
    seed: int | None = None


class EvalResult(BaseModel):
    task_id: str
    model: str
    provider: str = "offline"
    family: VisualFamily
    difficulty: Difficulty
    question_type: str
    question: str
    expected_answer: str
    model_answer: str
    normalized_expected: str
    normalized_model: str
    is_correct: bool
    is_adversarial_failure: bool
    status: str = "ok"  # "ok" | "error"
    latency_ms: float
    reasoning_steps: list[str]
    raw_response: str = ""
    error: str | None = None


class ModelSummaryItem(BaseModel):
    model: str
    provider: str
    accuracy: float
    correct_count: int
    answered_count: int = 0
    total_count: int
    error_count: int
    status: str = "OK"  # "OK" | "API_ERROR"
    sample_error: str | None = None
    avg_latency_ms: float


class MatrixCellResult(BaseModel):
    model_answer: str
    is_correct: bool
    status: str  # "ok" | "error"
    error_message: str | None = None
    latency_ms: float = 0.0


class QuestionMatrixRow(BaseModel):
    task_id: str
    family: VisualFamily
    difficulty: Difficulty
    image_url: str
    question: str
    expected_answer: str
    reasoning_steps: list[str] = Field(default_factory=list)
    results: dict[str, MatrixCellResult]


class ModelDiagnosticFinding(BaseModel):
    model: str
    provider: str
    overall_accuracy: float
    strongest_family: str
    strongest_family_acc: float
    weakest_family: str
    weakest_family_acc: float
    difficulty_dropoff: float
    top_failure_modes: list[str] = Field(default_factory=list)
    summary_text: str


class BenchmarkSummary(BaseModel):
    batch_id: str
    evaluated_at: str
    models: list[str]
    total_tasks: int
    overall_accuracy: dict[str, float]
    by_family: dict[str, dict[str, float]]
    by_difficulty: dict[str, dict[str, float]]
    model_summaries: list[ModelSummaryItem] = Field(default_factory=list)
    diagnostic_findings: list[ModelDiagnosticFinding] = Field(default_factory=list)
    ranking_history: list[dict[str, Any]] = Field(default_factory=list)
    question_matrix: list[QuestionMatrixRow] = Field(default_factory=list)
    adversarial_failure_count: int
    adversarial_failures: list[EvalResult]
    results: list[EvalResult]


class HumanVerifyRequest(BaseModel):
    verified: bool = True
    reviewer: str = "Human Auditor"
    notes: str = ""


class ApiKeysSaveRequest(BaseModel):
    api_keys: dict[str, str] = Field(default_factory=dict)
    openai_base_url: str | None = None


class MutationCaseResult(BaseModel):
    case_id: str
    title: str
    injected_fault: str
    caught: bool
    failed_checks: list[str]
    failure_reasons: list[str]


class MutationAuditReport(BaseModel):
    all_caught: bool
    total_cases: int
    caught_count: int
    cases: list[MutationCaseResult]


class ResetEvalRequest(BaseModel):
    create_fresh_11: bool = False
    scope: str = "all"  # "all" | "live" | "manual"
