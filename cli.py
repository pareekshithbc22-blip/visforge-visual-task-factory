"""Reproducible CLI for VisForge — Adversarial Visual Task Factory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from factory.evaluator import evaluate_batch
from factory.pipeline import DEFAULT_OUTPUT_ROOT, list_batches, run_batch_pipeline
from factory.schemas import Difficulty, TaskConfig, VisualFamily

load_dotenv()


def cmd_generate(args: argparse.Namespace) -> int:
    families = [VisualFamily(f) for f in args.families]
    difficulties = [Difficulty(d) for d in args.difficulties]
    config = TaskConfig(
        seed=args.seed,
        count=args.count,
        families=families,
        difficulties=difficulties,
        dense_mode=args.dense,
    )

    def _on_progress(done: int, total: int, tid: str) -> None:
        print(f"  [{done}/{total}] Generated & validated {tid}", flush=True)

    print(
        f"VisForge Generate: seed={config.seed}, count={config.count}, "
        f"families={[f.value for f in config.families]}, difficulties={[d.value for d in config.difficulties]}"
    )
    manifest = run_batch_pipeline(
        config,
        output_root=Path(args.output_dir),
        batch_id=args.batch_id,
        progress_cb=_on_progress,
    )
    print(f"\nBatch ID       : {manifest.batch_id}")
    print(f"Config Hash    : {manifest.config_hash}")
    print(f"Pass Rate      : {manifest.pass_rate}% ({manifest.passed_count}/{manifest.total_requested})")
    print(f"Total Retries  : {manifest.total_retries}")
    print(f"Output Folder  : {Path(args.output_dir) / manifest.batch_id}")
    return 0 if manifest.failed_count == 0 else 1


def cmd_evaluate(args: argparse.Namespace) -> int:
    out_root = Path(args.output_dir)
    batch_id = args.batch_id
    if not batch_id:
        batches = list_batches(output_root=out_root)
        if not batches:
            print("Error: No batches found. Run `python cli.py generate` first.", file=sys.stderr)
            return 2
        batch_id = batches[0].batch_id
        print(f"No --batch-id specified; using latest batch: {batch_id}")

    models = args.model or ["heuristic-baseline"]
    print(f"VisForge Evaluate: batch_id={batch_id}, models={models}")
    summary = evaluate_batch(
        batch_id=batch_id,
        models=models,
        output_root=out_root,
        openai_model=args.openai_model,
    )
    print("\nOverall Accuracy:")
    for m, acc in summary.overall_accuracy.items():
        print(f"  {m:22s}: {acc:.2f}%  | by_family={summary.by_family.get(m)} | by_difficulty={summary.by_difficulty.get(m)}")

    print(f"\nAdversarial Failure Cases (validated=True, model=Wrong): {summary.adversarial_failure_count}")
    for fail in summary.adversarial_failures[:5]:
        print(
            f"  - [{fail.model}] {fail.task_id} ({fail.family.value}/{fail.difficulty.value}): "
            f"expected={fail.expected_answer!r}, got={fail.model_answer!r}"
        )
    print(f"\nReports written to: {out_root / batch_id / 'benchmark_report.json'} & .csv")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="visforge",
        description="VisForge — Adversarial Visual Task Factory & VLM Benchmark CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="Generate and validate a deterministic batch of tasks.")
    p_gen.add_argument("--seed", type=int, default=42, help="Deterministic root seed (default: 42).")
    p_gen.add_argument("--count", type=int, default=12, help="Number of tasks to generate (default: 12).")
    p_gen.add_argument(
        "--families",
        nargs="+",
        default=[f.value for f in VisualFamily],
        choices=[f.value for f in VisualFamily],
        help="Visual task families to include.",
    )
    p_gen.add_argument(
        "--difficulties",
        nargs="+",
        default=["easy", "medium", "hard"],
        choices=[d.value for d in Difficulty],
        help="Difficulty mix to include.",
    )
    p_gen.add_argument("--batch-id", type=str, default=None, help="Optional explicit batch ID.")
    p_gen.add_argument("--dense", action="store_true", help="Enable dense adversarial visual complexity.")
    p_gen.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_ROOT), help="Output directory.")
    p_gen.set_defaults(func=cmd_generate)

    p_eval = sub.add_parser("evaluate", help="Evaluate VLMs or heuristic-baseline on a batch.")
    p_eval.add_argument("--batch-id", type=str, default=None, help="Batch ID (defaults to most recent).")
    p_eval.add_argument(
        "--model",
        action="append",
        help="Model ID to evaluate (can pass multiple times; defaults to heuristic-baseline).",
    )
    p_eval.add_argument("--openai-model", type=str, default="gpt-4o-mini", help="OpenAI-compatible model name.")
    p_eval.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_ROOT), help="Output directory.")
    p_eval.set_defaults(func=cmd_evaluate)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
