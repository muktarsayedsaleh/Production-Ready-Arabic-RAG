"""Run the golden set against a RAG system, print a summary table and write a JSON report.

    uv run python -m evals.run --system scripted [--gate]

Judge calls need ANTHROPIC_API_KEY. The judge model, the number of runs and the spending
cap come from EVAL_JUDGE_MODEL, EVAL_RUNS and EVAL_MAX_COST_USD; --runs and --max-cost-usd
override them for one run. With --gate the exit code is 1 when an overall metric mean is
below its EVAL_MIN_* minimum, so CI can fail on a regression.
"""

import argparse
import asyncio
import sys
from datetime import UTC, datetime
from pathlib import Path

from core.config import get_settings
from core.llm import ClaudeClient
from evals.dataset import CASES_DIR, Dataset, load_dataset
from evals.gate import check_gate, thresholds
from evals.judge import Judge
from evals.report import build_report, format_table, write_report
from evals.runner import SpendingCapReached, run_eval, summarize
from evals.system import RagSystem, ScriptedSystem
from evals.wikipedia import CORPUS_DIR

REPORTS_DIR = Path(__file__).parent / "reports"

# Only the scripted system exists until the retrieval pipeline lands (Phase B).
SYSTEMS = ("scripted",)


def make_system(name: str, dataset: Dataset) -> RagSystem:
    if name == "scripted":
        return ScriptedSystem(dataset, CORPUS_DIR)
    raise ValueError(f"unknown system {name!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--system", choices=SYSTEMS, default="scripted")
    parser.add_argument("--runs", type=int, help="overrides EVAL_RUNS")
    parser.add_argument("--max-cost-usd", type=float, help="overrides EVAL_MAX_COST_USD")
    parser.add_argument("--output", type=Path, help="report path (default: evals/reports/)")
    parser.add_argument(
        "--gate",
        action="store_true",
        help="exit 1 when an overall mean is below its EVAL_MIN_* minimum",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    runs = args.runs if args.runs is not None else settings.eval_runs
    cap = args.max_cost_usd if args.max_cost_usd is not None else settings.eval_max_cost_usd
    if runs < 1 or cap <= 0:
        parser.error("--runs must be at least 1 and --max-cost-usd above 0")

    dataset = load_dataset(CORPUS_DIR, CASES_DIR)
    system = make_system(args.system, dataset)
    judge = Judge(ClaudeClient(settings.eval_judge_model, effort=settings.llm_effort))

    try:
        result = asyncio.run(run_eval(system, judge, dataset, runs=runs, max_cost_usd=cap))
    except SpendingCapReached as error:
        print(f"Eval stopped: {error}", file=sys.stderr)
        return 2

    created_at = datetime.now(UTC)
    summary = summarize(result, dataset.cases)
    report = build_report(
        result,
        summary,
        dataset.cases,
        judge_model=settings.eval_judge_model,
        created_at=created_at,
    )
    checks = check_gate(summary.overall, thresholds(settings)) if args.gate else []
    if args.gate:
        report["gate"] = {
            "passed": all(check.passed for check in checks),
            "checks": [
                {"metric": c.metric, "minimum": c.minimum, "mean": c.mean, "passed": c.passed}
                for c in checks
            ],
        }
    output = args.output or REPORTS_DIR / f"{created_at:%Y%m%dT%H%M%SZ}-{result.system}.json"
    write_report(report, output)
    print(format_table(report))
    print(f"Report: {output}")

    if not args.gate:
        return 0
    print("\nGate:")
    for check in checks:
        print(f"  {check.describe()}")
    if all(check.passed for check in checks):
        print("Gate passed.")
        return 0
    print("Gate failed.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
