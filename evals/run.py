"""Run the golden set against a RAG system, print a summary table and write a JSON report.

    uv run python -m evals.run --system scripted

Judge calls need ANTHROPIC_API_KEY. The judge model, the number of runs and the spending
cap come from EVAL_JUDGE_MODEL, EVAL_RUNS and EVAL_MAX_COST_USD; --runs and --max-cost-usd
override them for one run.
"""

import argparse
import asyncio
import sys
from datetime import UTC, datetime
from pathlib import Path

from core.config import get_settings
from core.llm import ClaudeClient
from evals.dataset import CASES_DIR, Dataset, load_dataset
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
    report = build_report(
        result,
        summarize(result, dataset.cases),
        dataset.cases,
        judge_model=settings.eval_judge_model,
        created_at=created_at,
    )
    output = args.output or REPORTS_DIR / f"{created_at:%Y%m%dT%H%M%SZ}-{result.system}.json"
    write_report(report, output)
    print(format_table(report))
    print(f"Report: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
