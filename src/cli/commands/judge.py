# Imports
import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

from src.cli.common import (
    add_limit_argument,
    add_overrides_argument,
    build_overrides,
    exit_code_for_status,
    validate_run_id,
)
from src.config.evaluation import EvaluationConfig
from src.config.loader import ConfigLoader
from src.core.constants import EXIT_INTERRUPTED
from src.core.exceptions import EvaluationError
from src.evaluation.data_loader import EvaluationDataLoader
from src.evaluation.judge.backend import build_judge_backend
from src.evaluation.judge.runner import JudgeRunner
from src.evaluation.judge.schemas import JudgeReport
from src.evaluation.result_store import JudgmentStore, ResultStore
from src.services.log import LogManager

# Initialize module-level logger
logger = logging.getLogger(__name__)


def add_arguments(subparsers: argparse._SubParsersAction) -> None:
    """
    Register the `judge` subcommand with the provided subparsers.

    Args:
        subparsers (argparse._SubParsersAction): Subparsers collection from
            the parent argument parser.
    """
    # Create the judge subcommand with help and description text.
    parser = subparsers.add_parser(
        "judge",
        help="Score a finished evaluation run with an LLM judge (NIM).",
        description="Score a finished evaluation run with an LLM judge (NIM).",
    )

    # Path to the evaluation configuration file.
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/evaluation.yaml"),
        help="Path to the configuration file (must define `judge`).",
    )

    # Required identifier for the evaluation run to judge.
    parser.add_argument(
        "--run-id",
        required=True,
        help="Evaluation run to judge. Judged samples are kept; failed/pending ones are (re)judged.",
    )

    add_limit_argument(parser, "Limit to the first N samples (cheap smoke test of the judge).")
    add_overrides_argument(parser)


async def _judge(config: EvaluationConfig, run_id: str) -> JudgeReport:
    """
    Execute judging for an existing evaluation run.

    The judge provider must be enabled, and the evaluation run must already
    contain results. The backend is closed after judging, including when the
    runner raises an exception.

    Args:
        config (EvaluationConfig): Loaded evaluation configuration.
        run_id (str): Identifier of the evaluation run to judge.

    Returns:
        JudgeReport: Report produced by the judge runner.

    Raises:
        ConfigurationError: If no enabled judge provider is configured.
        EvaluationError: If the evaluation run contains no results.
    """
    # Load the existing run results that supply predictions for judging.
    judge = config.require_judge()
    run_dir = config.paths.results_dir / run_id
    results = ResultStore(run_dir).load()
    if not results:
        raise EvaluationError(
            f"No evaluation results in '{run_dir}'. Run `voc evaluate --run-id {run_id}` first."
        )

    # Build the judge backend with the dedicated judging prompts.
    data = EvaluationDataLoader(config).load()
    backend = build_judge_backend(config)

    try:
        # Store judgments and the report alongside the evaluated run's results.
        runner = JudgeRunner(
            run_id,
            data.samples,
            results,
            backend,
            judge,
            JudgmentStore(run_dir, judge.provider_id),
            run_dir / f"judge_report-{judge.provider_id}.json",
            progress_interval=config.progress_log_interval,
        )
        return await runner.run()
    finally:
        # Release backend resources on both successful and exceptional exits.
        await backend.aclose()


def _summarize(report: JudgeReport) -> dict[str, Any]:
    """
    Convert a judge report into the JSON summary.

    Args:
        report (JudgeReport): Completed or interrupted judge report.

    Returns:
        dict[str, Any]: JSON-serializable summary containing run details,
        flattened metrics without notes, and the report artifact path.
    """
    # Flatten metrics into the summary while keeping notes out of CLI output.
    return {
        "run_id": report.run_id,
        "judge_id": report.judge_id,
        "judge_model": report.judge_model,
        "status": report.status,
        **report.metrics.model_dump(exclude={"notes"}),
        "report": report.artifacts["report"],
    }


def run(args: argparse.Namespace) -> int:
    """
    Run the judge command-line command.

    Standard output contains the JSON summary. The exit status is zero
    only for a completed report, `2` for other completed report statuses, and
    the interrupted exit code after a keyboard interrupt.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.

    Returns:
        int: Process exit code corresponding to the judge report status.
    """
    config = ConfigLoader().load_evaluation(args.config, build_overrides(args))
    LogManager.configure(config.logging, config.paths.log_dir)

    # Run the asynchronous judge to completion or preserve its partial progress.
    run_id = validate_run_id(args.run_id)
    try:
        report = asyncio.run(_judge(config, run_id))
    except KeyboardInterrupt:
        logger.warning(
            "Interrupted; judgments so far were saved. Resume with --run-id %s",
            run_id,
        )
        return EXIT_INTERRUPTED

    # Preserve JSON on stdout for command-line and pipeline consumers.
    sys.stdout.write(json.dumps(_summarize(report), indent=2) + "\n")
    return exit_code_for_status(report.status)
