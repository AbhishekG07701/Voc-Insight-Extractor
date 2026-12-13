# Imports
import argparse
import asyncio
import json
import logging
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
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
from src.core.constants import EXIT_INTERRUPTED, LOCAL_BACKEND_ID, RESUME_INVARIANT_KEYS, SUMMARY_METRICS
from src.core.exceptions import EvaluationError
from src.evaluation.backends import LocalPredictionBackend, PredictionBackend
from src.evaluation.data_loader import EvaluationDataLoader
from src.evaluation.evaluator import Evaluator
from src.evaluation.report_writer import ReportWriter
from src.evaluation.result_store import ResultStore
from src.evaluation.schemas import EvaluationReport
from src.services.environment import RuntimeEnvironment, import_unsloth
from src.services.log import LogManager

# Initialize the module-level logger
logger = logging.getLogger(__name__)


def _summarize(report: EvaluationReport) -> dict[str, Any]:
    """
     Converts an evaluation report into a summary dictionary.

    Args:
        report (EvaluationReport): The completed evaluation report.

    Returns:
        dict[str, Any]: A dictionary containing status, metrics,
            and artifacts.
    """
    return {
        "run_id": report.run_id,
        "status": report.status,
        **report.metrics.model_dump(include=set(SUMMARY_METRICS)),
        "report": report.artifacts["report"],
    }


def add_arguments(subparsers: argparse._SubParsersAction) -> None:
    """
    Registers the `evaluate` subcommand and its arguments.

    Args:
        subparsers (argparse._SubParsersAction): The subparsers action to
            add the evaluate command to.
    """
    # Create the evaluate subcommand with a concise help string.
    parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate the held-out test split.",
        description="Evaluate the held-out test split.",
    )

    # Configuration file and backend selection.
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/evaluation.yaml"),
        help="Path to the configuration file.",
    )

    # Run identification and resume behavior.
    parser.add_argument(
        "--run-id",
        help=(
            "Run directory name. If it already holds results, the run is "
            "resumed: successes are kept and failed/pending samples are "
            "(re)run."
        ),
    )
    parser.add_argument(
        "--failed-only",
        action="store_true",
        help="On resume, rerun only failed samples.",
    )
    add_limit_argument(parser, "Limit the evaluation to the first N samples.")
    add_overrides_argument(parser)


def _lookup(tree: Any, path: tuple[str, ...]) -> Any:
    """
    Retrieves a value from a nested mapping structure using a path of keys.

    Args:
        tree (Any): The nested data structure to search through.
        path (tuple[str, ...]): A sequence of keys representing the path
            to traverse.

    Returns:
        Any: The value located at the end of the path. Returns None if any
            segment in the path is not a mapping or a key is missing.
    """
    for key in path:
        # Ensure the current level is a mapping before attempting lookup.
        if not isinstance(tree, Mapping):
            return None

        # Move deeper into the structure.
        tree = tree.get(key)

    return tree


def _ensure_resume_compatible(snapshot_path: Path, current: Mapping[str, Any]) -> None:
    """
    Ensures the current configuration is compatible with a saved snapshot.

    This function checks if specific invariant keys have changed since the original
    snapshot was created to prevent mixing results from different configurations.

    Args:
        snapshot_path (Path): The path to the configuration snapshot file.
        current (Mapping[str, Any]): The current configuration mapping.

    Raises:
        EvaluationError: If the snapshot cannot be read or if invariant
            keys have changed values.
    """
    # If no snapshot file exists, the compatibility check is skipped.
    if not snapshot_path.is_file():
        return

    # Load and parse the previous configuration snapshot.
    try:
        snapshot_content = snapshot_path.read_text(encoding="utf-8")
        previous = json.loads(snapshot_content)
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationError(
            f"Cannot read the config snapshot '{snapshot_path}' of the run being resumed: {exc}"
        ) from exc

    # Identify keys that have drifted between the snapshot and current config.
    drifted = [
        ".".join(path) for path in RESUME_INVARIANT_KEYS if _lookup(previous, path) != _lookup(current, path)
    ]

    # If any invariant keys drifted, prevent the resume to maintain data integrity.
    if drifted:
        raise EvaluationError(
            f"Cannot resume: {', '.join(drifted)} changed since this run started, so kept "
            "results would mix two configurations. Start a new --run-id instead."
        )


def _build_local_backend(config: EvaluationConfig) -> tuple[PredictionBackend, dict[str, str]]:
    """
    Initializes the local inference backend.

    This function performs lazy loading of heavy inference dependencies so
    they are only loaded when a local backend is actually requested. The
    model and tokenizer are loaded once and reused across all chunks.

    Args:
        config (EvaluationConfig): Evaluation configuration containing inference
            and path settings.

    Returns:
        tuple[PredictionBackend, dict[str, str]]: A tuple of the local prediction
            backend and a dictionary mapping provider IDs to model locations.
    """
    import_unsloth()
    from src.inference.engine import LocalGenerationEngine
    from src.models.inference_loader import InferenceModelLoader

    settings = config.inference
    loader = InferenceModelLoader(settings, config.paths, config.hub)

    # Load model and tokenizer
    model, tokenizer = loader.load()

    # Construct the generation engine with model-specific limits and features.
    engine = LocalGenerationEngine(
        model,
        tokenizer,
        settings.generation,
        settings.model.max_sequence_length,
        settings.model.enable_thinking,
    )

    return (
        LocalPredictionBackend(engine, settings.generation.batch_size),
        {LOCAL_BACKEND_ID: loader.model_location},
    )


async def _evaluate(config: EvaluationConfig, run_id: str, failed_only: bool) -> EvaluationReport:
    """
    Orchestrates the asynchronous evaluation process.

    Loads data, writes a config snapshot, runs the evaluator, and
    ensures the backend is closed even if evaluation fails.

    Args:
        config (EvaluationConfig): The loaded evaluation configuration.
        run_id (str): The unique identifier for this execution run.
        failed_only (bool): When True, only rerun previously failed samples on resume.

    Returns:
        EvaluationReport: The final EvaluationReport after completion.
    """
    run_dir = config.paths.results_dir / run_id
    store, writer = ResultStore(run_dir), ReportWriter(run_dir)

    snapshot = config.model_dump(mode="json")
    _ensure_resume_compatible(writer.config_path, snapshot)

    # Load evaluation samples from the configured dataset.
    data = EvaluationDataLoader(config).load()
    backend, targets = _build_local_backend(config)

    try:
        # Persist the configuration snapshot.
        writer.write_config_snapshot(snapshot)

        # Construct the evaluator with backend, targets, and store/writer.
        evaluator = Evaluator(
            run_id,
            data.samples,
            backend,
            LOCAL_BACKEND_ID,
            targets,
            store,
            writer,
            skipped=data.skipped,
            progress_interval=config.progress_log_interval,
        )
        # Execute the evaluation loop and return the report.
        return await evaluator.run(failed_only=failed_only)
    finally:
        # Always release backend resources, even on failure.
        await backend.aclose()


def resolve_run_id(args: argparse.Namespace, config: EvaluationConfig) -> str:
    """
    Resolves the identifier for the evaluation run.

    Args:
        args (argparse.Namespace): CLI arguments.
        config (EvaluationConfig): The evaluation configuration object.

    Returns:
        str: The resolved run identifier.
    """
    return validate_run_id(
        args.run_id or config.run_id or f"eval-{LOCAL_BACKEND_ID}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    )


def run(args: argparse.Namespace) -> int:
    """
    Execute the evaluate subcommand from parsed CLI arguments.

    Applies overrides, loads configuration, configures logging, resolves the
    run ID, runs the asynchronous evaluation pipeline, and writes a summary.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.

    Returns:
        int: Process exit code: 0 on successful completion, 2 on non-completed
        status, or 130 on keyboard interrupt.
    """
    # Load configuration and initialize logging.
    config = ConfigLoader().load_evaluation(args.config, build_overrides(args))
    LogManager.configure(config.logging, config.paths.log_dir)

    # Report local environment state.
    RuntimeEnvironment().report()

    # Resolve run ID: CLI argument, config default, or timestamped name.
    run_id = resolve_run_id(args, config)

    try:
        report = asyncio.run(_evaluate(config, run_id, args.failed_only))
    except KeyboardInterrupt:
        logger.warning(
            "Interrupted; partial results were saved. Resume with --run-id %s",
            run_id,
        )
        return EXIT_INTERRUPTED

    sys.stdout.write(json.dumps(_summarize(report), indent=2) + "\n")
    return exit_code_for_status(report.status)
