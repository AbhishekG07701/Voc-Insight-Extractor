# Imports
import argparse
import logging
from pathlib import Path

from src.cli.common import add_overrides_argument
from src.config.finetuning import FineTuningConfig
from src.config.loader import ConfigLoader, parse_set_overrides
from src.core.constants import EXIT_SUCCESS
from src.services.console import ConsoleReporter
from src.services.environment import RuntimeEnvironment, import_unsloth
from src.services.io import FileSystemService
from src.services.log import LogManager

# Initialize the module-level logger
logger = logging.getLogger(__name__)


def add_arguments(subparsers: argparse._SubParsersAction) -> None:
    """
    Configures the CLI arguments for the training subcommand.

    Args:
        subparsers (argparse._SubParsersAction): The sub-parser action where
            the train command will be attached.
    """
    # Initialize the 'train' subcommand
    parser = subparsers.add_parser(
        "train",
        help="Fine-tune the model with Unsloth + TRL.",
        description="Fine-tune the model with Unsloth + TRL.",
    )

    # Path to the configuration file
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/training.yaml"),
        help="Path to the configuration file.",
    )

    # Toggle for experimental testing without uploads
    parser.add_argument(
        "--experiment",
        action="store_true",
        help="Smoke-test run (no uploads).",
    )

    # Path for experiment-specific configuration
    parser.add_argument(
        "--experiment-config",
        type=Path,
        default=Path("configs/experiment.yaml"),
        help="Path to the experiment configuration.",
    )

    # Resume training from a checkpoint
    parser.add_argument(
        "--resume",
        nargs="?",
        const=True,
        default=None,
        metavar="CHECKPOINT",
        help="Resume from the last checkpoint or a given checkpoint path.",
    )

    add_overrides_argument(parser)


def _published_assets(config: FineTuningConfig) -> list[str]:
    """
    Identifies assets published to the hub.

    Determines which datasets and models were uploaded based on the
    configuration settings and the data source.

    Args:
        config (FineTuningConfig): The configuration for the fine-tuning process.

    Returns:
        list[str]: A list of formatted strings representing published assets and IDs.
    """
    # Datasets are only eligible for upload if they originated locally.
    hub = config.hub
    is_local_data = config.data.load_from == "local"

    # Define potential assets for publication with their activation criteria.
    candidates = (
        (
            "raw dataset",
            hub.upload_raw_dataset and is_local_data,
            hub.raw_dataset_repo_id,
        ),
        (
            "processed dataset",
            hub.upload_processed_dataset and is_local_data,
            hub.processed_dataset_repo_id,
        ),
        (
            "model",
            hub.upload_model,
            config.fine_tuned_repo_id,
        ),
    )

    # Filter for enabled assets and format the output strings.
    return [f"{label}: {repo}" for label, enabled, repo in candidates if enabled]


def run(args: argparse.Namespace) -> int:
    """
    Executes the fine-tuning pipeline based on the provided arguments.

    Args:
        args (argparse.Namespace): The parsed arguments from the CLI.

    Returns:
        int: The exit code (0 for success, 1 for schema validation failure).

    Raises:
        Exception: If the fine-tuning pipeline execution fails.
    """
    # Parse and apply configuration overrides
    overrides = parse_set_overrides(args.overrides)
    if args.resume is not None:
        overrides.setdefault("training", {})["resume_from"] = args.resume

    # Load the fine-tuning configuration
    config = ConfigLoader().load_finetuning(
        args.config,
        experiment=True if args.experiment else None,
        experiment_path=args.experiment_config,
        overrides=overrides,
    )

    # Ensure required directories exist before execution
    FileSystemService.ensure_directories(config.required_directories)
    LogManager.configure(config.logging, config.paths.log_dir)

    # Initialize environment-specific dependencies and lazy load heavy models
    import_unsloth()
    from src.training.pipeline import FineTuningPipeline

    console = ConsoleReporter()

    try:
        # Display environment status and configuration header
        console.banner("RUNTIME ENVIRONMENT", RuntimeEnvironment().report(), color="1;36")
        console.training_header(config)

        # Execute the core fine-tuning logic
        FineTuningPipeline(config).run()

    except Exception:
        logger.error("Pipeline execution failed.", exc_info=True)
        console.banner("PIPELINE FAILED - see traceback above", color="1;31")
        raise

    # Identify and report successfully published assets
    published = _published_assets(config)
    logger.info("PIPELINE COMPLETED SUCCESSFULLY. Published assets: %s", published)
    console.banner("PIPELINE COMPLETED SUCCESSFULLY", published, color="1;32")

    return EXIT_SUCCESS
