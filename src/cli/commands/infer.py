# Imports
import argparse
import json
import logging
import sys
from pathlib import Path

from src.cli.common import add_overrides_argument
from src.config.loader import ConfigLoader, parse_set_overrides
from src.core.constants import EXIT_INCOMPLETE, EXIT_SUCCESS
from src.core.exceptions import ConfigurationError
from src.services.environment import RuntimeEnvironment, import_unsloth
from src.services.log import LogManager

# Initialize the module-level logger
logger = logging.getLogger(__name__)


def add_arguments(subparsers: argparse._SubParsersAction) -> None:
    """
    Configures the arguments for the inference subcommand.

    Args:
        subparsers (argparse._SubParsersAction): The subparsers action object from the main parser.
    """
    # Initialize the inference subcommand parser
    parser = subparsers.add_parser("infer", help="Run local inference with the fine-tuned model.")

    # Path to the model configuration file
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/inference.yaml"),
        help="Path to the inference configuration file.",
    )

    # Define a mutually exclusive group for either single text input or file input
    input_source = parser.add_mutually_exclusive_group(required=True)
    input_source.add_argument("--text", help="A single email string to analyze.")
    input_source.add_argument(
        "--input", type=Path, help="CSV/JSON/JSONL/Parquet file containing the text column."
    )

    # Destination path for the inference results
    parser.add_argument("--output", type=Path, help="Destination JSONL file. Required when using --input.")

    add_overrides_argument(parser)


def run(args: argparse.Namespace) -> int:
    """
    Executes the inference process based on the provided arguments.

    Args:
        args (argparse.Namespace): The parsed arguments from the CLI.

    Returns:
        int: The exit code (0 for success, 1 for schema validation failure).

    Raises:
        SystemExit: If --output is missing when --input is provided.
    """

    # Validate input arguments
    if args.input is not None and args.output is None:
        raise ConfigurationError("--output is required when using --input.")

    # Setup environment and load application configuration
    loader = ConfigLoader()
    config = loader.load_inference(
        args.config,
        parse_set_overrides(args.overrides),
    )

    # Initialize logging and report current environment status
    LogManager.configure(config.logging, config.paths.log_dir)
    RuntimeEnvironment().report()

    # Initialize environment-specific dependencies and lazy load heavy models
    import_unsloth()
    from src.inference.pipeline import InferencePipeline

    # Process inference for raw text input
    pipeline = InferencePipeline(config)
    if args.text is not None:
        # Output the prediction record to standard output
        record = pipeline.predict(args.text)
        sys.stdout.write(json.dumps(record.to_dict(), indent=2, ensure_ascii=False) + "\n")
        return EXIT_SUCCESS if record.is_schema_valid else EXIT_INCOMPLETE

    # Process inference for file-based input
    summary = pipeline.predict_file(args.input, args.output)
    sys.stdout.write(json.dumps(summary) + "\n")

    invalid = summary["total"] - summary["schema_valid"]
    if invalid:
        logger.warning("%d of %d row(s) are not schema-valid.", invalid, summary["total"])
        return EXIT_INCOMPLETE

    return EXIT_SUCCESS
