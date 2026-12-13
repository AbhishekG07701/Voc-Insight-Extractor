# Imports
import argparse
import logging
import sys
from collections.abc import Sequence
from types import ModuleType

from src.core.constants import EXIT_ERROR, EXIT_INTERRUPTED
from src.core.exceptions import VoCPipelineError
from src.services.environment import configure_process_environment

# Initialize module-level logger
logger = logging.getLogger(__name__)


def load_commands() -> dict[str, ModuleType]:
    """
    Load and return the available CLI command modules.

    Returns:
        dict[str, ModuleType]: A mapping of command names to their
            corresponding command modules.
    """
    # Import command modules locally to preserve lazy loading behavior.
    from src.cli.commands import evaluate, infer, judge, train

    # Register command modules by their externally exposed CLI names.
    return {
        "train": train,
        "infer": infer,
        "evaluate": evaluate,
        "judge": judge,
    }


def build_parser() -> argparse.ArgumentParser:
    """
    Construct the root argument parser with all registered subcommands.

    Returns:
        argparse.ArgumentParser: A configured ArgumentParser instance with
            'train', 'infer', and 'evaluate' subcommands.
    """
    # Create the top-level parser and require selection of a subcommand.
    parser = argparse.ArgumentParser(
        prog="voc",
        description="VoC Insight-Extractor pipeline",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Allow each command module to define and register its own arguments.
    for module in load_commands().values():
        module.add_arguments(subparsers)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """
    Main execution logic for the CLI pipeline.

    Args:
        argv (Sequence[str] | None): Command line arguments to parse.

    Returns:
        int: The exit code (0 for success, 1 for handled errors).
    """
    # Initialize environment settings
    configure_process_environment()

    # Build and parse command-line arguments
    args = build_parser().parse_args(argv)
    handler = load_commands()[args.command].run

    try:
        return handler(args)

    except KeyboardInterrupt:
        sys.stderr.write("interrupted by user\n")
        return EXIT_INTERRUPTED

    except VoCPipelineError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return EXIT_ERROR

    except Exception as exc:
        logger.critical(
            "Unhandled error in '%s' command.",
            args.command,
            exc_info=True,
        )
        sys.stderr.write(f"error: unexpected {type(exc).__name__}: {exc}\n")
        return EXIT_ERROR


if __name__ == "__main__":
    # Exit the process with the status code returned by main
    raise SystemExit(main())
