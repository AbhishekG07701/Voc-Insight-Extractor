# Imports
import argparse
from typing import Any

from src.config.loader import parse_set_overrides
from src.core.constants import EXIT_INCOMPLETE, EXIT_SUCCESS, SAFE_FILENAME_PART
from src.core.exceptions import ConfigurationError


def validate_run_id(run_id: str) -> str:
    """
    Validate that a run identifier is safe to use as a filename component.

    Args:
        run_id (str): The run identifier to validate.

    Returns:
        str: The validated run identifier, unchanged.

    Raises:
        ConfigurationError: If the run identifier is `.`, `..`, or contains
            characters outside the permitted set of letters, digits, `.`,
            `_`, and `-`.
    """
    # Reject reserved directory names and any value not matching the safe pattern.
    if run_id in {".", ".."} or not SAFE_FILENAME_PART.fullmatch(run_id):
        raise ConfigurationError(f"Invalid run id '{run_id}': use only letters, digits, '.', '_' and '-'.")

    # Return the identifier unchanged once it passes validation.
    return run_id


def add_overrides_argument(parser: argparse.ArgumentParser) -> None:
    """
    Register the `--set` configuration override argument on a parser.

    Args:
        parser (argparse.ArgumentParser): The parser to extend with the
            override argument.
    """
    # Add a repeatable KEY=VALUE option that accumulates into the overrides list.
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Configuration overrides in KEY=VALUE format.",
    )


def add_limit_argument(parser: argparse.ArgumentParser, help_text: str) -> None:
    """
    Register the `--limit` argument on a parser.

    Args:
        parser (argparse.ArgumentParser): The parser to extend with the limit argument.
        help_text (str): Help text describing the purpose of the limit.
    """
    # Add an optional integer limit using the caller-provided description.
    parser.add_argument("--limit", type=int, help=help_text)


def build_overrides(args: argparse.Namespace) -> dict[str, Any]:
    """
    Build a configuration overrides mapping from parsed CLI arguments.

    Args:
        args (argparse.Namespace): Parsed command-line arguments containing
            `overrides` and an optional `limit`.

    Returns:
        dict[str, Any]: The assembled overrides mapping. When a limit is
        provided, it is stored under ``dataset.sample_limit``.
    """
    # Parse the raw KEY=VALUE override strings into a structured mapping.
    overrides = parse_set_overrides(args.overrides)

    # Retrieve the optional limit, defaulting to None when the argument is absent.
    limit = getattr(args, "limit", None)

    # Inject the limit into the dataset section, creating the section if needed.
    if limit is not None:
        overrides.setdefault("dataset", {})["sample_limit"] = limit

    # Return the fully assembled overrides mapping.
    return overrides


def exit_code_for_status(status: str) -> int:
    """
    Map a run status string to its corresponding process exit code.

    Args:
        status (str): The run status to translate.

    Returns:
        int: `EXIT_SUCCESS` when the status is `completed`, otherwise
        `EXIT_INCOMPLETE`.
    """
    # Return the success code only for a completed run; all other statuses are incomplete.
    return EXIT_SUCCESS if status == "completed" else EXIT_INCOMPLETE
