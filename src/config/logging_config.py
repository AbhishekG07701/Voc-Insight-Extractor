# Imports
import logging
from datetime import datetime

from pydantic import Field, field_validator

from src.config.base import BaseConfig
from src.core.constants import ALLOWED_LOG_LEVELS


def generate_default_log_filename() -> str:
    """
    Generates a standardized log filename based on the current date.

    This function ensures that log files are named consistently across different
    runs by appending the date timestamp.

    Returns:
        str: A string formatted as 'voc_YYYYMMDD.log'.
    """
    return f"voc_{datetime.now():%Y%m%d}.log"


class LoggingConfig(BaseConfig):
    """
    Configuration for the logging subsystem.

    This class provides a validated configuration for setting up the Python
    logging infrastructure. It supports dual output channels (console and
    rotating file) with independently configurable severity thresholds and
    format strings.

    Attributes:
        enable_console: Whether to enable logging to the console.
        console_level: Severity threshold for console logs (e.g., logging.ERROR).
        console_fmt: The format string used for console log records.
        enable_file: Whether to enable logging to a file.
        file_level: Severity threshold for file-based logs (e.g., logging.INFO).
        file_fmt: The format string used for file log records.
        log_file: The name of the rotating log file, generated with a date.
        max_bytes: Maximum size in bytes a log file reaches before it rotates.
        backup_count: The number of rotated backup log files to retain.
    """

    # Console-specific settings
    enable_console: bool = True
    console_level: int = logging.ERROR
    console_fmt: str = "%(asctime)s - %(levelname)s - %(message)s"

    # File-specific logging settings
    enable_file: bool = True
    file_level: int = logging.INFO
    file_fmt: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_file: str = Field(default_factory=generate_default_log_filename)

    # Log rotation policy
    max_bytes: int = 1_000_000  # Limit file size to 1MB
    backup_count: int = 5  # Keep a maximum of 5 log files

    @field_validator("console_level", "file_level", mode="before")
    @classmethod
    def parse_level_name(cls, value: object) -> object:
        """
        Converts string-based log levels to their integer equivalents.

        Args:
            value (Any): The log level to parse, either a string name or an int.

        Returns:
            Any: The integer log level or the original value.
        """
        if isinstance(value, str):
            resolved = logging.getLevelName(value.strip().upper())
            if not isinstance(resolved, int):
                raise ValueError(f"Unknown log level name '{value}'")
            return resolved
        return value

    @field_validator("console_level", "file_level")
    @classmethod
    def validate_log_level(cls, value: int) -> int:
        """
        Validates that the provided numeric level is a valid logging level.

        Args:
            value: The numeric log level to validate.

        Returns:
            int: The validated log level if it is recognized.

        Raises:
            ValueError: If the provided value does not match any known logging level.
        """
        # Check if the provided level exists in the allowed logging levels
        if value not in ALLOWED_LOG_LEVELS:
            # Construct a human-readable string of all allowed levels
            valid_levels = ", ".join(
                f"{logging.getLevelName(level)} ({level})" for level in sorted(ALLOWED_LOG_LEVELS)
            )
            raise ValueError(f"Invalid log level {value}; expected one of: {valid_levels}")

        return value
