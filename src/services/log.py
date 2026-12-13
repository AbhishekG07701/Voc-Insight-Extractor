# Imports
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src.config.logging_config import LoggingConfig

# Initialize the module-level logger
logger: logging.Logger = logging.getLogger(__name__)

# Fields appended to structured log messages when present on a LogRecord.
STRUCTURED_FIELDS: tuple[str, ...] = (
    "run_id",
    "sample_id",
    "provider_id",
    "attempt",
    "status_code",
    "error_kind",
    "retry_delay_s",
    "terminal_status",
)


class StructuredFormatter(logging.Formatter):
    """
    Logging formatter that appends structured fields to the log message.

    When a log record contains attributes matching `STRUCTURED_FIELDS`, they
    are rendered as `key=value` pairs and appended to the base formatted
    message, separated by a pipe (`|`) delimiter.
    """

    def formatMessage(self, record: logging.LogRecord) -> str:
        """
        Format the log record and append any available structured fields.

        Args:
            record (logging.LogRecord): The log record to format.

        Returns:
            str: The formatted log message with optional structured fields appended.
        """
        # Include only fields that exist on the record to avoid missing attributes.
        base = super().formatMessage(record)
        fields = [f"{name}={getattr(record, name)}" for name in STRUCTURED_FIELDS if hasattr(record, name)]
        return f"{base} | {' '.join(fields)}" if fields else base


class LogManager:
    """
    Manager for configuring application-wide logging handlers and levels.

    Manages root logger setup, including handler lifecycle, log levels,
    and third-party logger noise reduction. All configuration is applied
    as global side effects on the Python logging system.
    """

    @staticmethod
    def configure(config: LoggingConfig, log_dir: Path) -> None:
        """
        Configure root logging and selected third-party logger levels.

        Existing root handlers are removed and closed before new handlers
        are installed. The root logger is set to DEBUG, while individual
        handlers apply their configured output thresholds.

        Args:
            config (LoggingConfig): Configuration object containing handler settings.
            log_dir (Path): irectory where the rotating log file will be created.
        """
        root = logging.getLogger()

        # Remove and close all existing handlers to avoid duplicate output.
        for handler in root.handlers[:]:
            root.removeHandler(handler)
            handler.close()

        handlers: list[logging.Handler] = []
        log_path: Path | None = None

        # Configure console handler when enabled.
        if config.enable_console:
            console = logging.StreamHandler(sys.stderr)
            console.setLevel(config.console_level)
            console.setFormatter(StructuredFormatter(config.console_fmt))
            handlers.append(console)

        # Configure rotating file handler when enabled.
        if config.enable_file:
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / config.log_file
            file_handler = RotatingFileHandler(
                filename=log_path,
                maxBytes=config.max_bytes,
                backupCount=config.backup_count,
                encoding="utf-8",
            )
            file_handler.setLevel(config.file_level)
            file_handler.setFormatter(StructuredFormatter(config.file_fmt))
            handlers.append(file_handler)

        # Fall back to stderr warnings when no handlers are configured.
        if not handlers:
            fallback = logging.StreamHandler(sys.stderr)
            fallback.setLevel(logging.WARNING)
            fallback.setFormatter(StructuredFormatter(config.console_fmt))
            handlers.append(fallback)

        # Set the root logger level.
        root.setLevel(min(handler.level for handler in handlers))
        for handler in handlers:
            root.addHandler(handler)

        # Reduce verbosity for known noisy third-party libraries.
        logging.getLogger("trl").setLevel(logging.INFO)
        logging.getLogger("unsloth").setLevel(logging.INFO)
        for noisy in ("httpx", "httpx2", "httpcore", "openai"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

        if log_path is not None:
            logger.info("Logging configured (console=%s, file=%s).", config.enable_console, log_path)
        else:
            logger.info("Logging configured (console only).")
