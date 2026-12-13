# Imports
import logging
import re
from typing import Any

# Experiment mode settings.
EXPERIMENT_OUTPUT_SUFFIX: str = "-test"
DEFAULT_EXPERIMENT_TRAINING_OVERRIDES: dict[str, Any] = {
    "max_steps": 2,
    "warmup_steps": 0,
    "logging_steps": 1,
    "save_steps": 1,
    "eval_steps": 1,
}

# Hugging Face Hub configuration.
DEFAULT_HUGGINGFACE_NAMESPACE: str = "AbhishekG711"
FINE_TUNED_MODEL_SUFFIX: str = "Insight-Extractor"
RAW_DATASET_REPO: str = "raw_support_tickets"
PROCESSED_DATASET_REPO: str = "processed_support_tickets"

# Model and reproducibility parameters.
DEFAULT_BASE_MODEL_ID: str = "Qwen/Qwen3-0.6B"
DEFAULT_RANDOM_SEED: int = 3407
LABEL_IGNORE_INDEX: int = -100  # Index used to ignore tokens during loss calculation.

# Dataset column definitions.
PROMPT_COLUMN: str = "prompt"
COMPLETION_COLUMN: str = "completion"
SPLIT_COLUMN: str = "split"
TRAINING_SPLITS: tuple[str, ...] = ("train", "val")

# Banner Layout Constants
BANNER_WIDTH: int = 72  # Total horizontal width in characters for the banner.
INNER_WIDTH: int = BANNER_WIDTH - 2  # Width available for content, excluding vertical border characters.
TEXT_WIDTH: int = BANNER_WIDTH - 4  # Usable width for text after accounting for borders and internal padding.

# Evaluation Metrics and environment variables.
GENERATIVE_EVALUATION_METRICS: frozenset[str] = frozenset(
    {
        "eval_json_valid",
        "eval_schema_valid",
    }
)
DEFAULT_REQUESTS_PER_MINUTE: int = 35  # Default throttle limit for outbound API requests.
PROJECT_ROOT_ENV_VAR: str = "VOC_PROJECT_ROOT"  # Env variable for project root.

# Mapping of metric names to whether a higher value indicates better performance.
METRIC_DIRECTIONS: dict[str, bool] = {
    "eval_loss": False,
    "eval_mean_token_accuracy": True,
    "eval_json_valid": True,
    "eval_schema_valid": True,
}

# Set of allowed logging levels for runtime configuration.
ALLOWED_LOG_LEVELS: frozenset[int] = frozenset(
    {
        logging.DEBUG,
        logging.INFO,
        logging.WARNING,
        logging.ERROR,
        logging.CRITICAL,
    }
)

# Hub-specific overrides.
EXPERIMENT_HUB_OVERRIDES: dict[str, bool] = {
    "upload_model": False,
    "upload_raw_dataset": False,
    "upload_processed_dataset": False,
}

# General execution and file constants.
SUPPORTED_FILE_TYPES: tuple[str, ...] = ("CSV", "JSONL", "JSON", "PARQUET")
MAX_BACKOFF_EXPONENT: int = 64
LOCAL_BACKEND_ID: str = "local"
EXIT_SUCCESS: int = 0
EXIT_ERROR: int = 1
EXIT_INCOMPLETE: int = 2
EXIT_INTERRUPTED: int = 130
SAFE_FILENAME_PART: re.Pattern[str] = re.compile(r"[A-Za-z0-9._-]+")
THINK_BLOCK = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL | re.IGNORECASE)

# List of metric keys to be included in the summary output
SUMMARY_METRICS: tuple[str, ...] = (
    "total_samples",
    "completed",
    "failed",
    "pending",
    "coverage",
    "json_valid_rate",
    "schema_valid_rate",
    "core_exact_match",
    "end_to_end_core_exact_match",
)

# Configuration keys that must remain constant when resuming a run.
RESUME_INVARIANT_KEYS: tuple[tuple[str, ...], ...] = (
    ("inference", "model"),
    ("inference", "source"),
    ("inference", "model_path"),
    ("inference", "experiment_artifact"),
    ("inference", "experiment_suffix"),
    ("inference", "generation", "max_new_tokens"),
    ("hub", "namespace"),
    ("hub", "fine_tuned_model_suffix"),
    ("dataset", "source"),
    ("dataset", "split"),
)
