# Imports
import math
from typing import Literal

from pydantic import Field, computed_field, model_validator

from src.config.base import BaseConfig
from src.core.constants import DEFAULT_RANDOM_SEED, SUPPORTED_FILE_TYPES
from src.core.schemas import InsightFields


class DatasetColumnsConfig(BaseConfig):
    """
    Configuration for column schema names within the processed dataset.

    Attributes:
        text_column (str): The name of the column containing the input text.
        completion_column (str): The name of the column containing the target response.
    """

    text_column: str = Field(default="text")
    completion_column: str = Field(default="completion")

    @computed_field
    @property
    def required_columns(self) -> set[str]:
        """
        Returns a set of all mandatory column names for processing.

        Returns:
            set[str]: A set containing text and completion keys.
        """
        return {self.text_column, self.completion_column}


class DataConfig(DatasetColumnsConfig):
    """
    Configuration settings for dataset processing and loading.

    This class defines how data is loaded, split into validation sets,
    and processed during the mapping execution stages.

    Attributes:
        merge_key (str): Column used to join the raw ticket text with its extracted insights.
        insight_fields (list[str]): List of field names to serialize.
        load_from (str): The source of the data ("local" disk or the Hub).
        load_from_cache (bool): Whether to force dataset reprocessing to avoid silent cache collisions.
        required_splits (set[str]): Split names that must exist when loading the dataset from Hub.
        train_frac (float): Fraction of the merged dataset used for training.
        val_frac (float): Fraction of the merged dataset used for validation.
        test_frac (float): Fraction of the merged dataset held out for testing.
        seed (int): Random seed for reproducibility.
        supported_types (list[str]): List of file formats supported  by I/O helpers.
        map_batch_size (int): Batch size for ``datasets.Dataset.map``.
        map_num_proc (int): Number of processes for ``datasets.Dataset.map``.
        map_num_proc_min_rows (int): Minimum number of rows before multiprocessing is used.
        max_invalid_record_fraction (float): Max allowed fraction of invalid records.
        max_overlength_drop_fraction (float): Max allowed fraction of records to drop due to length.
        max_reported_errors (int): Maximum number of errors to report before halting.
    """

    # Schema definition
    merge_key: str = Field(default="ticket_id")
    insight_fields: list[str] = Field(
        default_factory=lambda: list(InsightFields.model_fields),
    )

    # Data sourcing and caching strategy
    load_from: Literal["local", "hub"] = Field(default="local")
    load_from_cache: bool = Field(default=False)
    required_splits: set[str] = Field(default_factory=lambda: {"train", "val", "test"})

    # Data splitting proportions
    train_frac: float = Field(default=0.85, ge=0.0, lt=1.0)
    val_frac: float = Field(default=0.1, gt=0.0, lt=1.0)
    test_frac: float = Field(default=0.05, ge=0.0, lt=1.0)

    # Execution reproducibility and supported file formats
    seed: int = Field(default=DEFAULT_RANDOM_SEED, ge=0)
    supported_types: list[str] = Field(default_factory=lambda: list(SUPPORTED_FILE_TYPES))

    # Processing and performance optimization parameters
    map_batch_size: int = Field(default=1000, ge=1)
    map_num_proc: int = Field(default=2, ge=1)
    map_num_proc_min_rows: int = Field(default=5000, ge=1)

    # Error handling and quality thresholds
    max_invalid_record_fraction: float = Field(default=0.02, ge=0.0, le=1.0)
    max_overlength_drop_fraction: float = Field(default=0.05, ge=0.0, le=1.0)
    max_reported_errors: int = Field(default=5, ge=1)

    @model_validator(mode="after")
    def validate_split_fractions(self) -> "DataConfig":
        """
        Validates that the split fractions sum to exactly 1.0.

        Returns:
            DataConfig: The validated instance.

        Raises:
            ValueError: If the sum of fractions is not close to 1.0.
        """
        # Calculate the total sum of all defined split fractions
        total = self.train_frac + self.val_frac + self.test_frac

        # Use math.isclose to account for floating-point precision errors.
        if not math.isclose(total, 1.0, rel_tol=1e-9):
            raise ValueError(f"train_frac + val_frac + test_frac must equal 1.0, got {total}")
        return self
