# Imports
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    computed_field,
    field_validator,
)

from src.core.exceptions import ConfigurationError
from src.core.types import BaseModelType


class BaseConfig(BaseModel):
    """
    Base configuration class for application settings.

    Attributes:
        model_config (ConfigDict): Pydantic configuration settings.
    """

    model_config: ConfigDict = ConfigDict(extra="forbid")


class PathConfig(BaseConfig):
    """
    Configuration for managing project paths and filenames.

    This class ensures standardization of directory structures across the
    project. It handles the dynamic generation of paths for data,
    models, and logging artifacts.

    Attributes:
        project_root (Path): The root directory for all project artifacts.
        raw_data_filename (str): Filename for raw support ticket data.
        insights_filename (str): Filename for extracted ticket insights.
        processed_data_filename (str): Filename for the final processed dataset.
    """

    # Root directory path
    project_root: Path = Field(
        default_factory=lambda: Path(__file__).parents[2],
        description="Root directory for all project artifacts.",
    )

    # Filenames for various data stages
    raw_data_filename: str = Field(
        default="support_tickets.jsonl",
        description="Filename for raw support ticket data.",
    )
    insights_filename: str = Field(
        default="ticket_insights.jsonl",
        description="Filename for extracted ticket insights.",
    )
    processed_data_filename: str = Field(
        default="processed_dataset.jsonl",
        description="Filename for the final processed dataset.",
    )

    @field_validator("project_root")
    @classmethod
    def resolve_root(cls, value: Path) -> Path:
        """
        Expands and resolves the project root path.

        Args:
            value (Path): The path to resolve.

        Returns:
            Path: The expanded and resolved path.
        """
        return value.expanduser().resolve()

    @computed_field
    @property
    def log_dir(self) -> Path:
        """
        Absolute path to the directory where log files are persisted.

        Returns:
            Path: The path to the log directory.
        """
        return self.project_root / "logs"

    @computed_field
    @property
    def data_dir(self) -> Path:
        """
        Absolute path to the directory for raw and processed datasets.

        Returns:
            Path: The path to the data directory.
        """
        return self.project_root / "data"

    @computed_field
    @property
    def model_dir(self) -> Path:
        """
        Absolute path to the directory for saved model checkpoints.

        Returns:
            Path: The path to the model directory.
        """
        return self.project_root / "model"

    @computed_field
    @property
    def results_dir(self) -> Path:
        """
        Absolute path to the directory for evaluation results.

        Returns:
            Path: The path to the directory where evaluation results are stored.
        """
        return self.project_root / "results"

    @computed_field
    @property
    def raw_data_dir(self) -> Path:
        """
        Calculates the path for unprocessed input files.

        Returns:
            Path: The filesystem path to the raw data directory.
        """
        return self.data_dir / "raw"

    @computed_field
    @property
    def processed_data_dir(self) -> Path:
        """
        Calculates the path for processed dataset files.

        Returns:
            Path: The filesystem path to the processed data directory.
        """
        return self.data_dir / "processed"

    @computed_field
    @property
    def raw_data_path(self) -> Path:
        """
        Full file path for the raw support tickets JSONL file.

        Returns:
            Path: The path to the raw data file.
        """
        return self.raw_data_dir / self.raw_data_filename

    @computed_field
    @property
    def insights_path(self) -> Path:
        """
        Full file path for the pre-extracted ticket insights JSONL file.

        Returns:
            Path: The path to the insights file.
        """
        return self.raw_data_dir / self.insights_filename

    @computed_field
    @property
    def processed_data_path(self) -> Path:
        """
        Full file path for the fully processed (merged + formatted) dataset.

        Returns:
            Path: The path to the processed dataset file.
        """
        return self.processed_data_dir / self.processed_data_filename


def apply_overrides(
    model: BaseModelType,
    overrides: Mapping[str, Any],
) -> BaseModelType:
    """
    Apply overrides to an existing configuration model instance.

    Args:
        model (BaseModelType): The existing configuration model instance to override.
        overrides (Mapping[str, Any]): A mapping of attribute names to values.

    Returns:
        BaseModelType: A new model instance with the overrides applied.

    Raises:
        ConfigurationError: If the overrides are invalid for the model type.
    """
    # Exclude computed fields because they are dynamically evaluated properties
    # and cannot be passed back as raw input attributes during initialization.
    computed_names = set(type(model).model_computed_fields)

    # Unpack the serialized model state first so that the provided overrides
    # take precedence while preserving all unchanged original attributes.
    merged = {**model.model_dump(exclude=computed_names), **overrides}
    try:
        # Re-instantiate through the model class to preserve the
        # exact subclass identity and enforce all validation constraints.
        return type(model).model_validate(merged)
    except ValidationError as error:
        raise ConfigurationError(f"Overrides are invalid for {type(model).__name__}: {error}") from error
