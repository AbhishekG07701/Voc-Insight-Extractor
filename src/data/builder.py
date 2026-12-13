# Imports
import logging

import pandas as pd
from pydantic import ValidationError

from src.config.data import DataConfig
from src.core.exceptions import DataValidationError
from src.core.schemas import GeneratedInsight
from src.services.io import DataFrameConverter

# Initialize module-level logger
logger = logging.getLogger(__name__)


class PromptCompletionBuilder:
    """
    Builds prompt-completion DataFrames from raw data and insight fields.

    This class handles the normalization of input data, filtering of invalid
    entries, and the serialization of insight fields into JSON format.
    """

    def __init__(self, data: DataConfig) -> None:
        """
        Initialize the builder with data configuration.

        Args:
            data (DataConfig): The configuration object containing schemas and constraints.
        """
        self._data: DataConfig = data

    def build(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """
        Processes a DataFrame to generate serialized prompt-completion pairs.

        The method normalizes missing values, filters out rows with empty or whitespace
        text, and validates specific insight fields against the GeneratedInsight schema.

        Args:
            dataframe (pd.DataFrame): The raw input data to be processed.

        Returns:
            pd.DataFrame: A DataFrame containing only the text and completion columns.

        Raises:
            DataValidationError: If the required text column is missing or if
                rows fail JSON serialization.
        """
        text_column = self._data.text_column
        completion_column = self._data.completion_column
        max_reported = self._data.max_reported_errors

        # Validate that the required text column exists in the input frame.
        if text_column not in dataframe.columns:
            raise DataValidationError(
                f"DataFrame must contain the '{text_column}' column. "
                f"Available columns: {list(dataframe.columns)}"
            )

        # Normalize missing values across the frame before filtering.
        normalized = DataFrameConverter.normalize_missing_values(dataframe)

        # Identify rows with non-empty, non-whitespace text after normalization.
        valid_text = normalized[text_column].fillna("").astype(str).str.strip().ne("")
        dropped = int((~valid_text).sum())
        if dropped > 0:
            logger.warning(
                "Dropped %d row(s) with empty or whitespace-only '%s' text.",
                dropped,
                text_column,
            )

        # Retain only valid rows and reset the positional index.
        normalized = normalized.loc[valid_text].reset_index(drop=True)

        # Determine which configured insight fields are present in the data.
        insight_columns = [c for c in self._data.insight_fields if c in normalized.columns]

        serialized: list[str] = []
        errors: list[tuple[int, str]] = []

        # Serialize each row's available insight fields into JSON.
        for row_index, record in enumerate(normalized[insight_columns].to_dict("records")):
            payload = {key: value for key, value in record.items() if value is not None}
            try:
                serialized.append(GeneratedInsight.model_validate(payload).model_dump_json())
            except ValidationError as exc:
                errors.append((row_index, str(exc)))

        # Raise if any rows failed serialization, reporting a bounded preview.
        if errors:
            preview = "; ".join(f"row {idx}: {msg}" for idx, msg in errors[:max_reported])
            raise DataValidationError(
                f"{len(errors)} row(s) failed JSON serialization. "
                f"First {min(len(errors), max_reported)}: {preview}"
            )

        # Attach serialized insights as the completion column.
        normalized[completion_column] = serialized

        logger.info(
            "Built prompt-completion frame with %d rows over %d insight fields.",
            len(normalized),
            len(insight_columns),
        )

        # Return only the source text and generated completion columns.
        return normalized[[text_column, completion_column]]
