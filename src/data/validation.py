# Imports
import logging
from collections.abc import Callable
from typing import Any

import pandas as pd
from datasets import DatasetDict
from pydantic import BaseModel, ValidationError

from src.config.data import DataConfig
from src.core.exceptions import DataValidationError
from src.core.schemas import RawTicketRecord, TicketInsight
from src.services.io import DataFrameConverter

# Initialize the module-level logger
logger = logging.getLogger(__name__)


def coerce_to_string(value: Any) -> str | None:
    """
    Converts a given value to a string if it is not None.

    Args:
        value (Any): The input value to be converted.

    Returns:
        str | None: The string representation of the value, or None if the input is None.
    """
    return str(value) if value is not None else None


class RecordValidator:
    """
    Validates DataFrame records against Pydantic schemas.

    Normalizes missing values, transforms each row into a schema payload, validates
    against the provided Pydantic model, and either returns a cleaned DataFrame of
    valid records or raises an error when the invalid fraction exceeds a configured threshold.
    """

    def __init__(self, data: DataConfig) -> None:
        """
        Initializes the validator with data configuration.

        Args:
            data (DataConfig): The configuration object.
        """
        self._data = data

    def validate_records(
        self,
        input_dataframe: pd.DataFrame,
        schema_model: type[BaseModel],
        row_transformer: Callable[[dict[str, Any]], dict[str, Any]],
        context: str,
    ) -> pd.DataFrame:
        """
        Validate every row of a DataFrame against a Pydantic schema.

        Normalizes the input, transforms each row via the provided row transformer,
        and validates it against the Pydantic model. If the error rate exceeds
        the threshold in the configuration, a DataValidationError is raised.

        Args:
            input_dataframe (pd.DataFrame): The source DataFrame containing rows to validate.
            schema_model (type[BaseModel]):The Pydantic model class used to validate each row.
            row_transformer (Callable[[dict[str, Any]], dict[str, Any]]): A function
                that transforms a raw dictionary into the format expected by the schema.
            context (str): Descriptive context for logging and error reporting.

        Returns:
            pd.DataFrame: A DataFrame containing only successfully validated records.

        Raises:
            DataValidationError: If the fraction of invalid records exceeds the threshold.
        """
        logger.info("Initiating record validation for context: %s", context)

        # Normalize the input data to ensure consistent processing
        normalized = DataFrameConverter.normalize_missing_values(input_dataframe)
        valid_records: list[dict[str, Any]] = []
        errors: list[tuple[int, str]] = []

        # Iterate through records to transform and validate each
        for row_index, row in enumerate(normalized.to_dict(orient="records")):
            try:
                transformed_data = row_transformer(row)
                validated = schema_model.model_validate(transformed_data)
                valid_records.append(validated.model_dump(mode="json"))
            except ValidationError as exc:
                errors.append((row_index, str(exc)))

        # Handle validation results based on the configured error rate threshold
        if errors:
            max_reported = self._data.max_reported_errors
            drop_fraction = len(errors) / len(input_dataframe)
            preview = "; ".join(f"row {idx}: {msg}" for idx, msg in errors[:max_reported])
            summary = (
                f"{context}: {len(errors)}/{len(input_dataframe)} row(s) "
                f"({drop_fraction:.1%}) failed validation. First {min(len(errors), max_reported)}: {preview}"
            )
            if drop_fraction > self._data.max_invalid_record_fraction:
                raise DataValidationError(
                    f"{summary} Exceeds max_invalid_record_fraction="
                    f"{self._data.max_invalid_record_fraction}; fix the source data "
                    "or the schema instead of training on biased subset."
                )
            logger.warning("Validation completed with recoverable errors: %s", summary)

        if valid_records:
            return pd.DataFrame(valid_records).reset_index(drop=True)

        # Return empty DataFrame if no records passed
        return input_dataframe.iloc[0:0].copy()

    def validate_raw_tickets(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """
        Validates raw support ticket data against RawTicketRecord schema.

        This function processes a dataframe, maps rows to the required format,
        performs validation using RawTicketRecord, and renames columns to match the configuration.

        Args:
            dataframe (pd.DataFrame): The input dataframe containing raw ticket records.

        Returns:
            pd.DataFrame: A validated dataframe with renamed columns.
        """
        # Resolve configured column names from data settings.
        merge_key, text_column = self._data.merge_key, self._data.text_column

        # Define how to map dataframe columns to schema fields
        def to_payload(row: dict[str, Any]) -> dict[str, Any]:
            return {
                "ticket_id": coerce_to_string(row.get(merge_key)),
                "text": row.get(text_column),
            }

        logger.info("Initiating validation for %d raw tickets.", len(dataframe))
        validated = self.validate_records(dataframe, RawTicketRecord, to_payload, "Raw data")

        if validated.empty:
            logger.warning("Validation returned an empty dataframe for raw tickets.")
            return validated

        result = validated.rename(columns={"ticket_id": merge_key, "text": text_column})
        logger.info("Successfully validated %d raw tickets.", len(result))
        return result

    def validate_ticket_insights(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """
        Validates ticket insights against TicketInsight schema.

        This function extracts insight fields defined in the config,
        validates them against TicketInsight, and ensures the merge key exists.

        Args:
            dataframe (pd.DataFrame): The input dataframe containing ticket insights.

        Returns:
            pd.DataFrame: A validated dataframe with the merge key renamed.
        """
        # Resolve the configured merge key from data settings.
        merge_key = self._data.merge_key

        # Filter for non-null fields and map the ID
        def to_payload(row: dict[str, Any]) -> dict[str, Any]:
            payload = {name: row[name] for name in self._data.insight_fields if row.get(name) is not None}
            payload["ticket_id"] = coerce_to_string(row.get(merge_key))
            return payload

        logger.info("Initiating validation for %d ticket insights.", len(dataframe))
        validated = self.validate_records(dataframe, TicketInsight, to_payload, "Insights data")

        if validated.empty:
            logger.warning("Validation returned an empty dataframe for ticket insights.")
            return validated

        result = validated.rename(columns={"ticket_id": merge_key})
        logger.info("Successfully validated %d ticket insights.", len(result))
        return result


class DatasetIntegrityValidator:
    """
    Validates that dataset splits contain required splits and columns.

    Checks that all required split names are present in a DatasetDict and that
    each split contains all required columns.
    """

    def __init__(self, data: DataConfig) -> None:
        """
        Initializes the validator.

        Args:
            data (DataConfig): The configuration object.
        """
        self._data = data

    def validate_splits(self, dataset: DatasetDict) -> None:
        """
        Validates that a DatasetDict contains all required splits and columns.

        This function ensures that the provided dataset conforms to the
        requirements defined in the configuration before proceeding with training.

        Args:
            dataset (DatasetDict): The dataset to validate.

        Raises:
            DataValidationError: If a required split or column is missing.
        """
        # Identify which required splits are absent from the provided dataset
        missing_splits = set(self._data.required_splits) - set(dataset.keys())
        if missing_splits:
            raise DataValidationError(
                f"Dataset is missing required split(s): {sorted(missing_splits)}. "
                f"Available: {sorted(dataset.keys())}"
            )

        # Check each split for required columns
        for name, split in dataset.items():
            missing = set(self._data.required_columns) - set(split.column_names)
            if missing:
                raise DataValidationError(
                    f"Split '{name}' is missing required column(s): {sorted(missing)}. "
                    f"Available: {split.column_names}"
                )
        logger.info("Dataset validation successful for all splits and columns.")
