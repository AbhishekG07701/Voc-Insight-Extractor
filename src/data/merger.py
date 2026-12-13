# Imports
import logging

import pandas as pd

from src.core.exceptions import DatasetBuildError, DataValidationError

# Initialize the module-level logger
logger = logging.getLogger(__name__)


class DatasetMerger:
    """
    Handles the merging of multiple dataset sources.

    This class provides methods to merge raw data with insight data
    based on a common key, ensuring data integrity and uniqueness.
    """

    @staticmethod
    def _validate_inputs(left: pd.DataFrame, right: pd.DataFrame, merge_key: str) -> None:
        """
        Validate that both DataFrames are non-empty and contain the merge key.

        Args:
            left (pd.DataFrame): The left DataFrame to validate.
            right (pd.DataFrame): The right DataFrame to validate.
            merge_key (str): The column name used for joining the DataFrames.

        Raises:
            TypeError: If either input is not a pandas DataFrame.
            DataValidationError: If either DataFrame is empty or missing the
                merge key column.
        """
        # Validate that inputs are pandas DataFrames
        for frame, label in ((left, "left_dataframe"), (right, "right_dataframe")):
            if not isinstance(frame, pd.DataFrame):
                raise TypeError(f"{label} must be a DataFrame, got {type(frame).__name__}")

            # Check if the dataframes are empty
            if frame.empty:
                raise DataValidationError(f"{label} is empty and cannot be merged")

            # Ensure the merge key exists in the dataframe columns
            if merge_key not in frame.columns:
                raise DataValidationError(
                    f"{label} is missing merge column '{merge_key}'. Available columns: {list(frame.columns)}"
                )

    def merge(
        self,
        left_dataframe: pd.DataFrame,
        right_dataframe: pd.DataFrame,
        merge_key: str,
        text_column: str,
    ) -> pd.DataFrame:
        """
        Merge raw and insight DataFrames on a shared key.

        Performs an inner join on `merge_key` with 1:1 validation, logs
        unmatched records from either side, removes duplicate rows sharing
        identical `text_column` values, and returns the deduplicated result.

        Args:
            left_dataframe (pd.DataFrame): The raw data DataFrame.
            right_dataframe (pd.DataFrame): The insight data DataFrame.
            merge_key (str): The column name used to join both DataFrames.
            text_column (str): The column used to identify and drop duplicate rows.

        Returns:
            pd.DataFrame: A deduplicated DataFrame containing matched records.

        Raises:
            DataValidationError: If validation fails, no matching keys are
                found, or the merge key is not unique on both sides.
            DatasetBuildError: If an unexpected error occurs during merging.
        """
        # Perform pre-merge input validation
        self._validate_inputs(left_dataframe, right_dataframe, merge_key)

        # Calculate and log unmatched records for debugging purposes
        unmatched_left = int((~left_dataframe[merge_key].isin(right_dataframe[merge_key])).sum())
        unmatched_right = int((~right_dataframe[merge_key].isin(left_dataframe[merge_key])).sum())

        if unmatched_left or unmatched_right:
            logger.warning(
                "Unmatched records discarded: %d raw records without insight, "
                "%d insight records without raw data.",
                unmatched_left,
                unmatched_right,
            )

        # Execute inner merge with strict 1:1 relationship validation
        try:
            merged = pd.merge(
                left=left_dataframe,
                right=right_dataframe,
                how="inner",
                on=merge_key,
                validate="1:1",
            )
        except pd.errors.MergeError as exc:
            raise DataValidationError(
                f"Merge key '{merge_key}' must be unique on both sides (1:1 validation): {exc}"
            ) from exc

        except Exception as exc:
            raise DatasetBuildError(
                f"An unexpected error occurred while merging DataFrames on '{merge_key}': {exc}"
            ) from exc

        # Ensure the merge operation produced any results
        if merged.empty:
            raise DataValidationError(
                f"No matching keys found for '{merge_key}'. {len(left_dataframe)} raw rows and "
                f"{len(right_dataframe)} insight rows produced 0 pairs."
            )

        # Deduplicate based on the specific text content column
        unique = merged.drop_duplicates(subset=[text_column], keep="first", ignore_index=True)
        dropped = len(merged) - len(unique)
        if dropped > 0:
            logger.info(
                "Dropped %d duplicate row(s) sharing identical content in '%s'.", dropped, text_column
            )

        logger.info(
            "Merge complete: %d raw rows x %d insight rows -> %d matched records on '%s'.",
            len(left_dataframe),
            len(right_dataframe),
            len(unique),
            merge_key,
        )

        return unique
