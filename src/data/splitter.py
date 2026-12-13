# Imports
import logging

import pandas as pd
from datasets import DatasetDict

from src.config.data import DataConfig
from src.core.exceptions import DataValidationError
from src.services.io import DataFrameConverter

# Initialize the module-level logger
logger = logging.getLogger(__name__)


class DatasetSplitter:
    """
    Handles the splitting of formatted dataset into train, validation, and test sets.

    Validates that the input DataFrame is non-empty and contains all required columns,
    shuffles the data using a configured seed, and divides it according to the configured
    training fraction.
    """

    def __init__(self, data: DataConfig) -> None:
        """
        Initializes the splitter with configuration.

        Args:
            data (DataConfig): Configuration containing split parameters.
        """
        self._data = data

    def split(self, dataframe: pd.DataFrame) -> DatasetDict:
        """
        Splits the provided DataFrame into train, validation, and test sets.

        Args:
            dataframe (pd.DataFrame): Formatted DataFrame containing prompt-completion data.

        Returns:
            DatasetDict: A dictionary containing 'train', 'val', and 'test' splits.

        Raises:
            DataValidationError: If the DataFrame is empty, is missing required columns,
                or if train_frac leaves no remainder to split.
        """
        # Validate input data
        if dataframe.empty:
            raise DataValidationError("Cannot split an empty dataset.")

        # Ensure all required columns exist
        missing = self._data.required_columns - set(dataframe.columns)
        if missing:
            raise DataValidationError(
                f"Missing required columns: {missing}. Available: {sorted(dataframe.columns)}"
            )

        # Prepare and shuffle the dataset using configured seed
        seed = self._data.seed
        dataset = DataFrameConverter.to_dataset(dataframe).shuffle(seed=seed)

        # Calculate remainder and perform the primary train split
        remainder = 1.0 - self._data.train_frac
        if remainder <= 0:
            raise DataValidationError(f"train_frac={self._data.train_frac} leaves no remainder to split")
        train_remainder = dataset.train_test_split(test_size=remainder, seed=seed)
        splits = DatasetDict({"train": train_remainder["train"]})
        remaining = train_remainder["test"]

        # Split the remaining data into validation and test sets
        if self._data.test_frac > 0:
            relative = self._data.test_frac / remainder
            logger.info(
                "Splitting remainder — Test fraction: %.3f (relative: %.3f)",
                self._data.test_frac,
                relative,
            )
            val_test = remaining.train_test_split(test_size=relative, seed=seed)
            splits["val"] = val_test["train"]
            splits["test"] = val_test["test"]
        else:
            splits["val"] = remaining
            splits["test"] = remaining.select([])

        # Log split results and verify total count integrity
        logger.info(
            "Dataset splits — Train: %d, Validation: %d, Test: %d",
            len(splits["train"]),
            len(splits["val"]),
            len(splits["test"]),
        )
        total = sum(len(split) for split in splits.values())
        if total != len(dataframe):
            logger.warning("Split count mismatch: %d total in splits vs %d original", total, len(dataframe))
        return splits
