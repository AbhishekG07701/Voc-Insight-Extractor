# Imports
import logging

import pandas as pd
from datasets import DatasetDict

from src.config.finetuning import FineTuningConfig
from src.core.constants import SPLIT_COLUMN
from src.data.builder import PromptCompletionBuilder
from src.data.merger import DatasetMerger
from src.data.splitter import DatasetSplitter
from src.data.validation import DatasetIntegrityValidator, RecordValidator
from src.services.hub import HubDatasetService
from src.services.io import DataFrameConverter, FileIO

# Initialize the module-level logger
logger = logging.getLogger(__name__)


class DatasetBuildPipeline:
    """
    Orchestrates the dataset building pipeline.

    This pipeline manages the loading, validation, merging, formatting,
    and splitting of raw data and insights into a final dataset.
    """

    def __init__(
        self,
        config: FineTuningConfig,
        *,
        io: FileIO | None = None,
        hub: HubDatasetService | None = None,
    ) -> None:
        """
        Initializes the pipeline with configuration and services.

        Args:
            config (FineTuningConfig): The fine-tuning pipeline configuration object.
            io (FileIO): File I/O service used to read and write local datasets.
            hub (HubDatasetService): Hugging Face Hub service used to publish or load datasets.
        """
        self._config = config
        self._io = io or FileIO(config.data.supported_types)
        self._hub = hub or HubDatasetService(config.hub)
        self._validator = RecordValidator(config.data)
        self._integrity = DatasetIntegrityValidator(config.data)
        self._merger = DatasetMerger()
        self._builder = PromptCompletionBuilder(config.data)
        self._splitter = DatasetSplitter(config.data)

    def prepare_merged_dataset(self) -> pd.DataFrame:
        """
        Loads, validates, and merges raw tickets with ticket insights.

        Returns:
            pd.DataFrame: The merged DataFrame containing raw and insight data.

        Raises:
            DataValidationError: If either DataFrame is empty or missing the
                merge key column.
        """
        paths, data = self._config.paths, self._config.data

        # Load and validate raw support tickets
        raw = self._validator.validate_raw_tickets(self._io.read(paths.raw_data_path))
        logger.info("Loaded and validated raw data: %d rows", len(raw))

        # Load and validate insight data
        insights = self._validator.validate_ticket_insights(self._io.read(paths.insights_path))
        logger.info("Loaded and validated insights data: %d rows", len(insights))

        # Merge the datasets based on the configured key
        return self._merger.merge(raw, insights, data.merge_key, data.text_column)

    def publish_datasets(self, merged: pd.DataFrame, splits: DatasetDict) -> None:
        """
        Uploads raw and processed datasets to the Hugging Face Hub if enabled.

        Args:
            merged (pd.DataFrame): The merged raw DataFrame to publish.
            splits (DatasetDict): The processed train/validation/test splits to publish.
        """
        hub = self._config.hub

        # Check if any uploading is enabled in the configuration
        if not (hub.upload_raw_dataset or hub.upload_processed_dataset):
            logger.info("Dataset upload is disabled in the configuration. Skipping process.")
            return

        # Upload raw merged data to the hub
        if hub.upload_raw_dataset:
            self._hub.publish(
                DataFrameConverter.to_dataset(merged),
                "raw",
                hub.raw_dataset_repo_id,
                "Upload raw support tickets",
            )

        # Upload the processed splits to the hub
        if hub.upload_processed_dataset:
            self._hub.publish(
                splits,
                "processed",
                hub.processed_dataset_repo_id,
                "Upload processed train/val/test splits",
            )

    def _to_split_frame(self, splits: DatasetDict) -> pd.DataFrame:
        """
        Converts a DatasetDict into a single concatenated pandas DataFrame.

        Iterates through each split, converts the individual split to a
        pandas DataFrame, and injects a column identifying the split name.

        Args:
            splits (DatasetDict): The processed train/validation/test splits.

        Returns:
            pd.DataFrame: A single DataFrame containing data from all splits,
                with a reset index.
        """
        frames = []
        for name, split in splits.items():
            # Convert the current split to a pandas DataFrame and add
            # the split identifier column using dynamic keyword assignment.
            df = split.to_pandas().assign(**{SPLIT_COLUMN: name})
            frames.append(df)

        # Combine all individual split DataFrames into one continuous object.
        return pd.concat(frames, ignore_index=True)

    def build_local_splits(self) -> DatasetDict:
        """
        Orchestrates the pipeline for preparing and splitting the local dataset.

        This function coordinates the end-to-end workflow: merging raw data,
        transforming it into a structured prompt-completion format, splitting
        the data into subsets, validating the structure, and
        persisting results both locally and to remote hub.

        Returns:
            DatasetDict: The processed dataset containing train/val/test splits.
        """
        logger.info("Starting the local dataset split process.")

        # Prepare and merge raw data
        merged = self.prepare_merged_dataset()

        # Format data into prompt-completion pairs
        formatted = self._builder.build(merged)

        # Split the data into training, validation, and test sets
        splits = self._splitter.split(formatted)

        # Validate the integrity of the final splits
        self._integrity.validate_splits(splits)

        # Persist the formatted data to local storage
        self._io.write(
            self._to_split_frame(splits),
            self._config.paths.processed_data_path
        )

        # Publish results to the hub
        self.publish_datasets(merged, splits)

        logger.info("Local dataset split process completed successfully.")
        return splits

    def build_splits(self) -> DatasetDict:
        """
        Retrieves dataset splits based on the configured source (Hub or Local).

        This function determines whether to fetch datasets from the Hugging Face
        Hub or process local files based on the configuration settings.

        Returns:
            DatasetDict: The loaded dataset containing at least train and val splits.
        """
        # Determine whether to fetch from the Hub or process locally
        if self._config.data.load_from == "hub":
            logger.info("Fetching dataset from Hugging Face Hub.")
            splits = self._hub.load_processed_splits()
            self._integrity.validate_splits(splits)
            return splits

        # Fallback to local processing if hub source is not specified
        logger.info("Processing dataset from local storage.")
        return self.build_local_splits()
