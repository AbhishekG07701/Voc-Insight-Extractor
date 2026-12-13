# Imports
import hashlib
import logging
from dataclasses import dataclass, field

from datasets import Dataset

from src.config.evaluation import EvaluationConfig
from src.core.constants import SPLIT_COLUMN
from src.core.exceptions import EvaluationError
from src.core.schemas import GeneratedInsight
from src.evaluation.schemas import EvaluationSample, SkippedSample
from src.services.hub import HubDatasetService
from src.services.io import DataFrameConverter, FileIO

# Initialize module-level logger
logger = logging.getLogger(__name__)


@dataclass(slots=True)
class LoadedEvaluationData:
    """
    Container for loaded evaluation samples and skipped rows.
    """

    samples: list[EvaluationSample]
    skipped: list[SkippedSample] = field(default_factory=list)


class EvaluationDataLoader:
    """
    Loads, validates, and partitions evaluation data into samples.

    Reads the configured dataset split, generates sample identifiers,
    validates reference completions, and separates valid samples from rows
    that must be skipped.
    """

    def __init__(
        self,
        config: EvaluationConfig,
        *,
        io: FileIO | None = None,
        hub: HubDatasetService | None = None,
    ) -> None:
        """
        Initializes the loader with configuration and dependencies.

        Args:
            config (EvaluationConfig): Configuration settings for the dataset.
            io (FileIO | None): Optional IO handler for local tabular data.
            hub (HubDatasetService | None): Optional service for fetching data from a hub.
        """
        self._config = config
        self._io = io or FileIO(config.data.supported_types)
        self._hub = hub or HubDatasetService(config.hub)

    @staticmethod
    def make_sample_id(text: str, taken: set[str]) -> str:
        """
        Generates a unique identifier for a sample based on its SHA256 hash.

        Args:
            text (str): The input text of the sample.
            taken (set[str]): A set of already generated IDs to ensure uniqueness.

        Returns:
            str: A unique string acting as a sample identifier.
        """
        base = "s-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        candidate, suffix = base, 1

        # Increment suffix if a collision occurs within the current batch.
        while candidate in taken:
            suffix += 1
            candidate = f"{base}-{suffix}"
        return candidate

    def _load_split(self) -> Dataset:
        """
        Loads the specific split defined in the configuration.

        Raises:
            EvaluationError: If the requested split is missing or empty.

        Returns:
            Dataset: The loaded Dataset containing the specified split.
        """
        config = self._config
        split_name = config.dataset.split

        if config.dataset.source == "hub":
            # Retrieve processed splits from the hub.
            splits = self._hub.load_processed_splits()
            if split_name not in splits:
                raise EvaluationError(f"Evaluation split '{split_name}' is missing on the Hub.")
            split = splits[split_name]
        else:
            # Load local data from the processed file path.
            frame = self._io.read(config.paths.processed_data_path)

            # Verify the split column exists to ensure data integrity.
            # We do not perform a random split here to prevent train/test leakage.
            if SPLIT_COLUMN not in frame.columns:
                raise EvaluationError(
                    f"'{config.paths.processed_data_path}' has no '{SPLIT_COLUMN}' column. "
                    "Rebuild it with `voc train`; re-splitting here would risk train/test leakage."
                )

            # Filter the dataframe for the target split and remove the metadata column.
            selected = frame.loc[frame[SPLIT_COLUMN] == split_name].drop(columns=SPLIT_COLUMN)
            split = DataFrameConverter.to_dataset(selected)

        # Ensure the resulting dataset is not empty before returning.
        if len(split) == 0:
            raise EvaluationError(f"Evaluation split '{split_name}' is empty.")

        return split

    def load(self) -> LoadedEvaluationData:
        """
        Load and validate evaluation samples from the configured split.

        Iterates over the split rows, generates sample identifiers, skips rows
        with empty text or invalid reference completions, and enforces the
        configured sample limit.

        Returns:
            LoadedEvaluationData: A LoadedEvaluationData containing
                valid samples and skipped rows.

        Raises:
            EvaluationError: If no valid evaluation samples remain after validation.
        """
        # Read data configuration and load the target split.
        data_config = self._config.data
        split = self._load_split()

        # Extract text and completion columns from the split.
        texts, completions = split[data_config.text_column], split[data_config.completion_column]

        # Initialize sample accumulation state.
        limit = self._config.dataset.sample_limit
        samples: list[EvaluationSample] = []
        skipped: list[SkippedSample] = []
        taken: set[str] = set()

        # Process each row, enforcing the sample limit.
        for text, completion in zip(texts, completions, strict=True):
            if limit is not None and len(samples) >= limit:
                break

            # Generate and reserve a unique sample identifier.
            sample_id = self.make_sample_id(str(text), taken)
            taken.add(sample_id)

            # Skip rows with empty or whitespace-only text.
            if not str(text).strip():
                skipped.append(SkippedSample(sample_id=sample_id, reason="empty_text"))
                continue

            # Skip rows whose reference completion fails schema validation.
            try:
                GeneratedInsight.model_validate_json(completion)
            except ValueError:
                skipped.append(SkippedSample(sample_id=sample_id, reason="invalid_reference"))
                continue

            # Retain valid samples for evaluation.
            samples.append(EvaluationSample(sample_id, str(text), completion))

        # Log skipped rows when present.
        if skipped:
            logger.warning("Skipped %d evaluation row(s): see report.skipped_samples.", len(skipped))

        if not samples:
            raise EvaluationError("No valid evaluation samples after validation.")

        logger.info("Loaded %d evaluation samples (%d skipped).", len(samples), len(skipped))
        return LoadedEvaluationData(samples, skipped)
