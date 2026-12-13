# Imports
import json
import logging
from collections.abc import Mapping
from typing import Any

from datasets import DatasetDict

from src.config.data import DataConfig
from src.core.constants import COMPLETION_COLUMN, PROMPT_COLUMN, TRAINING_SPLITS
from src.core.exceptions import DatasetBuildError
from src.core.prompts import ChatPromptBuilder

# Initialize module-level logger
logger = logging.getLogger(__name__)


class ChatTemplateFormatter:
    """
    Formats datasets into prompt-completion pairs using templates.

    This class handles the transformation of raw text data into structured
    formats suitable for training, including filtering based on length constraints.
    """

    def __init__(
        self,
        data: DataConfig,
        max_length: int,
        enable_thinking: bool,
        prompt_builder: ChatPromptBuilder | None = None,
    ) -> None:
        """
        Initializes the formatter with configuration and templates.

        Args:
            data (DataConfig): Configuration settings containing column names and thresholds.
            max_length (int): The maximum allowed token length for samples.
            enable_thinking (bool): Whether to include reasoning chains in the prompt.
            prompt_builder (ChatPromptBuilder | None): The builder used to render chat templates.
        """
        self._data = data
        self._max_length = max_length
        self._enable_thinking = enable_thinking
        self._prompts = prompt_builder or ChatPromptBuilder()

    @staticmethod
    def convert_to_prompt_completion(
        batched_dataset: dict[str, list[Any]],
        tokenizer: Any,
        text_column_name: str,
        completion_column_name: str,
        prompt_builder: ChatPromptBuilder,
        enable_thinking: bool,
    ) -> dict[str, list[str]]:
        """
        Converts raw text into rendered prompt and completion strings.

        Args:
            batched_dataset (dict[str, list[Any]]): The batch of data.
            tokenizer (Any): The tokenizer instance for rendering.
            text_column_name (str): Name of the column containing prompt text.
            completion_column_name (str): Name of the column containing completion values.
            prompt_builder (ChatPromptBuilder): Chat prompt builder used to render prompts.
            enable_thinking (bool): Whether to include reasoning chains in the prompt.

        Returns:
            dict[str, list[str]]: A dictionary containing prompts and completions.
        """
        # Render text using the provided chat template
        prompts = prompt_builder.render(tokenizer, batched_dataset[text_column_name], enable_thinking)

        # Ensure completions are strings, serialize if necessary
        completions = [
            value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            for value in batched_dataset[completion_column_name]
        ]
        return {PROMPT_COLUMN: prompts, COMPLETION_COLUMN: completions}

    @staticmethod
    def identify_samples_within_limit(
        batched_data: dict[str, list[str]],
        tokenizer: Any,
        max_length: int,
        reserved_tokens: int = 1,
    ) -> list[bool]:
        """
        Identify samples whose combined tokenized length is within the limit.

        Args:
            batched_data (dict[str, list[str]]): Batched dataset containing prompt and completion columns.
            tokenizer (Any): Tokenizer used to encode combined prompt-completion strings.
            max_length (int): Maximum permitted token count, excluding reserved tokens.
            reserved_tokens (int): Number of additional tokens to reserve per sample.

        Returns:
            list[bool]: A list of booleans indicating whether each sample is within the limit.
        """
        # Combine prompt and completion to check total length
        combined = [
            prompt + completion
            for prompt, completion in zip(
                batched_data[PROMPT_COLUMN], batched_data[COMPLETION_COLUMN], strict=True
            )
        ]

        # Tokenize without truncation to get accurate counts
        encoded = tokenizer(
            combined,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            return_length=True,
        )
        lengths = encoded.get("length") or [len(ids) for ids in encoded["input_ids"]]
        return [length + reserved_tokens <= max_length for length in lengths]

    def _log_overlength_drops(self, counts_before: Mapping[str, int], filtered: DatasetDict) -> None:
        """
        Logs information about samples dropped for exceeding length limits.

        Args:
            counts_before (Mapping[str, int]): Number of samples per split before filtering.
            filtered (DatasetDict): Filtered DatasetDict containing retained samples.
        """
        limit = self._data.max_overlength_drop_fraction
        exceeded: list[str] = []

        for name, before in counts_before.items():
            if before == 0:
                continue

            dropped = before - len(filtered[name])
            if dropped == 0:
                continue

            # Determine severity based on the fraction of data lost
            fraction = dropped / before
            over_limit = fraction > limit
            if over_limit:
                exceeded.append(f"{name} ({fraction:.1%})")
            log = logger.error if over_limit else logger.warning
            log(
                "Dropped %d/%d (%.1f%%) samples in split '%s' exceeding %d tokens "
                "(truncated targets would corrupt JSON).",
                dropped,
                before,
                100 * fraction,
                name,
                self._max_length,
            )

        if exceeded:
            # Raised after the loop so every split's drop is logged before aborting.
            raise DatasetBuildError(
                f"Overlength filter exceeded max_overlength_drop_fraction={limit}: "
                f"{', '.join(exceeded)}. Raise max_sequence_length or raise the limit "
                "deliberately; training on the survivors biases the model against long emails."
            )

    def format(self, dataset: DatasetDict, tokenizer: Any, reserved_tokens_count: int = 1) -> DatasetDict:
        """
        Orchestrates the formatting of dataset splits into prompt-completion pairs.

        This method validates the presence of required splits, applies chat
        template transformation, and filters out samples that exceed length constraints.

        Args:
            dataset (DatasetDict): The input dataset containing the raw data.
            tokenizer (Any): The tokenizer instance used for processing text.
            reserved_tokens_count (int): Number of reserved tokens to account for per sample.

        Returns:
            DatasetDict: The formatted dataset containing only the required splits.

        Raises:
            DatasetBuildError: If formatting or filtering the dataset splits fails.
        """
        # Validate that all required training splits are present in the input dataset.
        missing = [name for name in TRAINING_SPLITS if name not in dataset]
        if missing:
            raise DatasetBuildError(f"Missing training split(s): {missing}")
        dataset = DatasetDict({name: dataset[name] for name in TRAINING_SPLITS})

        # Initialize environment and determine processing parameters.
        ChatPromptBuilder.ensure_chat_template(tokenizer)
        num_train = len(dataset["train"])
        num_proc = self._data.map_num_proc if num_train > self._data.map_num_proc_min_rows else None

        # Define execution options for dataset mapping and filtering.
        options: dict[str, Any] = {
            "batched": True,
            "batch_size": self._data.map_batch_size,
            "load_from_cache_file": self._data.load_from_cache,
            "num_proc": num_proc,
        }

        logger.info(
            "Formatting %d splits (%d train rows) with num_proc=%s.",
            len(dataset),
            num_train,
            num_proc,
        )

        try:
            # Transform the dataset into prompt-completion pairs using the template.
            formatted = dataset.map(
                self.convert_to_prompt_completion,
                fn_kwargs={
                    "tokenizer": tokenizer,
                    "text_column_name": self._data.text_column,
                    "completion_column_name": self._data.completion_column,
                    "prompt_builder": self._prompts,
                    "enable_thinking": self._enable_thinking,
                },
                remove_columns=list(dataset["train"].column_names),
                desc="Formatting to prompt-completion",
                **options,
            )

            # Filter out samples that exceed the maximum token length.
            counts_before = {name: len(split) for name, split in formatted.items()}
            formatted = formatted.filter(
                self.identify_samples_within_limit,
                fn_kwargs={
                    "tokenizer": tokenizer,
                    "max_length": self._max_length,
                    "reserved_tokens": reserved_tokens_count,
                },
                desc="Filtering overlength samples",
                **options,
            )
        except Exception as exc:
            logger.error("Formatting dataset splits failed.", exc_info=True)
            raise DatasetBuildError(f"Formatting dataset splits failed: {exc}") from exc

        self._log_overlength_drops(counts_before, formatted)
        return formatted
