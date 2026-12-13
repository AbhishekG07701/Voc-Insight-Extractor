# Imports
import logging
from typing import Any

from src.core.constants import LABEL_IGNORE_INDEX

# Initialize the module-level logger
logger = logging.getLogger(__name__)


class LossMaskVerifier:
    """
    Diagnostic utility for verifying loss masking on tokenized samples.

    Inspects a single sample from a trainer's dataset to determine which tokens
    contribute to the loss, decodes the trained span, and logs warnings or
    errors when the masking configuration appears problematic. It detects
    empty masks, full-sequence training, misaligned prompt/completion boundaries,
    and missing EOS tokens.
    """

    def __init__(self, label_ignore_index: int = LABEL_IGNORE_INDEX) -> None:
        """
        Initialize the verifier.

        Args:
            label_ignore_index (int): Label used to mark tokens that should not
                contribute to the loss. Defaults to LABEL_IGNORE_INDEX.
        """
        self._ignore_index = label_ignore_index

    def verify(self, trainer: Any, tokenizer: Any, sample_index: int = 0) -> None:
        """
        Inspect one tokenized training sample and log masking diagnostics.

        Retrieves the sample at `sample_index` from the trainer's training
        dataset, derives the trained token span from either `completion_mask`
        or `labels`, and logs warnings or errors for common masking problems.

        Args:
            trainer (Any): Trainer object exposing train_dataset attribute.
            tokenizer (Any): Tokenizer used to decode trained token IDs.
            sample_index (int): Index of the sample to inspect. Defaults to 0.
        """
        try:
            # Retrieve the tokenized sample and its input token IDs.
            sample = trainer.train_dataset[sample_index]

            # Abort early if the sample lacks input IDs.
            input_ids = sample.get("input_ids")
            if input_ids is None:
                logger.warning(
                    "Tokenized sample at index %d has no input_ids; cannot verify masking.",
                    sample_index,
                )
                return

            # Derive the trained mask from completion_mask or fall back to labels.
            if "completion_mask" in sample:
                trained_mask = [bool(flag) for flag in sample["completion_mask"]]

            elif "labels" in sample:
                trained_mask = [label != self._ignore_index for label in sample["labels"]]

            else:
                logger.warning(
                    "No completion_mask or labels found in tokenized sample at index %d (columns=%s).",
                    sample_index,
                    list(sample.keys()),
                )
                return

            # Extract the subset of tokens that contribute to the loss.
            trained_ids = [tok for tok, flag in zip(input_ids, trained_mask, strict=False) if flag]
            trained_text = tokenizer.decode(trained_ids)

            # Log summary statistics about the trained span.
            logger.info(
                "Masking check: %d/%d tokens trained. Trained span starts: %r",
                len(trained_ids),
                len(input_ids),
                trained_text[:100],
            )

            # Log errors for common masking misconfigurations.
            if not trained_ids:
                logger.error("Loss mask is EMPTY: the model will learn nothing from this sample.")

            elif len(trained_ids) == len(input_ids):
                logger.error("Loss covers the ENTIRE sequence: the prompt is being trained on.")

            # Warn if the trained span does not appear to start with a JSON object.
            if trained_ids and not trained_text.lstrip().startswith("{"):
                logger.error(
                    "Trained span does not start with '{': prompt/completion boundary may be misaligned."
                )

            # Warn if the sequence does not terminate with the EOS token.
            if input_ids[-1] != tokenizer.eos_token_id:
                logger.error(
                    "Sample does not end with EOS (last id=%s, eos=%s): the model may never learn to stop.",
                    input_ids[-1],
                    tokenizer.eos_token_id,
                )
        except Exception:
            logger.warning(
                "Masking verification could not run for sample at index %d.",
                sample_index,
                exc_info=True,
            )
