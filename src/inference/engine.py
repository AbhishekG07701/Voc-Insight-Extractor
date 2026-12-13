# Imports
import importlib
import logging
import time
from collections.abc import Sequence
from typing import Any

from src.config.model import GenerationSettings
from src.core.constants import LOCAL_BACKEND_ID
from src.core.prompts import ChatPromptBuilder
from src.core.types import GenerationOutput, GenerationRequest

# Initialize the module-level logger
logger = logging.getLogger(__name__)

# Constant for prompts that exceed the maximum sequence length.
PROMPT_TOO_LONG = "prompt_too_long"
FINISH_STOP = "stop"
FINISH_LENGTH = "length"


class LocalGenerationEngine:
    """
    Executes text generation using a locally loaded model and tokenizer.

    This class handles rendering chat prompts, filtering prompts that
    exceed the maximum sequence length, running batched inference with minimal
    padding by sorting prompts by length, restoring results to the original
    request order, and reporting per-item latency and finish reasons.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        settings: GenerationSettings,
        max_sequence_length: int,
        enable_thinking: bool = False,
        prompt_builder: ChatPromptBuilder | None = None,
        backend_id: str = LOCAL_BACKEND_ID,
    ) -> None:
        """
        Initializes the engine with model, tokenizer, and generation settings.

        Args:
            model: The loaded model instance.
            tokenizer: The loaded tokenizer instance.
            settings: Generation settings controlling batch size and token limits.
            max_sequence_length: Maximum allowed sequence length for prompts.
            enable_thinking: Whether to enable thinking-mode rendering.
            prompt_builder: Custom prompt builder for prompt formatting.
            backend_id: Backend identifier for this specific engine instance.
        """
        self._model = model
        self._tokenizer = tokenizer
        self._settings = settings
        self._max_sequence_length = max_sequence_length
        self._enable_thinking = enable_thinking
        self._prompts = prompt_builder or ChatPromptBuilder()
        self._backend_id = backend_id

    def _get_eos_token_ids(self) -> set[int]:
        """
        Retrieves the EOS token IDs from the model or tokenizer.

        Returns:
            set[int]: A set of EOS token IDs.
        """
        # Check model configuration first, fall back to tokenizer defaults
        configured = getattr(getattr(self._model, "generation_config", None), "eos_token_id", None)
        if configured is None:
            configured = self._tokenizer.eos_token_id

        if isinstance(configured, int):
            return {configured}
        return {token_id for token_id in configured or () if token_id is not None}

    def _generate(self, prompts: Sequence[str]) -> list[tuple[str, str] | None]:
        """
        Generate completions for a sequence of prompts in batches.

        Prompts whose encoded length leaves no room within the configured maximum
        sequence length are skipped. Batching uses left-side padding and greedy
        decoding, while results retain the positions of their original prompts.

        Args:
            prompts (Sequence[str]): Prompts to encode and generate from.

        Returns:
            list[tuple[str, str] | None]: A list of tuples containing the generated
                text and finish reason, or None for failed prompts.
        """
        # Return if prompts is an empty list
        if not prompts:
            return []

        # Lazy load torch to keep initialization lightweight if generation is not used
        torch = importlib.import_module("torch")
        tokenizer = self._tokenizer

        # Reuse the EOS token as the padding token when no dedicated padding token exists.
        pad_token_id = (
            tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        )

        # Encode prompts without special tokens to control formatting manually
        encoded: list[list[int]] = tokenizer(
            list(prompts), add_special_tokens=False, return_attention_mask=False
        )["input_ids"]

        eos_ids = self._get_eos_token_ids()
        results: list[tuple[str, str] | None] = [None] * len(prompts)

        # Sort eligible prompts longest-first to reduce padding within each batch.
        # Prompts at or beyond the sequence limit are excluded from generation.
        order: list[int] = sorted(
            (index for index, token_ids in enumerate(encoded) if len(token_ids) < self._max_sequence_length),
            key=lambda index: len(encoded[index]),
            reverse=True,
        )

        # Report prompts excluded because their encodings consume the full sequence budget.
        if len(order) < len(prompts):
            logger.warning(
                "Skipping %d prompt(s) that leave no room for generation within %d tokens.",
                len(prompts) - len(order),
                self._max_sequence_length,
            )

        # Generate in batches without gradient tracking, then restore the original prompt order.
        device = self._model.device
        with torch.no_grad():
            for start in range(0, len(order), self._settings.batch_size):
                indices = order[start : start + self._settings.batch_size]

                # The first prompt is the longest in this batch because of the global ordering.
                width = len(encoded[indices[0]])
                input_ids = torch.full((len(indices), width), pad_token_id, dtype=torch.long)
                attention_mask = torch.zeros((len(indices), width), dtype=torch.long)

                # Left-pad each prompt so its final real token aligns with the batch boundary.
                for row, index in enumerate(indices):
                    ids = encoded[index]
                    if ids:
                        input_ids[row, width - len(ids) :] = torch.tensor(ids, dtype=torch.long)
                        attention_mask[row, width - len(ids) :] = 1

                # Preserve at least one new token while respecting the remaining sequence budget.
                max_new = max(
                    1,
                    min(
                        self._settings.max_new_tokens,
                        self._max_sequence_length - width,
                    ),
                )

                generated = self._model.generate(
                    input_ids=input_ids.to(device),
                    attention_mask=attention_mask.to(device),
                    max_new_tokens=max_new,
                    do_sample=False,
                    max_length=None,
                    use_cache=True,
                    pad_token_id=pad_token_id,
                )

                # Decode only tokens appended after the padded prompt width.
                new_tokens = generated[:, width:].cpu()
                del generated
                decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)

                # Classify each result by whether its generated suffix contains an EOS token.
                for row, (index, text) in enumerate(zip(indices, decoded, strict=True)):
                    stopped = any(token_id in eos_ids for token_id in new_tokens[row].tolist())
                    results[index] = (text, FINISH_STOP if stopped else FINISH_LENGTH)

        return results

    def generate_from_prompts(self, prompts: Sequence[str]) -> list[str | None]:
        """
        Generates text responses from a list of prompt strings.

        Args:
            prompts (Sequence[str]): A sequence of prompt strings to be processed.

        Returns:
            list[str | None]: A list of generated text strings or None if the
                generation failed for that specific prompt.
        """
        # Execute generation and extract the primary text response from each result.
        return [item[0] if item is not None else None for item in self._generate(prompts)]

    def generate(self, requests: Sequence[GenerationRequest]) -> list[GenerationOutput]:
        """
        Generates responses for a sequence of generation requests.

        Args:
            requests (Sequence[GenerationRequest]): A sequence of requests containing
                email text and metadata.

        Returns:
            list[GenerationOutput]: A list of outputs containing generated text
                and performance metadata.
        """
        if not requests:
            return []

        # Track start time for latency calculation.
        started = time.perf_counter()

        # Render the prompts using the configured template and tokenizer.
        prompts = self._prompts.render(
            self._tokenizer, [r.email_text for r in requests], self._enable_thinking
        )

        # Perform batch generation for the rendered prompts.
        generations = self._generate(prompts)

        # Calculate the average latency per request.
        average_latency = (time.perf_counter() - started) / len(requests)

        # Map raw generation results into structured GenerationOutput objects.
        return [
            GenerationOutput(
                sample_id=request.sample_id,
                text=generation[0] if generation is not None else "",
                backend_id=self._backend_id,
                latency_seconds=average_latency,
                finish_reason=generation[1] if generation is not None else PROMPT_TOO_LONG,
            )
            for request, generation in zip(requests, generations, strict=True)
        ]
