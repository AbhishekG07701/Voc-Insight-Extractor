# Imports
import logging
from typing import Any

from src.config.model import ModelConfig
from src.core.exceptions import ModelLoadError

# Initialize the module-level logger
logger = logging.getLogger(__name__)


class BaseModelLoader:
    """
    Handles the loading and configuration of base language models and tokenizers using Unsloth.

    This class uses Unsloth's FastLanguageModel to load a pretrained model with optional 4-bit
    quantization and a configurable maximum sequence length. Ensures the tokenizer has an EOS
    token and falls back to the EOS token for padding when no pad token is defined.
    """

    def __init__(self, config: ModelConfig, token: str | None = None) -> None:
        """
        Initializes the model loader with the provided configuration.

        Args:
            config (ModelConfig): The configuration object.
            token (str | None): Hugging Face Hub token.
        """
        self._config = config
        self._token = token

    def load(self, model_name: str | None = None) -> tuple[Any, Any]:
        """
        Load the base model and tokenizerfrom Hugging Face.

        Args:
            model_name (str | None): Optional model identifier.
                Defaults to the base model ID from configuration when not provided.

        Returns:
            tuple[Any, Any]: A tuple containing the loaded model and tokenizer.

        Raises:
            ModelLoadError: If model or tokenizer loading fails, or if the
                tokenizer lacks an EOS token required for supervised
                fine-tuning.
        """
        # Local import to keep dependencies optional until the method is called
        from unsloth import FastLanguageModel

        name = model_name or self._config.base_model_id
        logger.info(
            "Loading model '%s' with Unsloth (4-bit=%s, max_seq_len=%d)...",
            name,
            self._config.use_4bit_quantization,
            self._config.max_sequence_length,
        )

        try:
            # Load pre-trained model and tokenizer using Unsloth
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=name,
                token=self._token,
                max_seq_length=self._config.max_sequence_length,
                load_in_4bit=self._config.use_4bit_quantization,
                dtype=None,
            )

        except Exception as exc:
            raise ModelLoadError(f"Model/tokenizer loading failed for '{name}': {exc}") from exc

        # Ensure tokenizer has required tokens for SFT tasks
        if tokenizer.eos_token_id is None:
            raise ModelLoadError(
                f"Tokenizer for '{name}' has no eos_token_id; an EOS token is required for SFT."
            )

        # Configure padding token if it is not explicitly defined
        if tokenizer.pad_token_id is None:
            logger.warning(
                "Tokenizer has no pad token; falling back to EOS ('%s').",
                tokenizer.eos_token
            )
            tokenizer.pad_token = tokenizer.eos_token

        logger.info(
            "Tokenizer configured: pad_token_id=%s, eos_token_id=%s, padding_side=%s.",
            tokenizer.pad_token_id,
            tokenizer.eos_token_id,
            tokenizer.padding_side,
        )

        return model, tokenizer
