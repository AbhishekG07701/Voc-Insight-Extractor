# Imports
import logging
from typing import Any

from src.config.model import LoRAConfig
from src.core.exceptions import ModelLoadError

# Initialize the module-level logger
logger: logging.Logger = logging.getLogger(__name__)


class LoRAAdapterManager:
    """
    Attaches LoRA adapters to a base model for parameter-efficient fine-tuning.

    Handles the creation of a PEFT model from a base model using configuration
    supplied through `LoRAConfig`, and logs diagnostic information about the
    attached adapters and trainable parameter counts.
    """

    def __init__(
        self,
        lora: LoRAConfig,
        seed: int,
        checkpointing_strategy: str,
    ) -> None:
        """
        Initialize the manager with LoRA configuration and training settings.

        Args:
            lora: LoRA configuration specifying adapter hyperparameters.
            seed: Random seed used for reproducible adapter initialization.
            checkpointing_strategy: Gradient checkpointing strategy name or
                value passed to the PEFT model constructor.
        """
        self._lora = lora
        self._seed = seed
        self._checkpointing = checkpointing_strategy

    def attach(self, base_model: Any) -> Any:
        """
        Attach LoRA adapters to the provided base model.

        Loads `unsloth` lazily, applies the configured LoRA adapters to the
        base model, and logs the resulting trainable parameter count.

        Args:
            base_model (Any): The base model instance to which adapters will be attached.

        Returns:
            Any: The PEFT model with LoRA adapters attached.

        Raises:
            ModelLoadError: If attaching the LoRA adapters fails.
        """
        # Imported lazily to avoid requiring unsloth at module import time.
        from unsloth import FastLanguageModel

        lora = self._lora
        logger.info(
            "Attaching LoRA adapters (r=%d, alpha=%d, dropout=%.2f) to %d module(s).",
            lora.lora_r,
            lora.lora_alpha,
            lora.lora_dropout,
            len(lora.lora_target_modules),
        )

        try:
            # Build the PEFT model using the configured LoRA hyperparameters.
            peft_model = FastLanguageModel.get_peft_model(
                base_model,
                r=lora.lora_r,
                target_modules=lora.lora_target_modules,
                lora_alpha=lora.lora_alpha,
                lora_dropout=lora.lora_dropout,
                bias=lora.bias,
                use_gradient_checkpointing=self._checkpointing,
                random_state=self._seed,
            )
        except Exception as exc:
            raise ModelLoadError(f"Failed to attach LoRA adapters to '{lora.base_model_id}': {exc}") from exc

        # Log the proportion of parameters made trainable by the adapters.
        trainable, total = peft_model.get_nb_trainable_parameters()
        logger.info(
            "LoRA adapters attached. Trainable parameters: %d (%.2f%% of total).",
            trainable,
            (trainable / total * 100) if total > 0 else 0.0,
        )

        return peft_model
