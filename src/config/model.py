# Imports
from typing import Literal

from pydantic import Field, computed_field

from src.config.base import BaseConfig
from src.core.constants import DEFAULT_BASE_MODEL_ID


class ModelConfig(BaseConfig):
    """
    Configuration for loading and initializing the language model.

    Args:
        base_model_id (str): The Hugging Face identifier for the base model to be fine-tuned.
        max_sequence_length (int): The maximum number of tokens the model can process.
        use_4bit_quantization (bool): Whether to use 4-bit precision quantization to reduce memory usage.
        enable_thinking (bool): Whether to enable internal reasoning or thinking chains.
    """

    base_model_id: str = Field(default=DEFAULT_BASE_MODEL_ID)
    max_sequence_length: int = Field(default=4096, ge=1)
    use_4bit_quantization: bool = Field(default=False)
    enable_thinking: bool = Field(default=False)


class LoRAConfig(ModelConfig):
    """
    Configuration for Low-Rank Adaptation (LoRA) fine-tuning parameters.

    This class defines the hyperparameters specific to LoRA, including
    the adapter rank, dropout, and target linear layers for adaptation.

    Attributes:
        lora_r (int): The rank of the LoRA adapter matrices.
        lora_dropout (float): Dropout rate applied to LoRA layers to prevent overfitting.
        lora_target_modules (list[str]): Names of the linear layers to attach adapters to.
        bias (str): Strategy for training bias parameters ("none", "all", or "lora_only").
    """

    lora_r: int = Field(default=32, ge=1)
    lora_dropout: float = Field(default=0.0, ge=0.0, le=1.0)
    lora_target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    bias: Literal["none", "all", "lora_only"] = Field(default="none")

    @computed_field
    @property
    def lora_alpha(self) -> int:
        """
        Calculates the LoRA alpha scaling factor.

        The alpha value is typically set to twice the rank to maintain
        scaling stability when changing the rank.

        Returns:
            int: The scaling factor applied to the LoRA update matrices.
        """
        return self.lora_r * 2


class GenerationSettings(BaseConfig):
    """
    Configuration for text generation.

    Attributes:
        max_new_tokens (int): The maximum number of tokens to generate.
        batch_size (int): The number of samples processed in a single batch.
    """
    max_new_tokens: int = Field(default=512, ge=1)
    batch_size: int = Field(default=4, ge=1)
