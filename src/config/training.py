# Imports
from typing import Any

from pydantic import Field, computed_field, model_validator

from src.config.base import BaseConfig
from src.config.model import GenerationSettings
from src.core.constants import (
    DEFAULT_EXPERIMENT_TRAINING_OVERRIDES,
    EXPERIMENT_OUTPUT_SUFFIX,
    METRIC_DIRECTIONS,
)
from src.core.types import OptimizerName, ResumeFrom, SchedulerName


class TrainingConfig(BaseConfig):
    """
    Configuration for supervised fine-tuning (SFT).

    This configuration defines hyperparameters, batching strategies, and logging
    intervals. It also dynamically calculates gradient accumulation
    steps based on batch sizes.

    Attributes:
        resume_from (bool | str | None): Path or flag to resume training from a checkpoint.
        global_batch_size (int): The desired total batch size across all devices.
        per_device_batch_size (int): Number of samples processed per GPU/device.
        max_steps (int): Maximum number of training steps to run (-1 for infinite).
        num_epochs (int): Total number of full passes over the dataset.
        learning_rate (float): The peak learning rate for the optimizer.
        warmup_steps (int): Number of steps to linearly increase the learning rate.
        weight_decay (float): L2 regularization factor applied to weights.
        lr_scheduler (SchedulerName): Learning rate schedule type (e.g., "linear").
        optimizer (OptimizerName): The optimization algorithm used (e.g., "adamw_8bit").
        logging_steps (int): Frequency (in steps) to log metrics.
        save_steps (int): Frequency (in steps) to save checkpoints.
        eval_steps (int): Frequency (in steps) to perform validation.
        save_total_limit (int): Maximum number of historical checkpoints to retain.
        load_best_model (bool): Whether to load the model with the best metric.
        metric_for_best_model (str): The metric used to determine the "best" model.
        greater_is_better (bool): Whether a higher metric indicates a better result.
        completion_only_loss (bool): If True, only calculates loss on the target tokens.
        prediction_loss_only (bool): If True, only calculates loss on the predicted tokens.
        packing (bool): Whether to pack multiple examples into a single sequence.
    """

    # Checkpoint and Batching settings
    resume_from: ResumeFrom = False
    global_batch_size: int = Field(default=32, ge=1)
    per_device_batch_size: int = Field(default=2, ge=1)

    # Execution control
    max_steps: int = Field(default=-1, ge=-1)
    num_epochs: int = Field(default=1, ge=1)

    # Optimization hyperparameters
    learning_rate: float = Field(default=2e-4, gt=0)
    warmup_steps: int = Field(default=10, ge=0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    lr_scheduler: SchedulerName = Field(default="linear")
    optimizer: OptimizerName = Field(default="adamw_8bit")

    # Logging, Evaluation and Saving
    logging_steps: int = Field(default=10, ge=1)
    save_steps: int = Field(default=50, ge=1)
    eval_steps: int = Field(default=25, ge=1)
    save_total_limit: int = Field(default=3, ge=1)

    # Checkpointing and evaluation
    load_best_model: bool = Field(default=True)
    metric_for_best_model: str = Field(default="eval_loss")
    greater_is_better: bool = Field(default=False)
    completion_only_loss: bool = Field(default=True)
    prediction_loss_only: bool = Field(default=True)
    packing: bool = Field(default=False)

    @computed_field
    @property
    def gradient_accumulation_steps(self) -> int:
        """
        Calculates the required gradient accumulation steps.

        The effective batch size is determined by dividing the global batch size
        by the per-device batch size, ensuring at least 1 step is performed.

        Returns:
            int: The number of micro-batches to accumulate before a weight update.
        """
        return max(1, self.global_batch_size // max(1, self.per_device_batch_size))

    @model_validator(mode="after")
    def validate_batch_sizes(self) -> "TrainingConfig":
        """
        Validates that the global batch size is divisible by the per-device batch size.

        Raises:
            ValueError: If global_batch_size is not a multiple of per_device_batch_size.
        """
        if self.global_batch_size % self.per_device_batch_size != 0:
            raise ValueError(
                f"global_batch_size ({self.global_batch_size}) must be a multiple of "
                f"per_device_batch_size ({self.per_device_batch_size})"
            )
        return self

    @model_validator(mode="after")
    def validate_step_alignment(self) -> "TrainingConfig":
        """
        Ensures that saving steps align with evaluation steps.

        Raises:
            ValueError: If save_steps is not a multiple of eval_steps.
        """
        if self.save_steps % self.eval_steps != 0:
            raise ValueError(
                f"save_steps must be a multiple of eval_steps. "
                f"Got save_steps={self.save_steps} and eval_steps={self.eval_steps}"
            )
        return self

    @model_validator(mode="after")
    def validate_metric_direction(self) -> "TrainingConfig":
        """
        Verifies if the metric direction matches the known metric behavior.

        Raises:
            ValueError: If greater_is_better contradicts the known metric's behavior.
        """
        # Only metrics with a known direction are checked; custom metrics
        # are trusted with the supplied direction.
        expected = METRIC_DIRECTIONS.get(self.metric_for_best_model)
        if expected is not None and self.greater_is_better != expected:
            raise ValueError(
                f"{self.metric_for_best_model} expects greater_is_better={expected}, "
                f"got {self.greater_is_better}"
            )
        return self

    @model_validator(mode="after")
    def validate_packing_compatibility(self) -> "TrainingConfig":
        """
        Ensures that packing is not used with completion-only loss.

        Raises:
            ValueError: If both packing and completion_only_loss are True.
        """
        if self.packing and self.completion_only_loss:
            raise ValueError("packing=True is incompatible with completion_only_loss")
        return self


class GenerationEvalConfig(GenerationSettings):
    """
    Configuration for evaluating generation.

    Attributes:
        sample_size (int): The number of samples used for evaluation.
        evaluation_frequency (int): The interval (in steps) at which evaluation is performed.
    """

    sample_size: int = Field(default=32, ge=1)
    evaluation_frequency: int = Field(default=5, ge=1)


class ExperimentConfig(BaseConfig):
    """
    Configuration for experimental runs.

    Attributes:
        output_suffix (str): Suffix appended to output identifiers for experiments.
        training_overrides (dict[str, Any]): Dictionary of parameter overrides for training process.
    """

    output_suffix: str = Field(default=EXPERIMENT_OUTPUT_SUFFIX)
    training_overrides: dict[str, Any] = Field(
        default_factory=lambda: dict(DEFAULT_EXPERIMENT_TRAINING_OVERRIDES)
    )
