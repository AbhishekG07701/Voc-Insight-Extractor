# Imports
import logging
from typing import Any

from datasets import Dataset

from src.config.finetuning import FineTuningConfig

# Initialize the module-level logger
logger = logging.getLogger(__name__)


class SFTTrainerFactory:
    """
    Builds SFT trainer and configurations.

    Translates the application's fine-tuning configuration into TRL's
    `SFTConfig` and instantiates an `SFTTrainer` with the resulting arguments.
    """

    def __init__(self, config: FineTuningConfig) -> None:
        """
        Initialize the factory with the fine-tuning configuration.

        Args:
            config (FineTuningConfig): Fine-tuning configurations.
        """
        self._config = config

    def build_sft_config(self) -> Any:
        """
        Build the TRL SFTConfig from pipeline configuration.

        Resolves mixed precision (bf16/fp16), training duration (max_steps or
        epochs), and all other training hyperparameters from the configuration.

        Returns:
            SFTConfig: A configured `SFTConfig` instance.
        """
        from trl import SFTConfig
        from unsloth import is_bf16_supported

        config = self._config
        training = config.training

        # Detect bf16 support and fall back to fp16 when unavailable.
        bf16 = is_bf16_supported()

        # Assemble training hyperparameters from configuration.
        settings: dict[str, Any] = {
            "output_dir": str(config.output_dir),
            "per_device_train_batch_size": training.per_device_batch_size,
            "per_device_eval_batch_size": training.per_device_batch_size,
            "gradient_accumulation_steps": training.gradient_accumulation_steps,
            "learning_rate": training.learning_rate,
            "lr_scheduler_type": training.lr_scheduler,
            "warmup_steps": training.warmup_steps,
            "weight_decay": training.weight_decay,
            "optim": training.optimizer,
            "bf16": bf16,
            "fp16": not bf16,
            "max_length": config.lora.max_sequence_length,
            "packing": training.packing,
            "completion_only_loss": training.completion_only_loss,
            "prediction_loss_only": training.prediction_loss_only,
            "eval_strategy": "steps",
            "eval_steps": training.eval_steps,
            "save_strategy": "steps",
            "save_steps": training.save_steps,
            "save_total_limit": training.save_total_limit,
            "load_best_model_at_end": training.load_best_model,
            "metric_for_best_model": training.metric_for_best_model,
            "greater_is_better": training.greater_is_better,
            "logging_steps": training.logging_steps,
            "logging_first_step": True,
            "report_to": "none",
            "seed": config.data.seed,
        }

        # Prefer max_steps when explicitly set and positive; otherwise use epochs.
        if training.max_steps and training.max_steps > 0:
            settings["max_steps"] = training.max_steps
        else:
            settings["num_train_epochs"] = training.num_epochs

        # Log resolved configuration for observability.
        logger.info(
            "Built SFT config (bf16=%s, max_steps=%s, epochs=%s, grad_accum=%d, "
            "per_device_bs=%d, max_length=%d).",
            bf16,
            settings.get("max_steps"),
            settings.get("num_train_epochs"),
            training.gradient_accumulation_steps,
            training.per_device_batch_size,
            config.lora.max_sequence_length,
        )

        return SFTConfig(**settings)

    def create(
        self,
        model: Any,
        tokenizer: Any,
        train_dataset: Dataset,
        eval_dataset: Dataset,
        callbacks: list[Any] | None = None,
    ) -> Any:
        """
        Create and configure an SFTTrainer instance.

        Args:
            model (Any): The model to train.
            tokenizer (Any): The tokenizer used for processing inputs and labels.
            train_dataset (Dataset): Dataset used for training.
            eval_dataset (Dataset): Dataset used for evaluation.
            callbacks (list[Any] | None): Optional list of Trainer callbacks.

        Returns:
            SFTTrainer: A configured TRL SFTTrainer instance.
        """
        from trl import SFTTrainer

        # Construct and return the SFTTrainer with resolved arguments.
        return SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            args=self.build_sft_config(),
            callbacks=callbacks,
        )
