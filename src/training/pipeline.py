# Imports
import logging
from collections.abc import Callable
from typing import Any

from datasets import Dataset, DatasetDict

from src.config.finetuning import FineTuningConfig
from src.config.training import GenerationEvalConfig
from src.core.constants import GENERATIVE_EVALUATION_METRICS
from src.core.exceptions import TrainingError
from src.data.formatter import ChatTemplateFormatter
from src.data.pipeline import DatasetBuildPipeline
from src.models.base_loader import BaseModelLoader
from src.models.lora_adapter import LoRAAdapterManager
from src.services.hub import HubModelPublisher
from src.services.runtime import GPUMemoryManager, TrainerResourceCleaner
from src.training.diagnostics import LossMaskVerifier
from src.training.trainer import SFTTrainerFactory

# Initialize the module-level logger
logger = logging.getLogger(__name__)

# Factory signature used to build Trainer callbacks for a given run.
CallbackFactory = Callable[[Any, Dataset, GenerationEvalConfig], list[Any]]


class FineTuningPipeline:
    """
    Orchestrates the end-to-end supervised fine-tuning pipeline.

    Manages component dependencies, dataset building, model loading, LoRA adapter
    attachment, trainer creation, training execution, checkpoint cleanup, and
    optional hub publishing.
    """

    def __init__(
        self,
        config: FineTuningConfig,
        *,
        builder: DatasetBuildPipeline | None = None,
        loader: BaseModelLoader | None = None,
        lora: LoRAAdapterManager | None = None,
        trainer: SFTTrainerFactory | None = None,
        publisher: HubModelPublisher | None = None,
        gpu: GPUMemoryManager | None = None,
        cleaner: TrainerResourceCleaner | None = None,
        mask_verifier: LossMaskVerifier | None = None,
        callback_factory: CallbackFactory | None = None,
    ) -> None:
        """
        Initialize the pipeline with the provided configuration.

        Args:
            config (FineTuningConfig): Fine-tuning configuration.
            builder (DatasetBuildPipeline | None): Optional dataset builder.
                Defaults to`DatasetBuildPipeline`.
            loader (BaseModelLoader | None): Optional model loader.
                Defaults to `BaseModelLoader`.
            lora (LoRAAdapterManager | None): Optional Optional LoRA adapter manager.
                Defaults to `LoRAAdapterManager`.
            trainer (SFTTrainerFactory | None): Optional SFT trainer.
                Defaults to `SFTTrainerFactory(config)`.
            publisher (HubModelPublisher | None): Optional hub publisher.
                Defaults to `HubModelPublisher(config.hub)`.
            gpu (GPUMemoryManager | None): Optional GPU memory manager.
                Defaults to `GPUMemoryManager()`.
            cleaner (TrainerResourceCleaner | None): Optional trainer resource cleaner.
                Defaults to `TrainerResourceCleaner()`.
            mask_verifier (LossMaskVerifier | None): Optional loss mask verifier.
                Defaults to `LossMaskVerifier()`.
            callback_factory (CallbackFactory | None): Optional callback factory.
                Defaults to `FineTuningPipeline._default_callbacks`.
        """
        self._config = config
        self._datasets = builder or DatasetBuildPipeline(config)
        self._loader = loader or BaseModelLoader(
            config.lora,
            config.hub.auth.get_token_value(),
        )
        self._lora = lora or LoRAAdapterManager(
            config.lora,
            config.data.seed,
            config.checkpointing_strategy,
        )
        self._trainers = trainer or SFTTrainerFactory(config)
        self._publisher = publisher or HubModelPublisher(config.hub)
        self._gpu = gpu or GPUMemoryManager()
        self._cleaner = cleaner or TrainerResourceCleaner()
        self._mask_verifier = mask_verifier or LossMaskVerifier()
        self._callback_factory = callback_factory or self._default_callbacks

    def _default_callbacks(
        self,
        tokenizer: Any,
        validation: Dataset,
        eval_config: GenerationEvalConfig,
    ) -> list[Any]:
        """
        Build the default list of trainer callbacks.

        Args:
            tokenizer (Any): Tokenizer used by the generative evaluation callback.
            validation (Dataset): Validation dataset used for generative evaluation.
            eval_config (GenerationEvalConfig): Configuration controlling generative evaluation.

        Returns:
            list[Any]: A list containing a single `GenerativeEvalCallback` instance.
        """
        from src.training.callbacks import GenerativeEvalCallback  # Needs transformers.

        return [
            GenerativeEvalCallback(
                tokenizer,
                validation,
                eval_config,
                self._config.lora.max_sequence_length,
            ),
        ]

    def _generation_eval_config(self) -> GenerationEvalConfig:
        """
        Resolve the effective generative evaluation configuration.

        During experiments or when the best-model metric is a generative metric,
        the evaluation frequency is forced to 1 so a generative score is
        produced at every evaluation step.

        Returns:
            GenerationEvalConfig: The evaluation configuration to use.
        """
        config = self._config
        eval_config = config.generation_eval

        if config.is_experiment or config.training.metric_for_best_model in GENERATIVE_EVALUATION_METRICS:
            return eval_config.model_copy(update={"evaluation_frequency": 1})
        return eval_config

    def run(self) -> None:
        """
        Execute the full fine-tuning pipeline.

        The pipeline builds the data splits, loads the model and tokenizer,
        formats the dataset, attaches the LoRA adapter, trains the model,
        saves the final artifacts, and publishes the result to the Hub.

        Raises:
            TrainingError: If the training or validation split is empty.
            Exception: Any exception raised by the underlying stages.
        """
        config = self._config

        # Log pipeline startup and run configuration.
        logger.info("============ Starting Fine-Tuning Pipeline ============")
        logger.info(
            "Run configuration: experiment=%s | resume_from=%s | base_model='%s' | "
            "upload_model=%s | output_dir='%s' | model_repo='%s'",
            config.is_experiment,
            config.training.resume_from,
            config.lora.base_model_id,
            config.hub.upload_model,
            config.output_dir,
            config.fine_tuned_repo_id,
        )
        if config.is_experiment:
            logger.warning(
                "Experiment active; training overrides applied: %s",
                config.experiment.training_overrides,
            )

        # Initialize resource to None for safe cleanup in the finally block.
        model: Any = None
        tokenizer: Any = None
        trainer: Any = None
        try:
            # Build train/validation splits from the configured data pipeline.
            splits = self._datasets.build_splits()

            # Load the base model and tokenizer.
            model, tokenizer = self._loader.load()
            self._gpu.log_usage("after model load")

            # Apply chat template formatting to the raw dataset splits.
            formatter = ChatTemplateFormatter(
                config.data,
                config.lora.max_sequence_length,
                config.lora.enable_thinking,
            )
            processed: DatasetDict = formatter.format(splits, tokenizer)

            # Attach LoRA adapters to the base model.
            model = self._lora.attach(model)
            self._gpu.log_usage("after LoRA attach")

            # Extract processed training and validation datasets.
            train_dataset, validation_dataset = processed["train"], processed["val"]

            # Guard against empty splits
            if len(train_dataset) == 0:
                raise TrainingError("Training split is empty; nothing to train.")

            if len(validation_dataset) == 0:
                raise TrainingError("Validation split is empty; eval_loss cannot be tracked.")

            logger.info(
                "Dataset ready: train=%d (samples) | eval=%d (samples)",
                len(train_dataset),
                len(validation_dataset),
            )

            # Construct the trainer with generative evaluation callbacks.
            logger.info("Initializing trainer and starting training...")
            trainer = self._trainers.create(
                model,
                tokenizer,
                train_dataset,
                validation_dataset,
                callbacks=self._callback_factory(
                    tokenizer, validation_dataset, self._generation_eval_config()
                ),
            )
            self._mask_verifier.verify(trainer, tokenizer)

            # Reset peak memory stats before training begins.
            self._gpu.log_usage("before training")
            self._gpu.reset_peak_stats()

            # Execute the training loop, optionally resuming from a checkpoint.
            result: Any = trainer.train(resume_from_checkpoint=config.training.resume_from)
            self._gpu.log_usage("after training")

            # Report training metrics and best checkpoint metric if available.
            logger.info("Training completed. Metrics: %s", result.metrics)
            best_metric = getattr(trainer.state, "best_metric", None)
            if best_metric is not None:
                logger.info(
                    "Best checkpoint metric (%s): %.6f",
                    config.training.metric_for_best_model,
                    best_metric,
                )

            # Persist the trained model and tokenizer to the output directory.
            logger.info("Saving final model to '%s'...", config.output_dir)
            trainer.save_model(str(config.output_dir))
            tokenizer.save_pretrained(str(config.output_dir))

            # Release trainer resources and GPU memory before publishing.
            self._cleaner.release(trainer)
            trainer = None
            self._gpu.release()
            self._gpu.log_usage("before merge and upload")

            # Publish the final model and tokenizer to the Hub.
            self._publisher.publish(
                model,
                tokenizer,
                config.fine_tuned_repo_id,
                config.training.metric_for_best_model,
                best_metric,
            )
            logger.info("============ Fine-Tuning Pipeline Completed Successfully ==========")

        except Exception as exc:
            if self._gpu.is_out_of_memory(exc):
                logger.error(
                    "CUDA out of memory. Lower per_device_batch_size (global batch is kept via "
                    "gradient accumulation), reduce max_sequence_length, or restart the Colab "
                    "runtime to fully release VRAM before retrying.",
                    exc_info=True,
                )
            raise
        finally:
            # Always release trainer resources and GPU memory, even on failure.
            self._cleaner.release(trainer)
            del trainer, model, tokenizer
            self._gpu.release()


def run_fine_tuning(config: FineTuningConfig) -> None:
    """
    Run the fine-tuning pipeline with default collaborators.

    Args:
        config (FineTuningConfig): Fine-tuning configuration for the run.
    """
    FineTuningPipeline(config).run()
