# Imports
import logging
from typing import Any

from datasets import Dataset
from transformers import (
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from src.config.training import GenerationEvalConfig
from src.core.constants import GENERATIVE_EVALUATION_METRICS, PROMPT_COLUMN
from src.core.exceptions import ModelModeRestoreError
from src.evaluation.metrics.text_metrics import JsonSchemaScorer
from src.inference.engine import LocalGenerationEngine

# Initialize the module-level logger
logger = logging.getLogger(__name__)


class GenerativeEvalCallback(TrainerCallback):
    """
    Callback that runs generative evaluation during Trainer evaluation steps.

    The callback samples a configurable number of prompts from the evaluation
    dataset, generates responses using the model in inference mode, scores the
    outputs for JSON and schema validity, and writes the resulting metrics into
    the Trainer's metrics dictionary.
    """

    def __init__(
        self,
        tokenizer: Any,
        eval_dataset: Dataset,
        eval_config: GenerationEvalConfig,
        max_sequence_length: int,
        scorer: JsonSchemaScorer | None = None,
    ) -> None:
        """
        Initialize the generative evaluation callback.

        Args:
            tokenizer (Any): Tokenizer used for encoding prompts and decoding outputs.
            eval_dataset (Dataset): Dataset containing evaluation prompts.
            eval_config (GenerationEvalConfig): Configuration for sampling and evaluation frequency.
            max_sequence_length (int): Maximum sequence length used during generation.
            scorer (JsonSchemaScorer | None): Optional scorer instance. Defaults to `JsonSchemaScorer`.
        """
        self.tokenizer = tokenizer
        self.eval_dataset = eval_dataset
        self.eval_config = eval_config
        self._max_sequence_length = max_sequence_length
        self._scorer = scorer or JsonSchemaScorer()
        self._evaluation_count = 0

    def _run_generation_eval(self, model: Any) -> dict[str, float]:
        """
        Generate responses on an evaluation sample and compute validity metrics.

        The model is temporarily switched to inference mode for generation and
        restored to training mode afterwards. If the mode cannot be restored, a
        :class:`ModelModeRestoreError` is raised so the caller can abort the
        training run.

        Args:
            model (Any): The model to evaluate.

        Returns:
            dict[str, float]: A mapping with `json_valid_pct` and `schema_valid_pct` keys.
                When the evaluation dataset is empty, both values are ``0.0``.


        Raises:
            ModelModeRestoreError: If the model cannot be restored to training
                mode after generation.
        """
        # Import lazily so that importing this module does not
        # require a GPU-capable torch/unsloth installation.
        import torch
        from unsloth import FastLanguageModel

        # Determine the effective sample size, bounded by the dataset length.
        sample_size = min(self.eval_config.sample_size, len(self.eval_dataset))
        if sample_size == 0:
            logger.warning("Evaluation dataset is empty; skipping compliance.")
            return {"json_valid_pct": 0.0, "schema_valid_pct": 0.0}

        # Select the evaluation prompts and build the generation engine.
        prompts = self.eval_dataset.select(range(sample_size))[PROMPT_COLUMN]
        engine = LocalGenerationEngine(
            model,
            self.tokenizer,
            self.eval_config,
            self._max_sequence_length,
        )

        try:
            # Switch to inference mode and generate texts for the sampled prompts.
            FastLanguageModel.for_inference(model)
            texts = [text or "" for text in engine.generate_from_prompts(prompts)]
        finally:
            try:
                # Always attempt to restore training mode before continuing.
                FastLanguageModel.for_training(model)
            except Exception as exc:
                logger.critical("Failed to restore training mode.")
                raise ModelModeRestoreError("Model left in inference mode; aborting training.") from exc

            # Release cached GPU memory once the model is back in training mode.
            torch.cuda.empty_cache()

        # Score the generated texts and convert the counts into percentages.
        json_valid, schema_valid = self._scorer.count_valid(texts)
        return {
            "json_valid_pct": round(100 * json_valid / sample_size, 2),
            "schema_valid_pct": round(100 * schema_valid / sample_size, 2),
        }

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: Any | None = None,
        metrics: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Run generative evaluation when invoked by the Trainer.

        Evaluation is skipped unless this is the final step or the configured
        evaluation frequency has been reached.

        Args:
            args (TrainingArguments): Training arguments supplied by the Trainer.
            state (TrainerState):Current trainer state.
            control (TrainerControl): Trainer control object supplied by the Trainer.
            model (Any | None): Model to evaluate. If `None`, evaluation is skipped.
            metrics (dict[str, float] | None): Mutable metrics dictionary updated with the results.
            **kwargs (Any): Additional keyword arguments supplied by the Trainer.

        Raises:
            ModelModeRestoreError: If the model cannot be restored to training
                mode after generation.
        """
        # Without a model there is nothing to generate with.
        if model is None:
            logger.warning("GenerativeEvalCallback received no model; skipping evaluation.")
            return

        # Track invocation count to enforce the configured evaluation frequency.
        self._evaluation_count += 1
        is_final_step = state.max_steps > 0 and state.global_step >= state.max_steps

        # Skip intermediate evaluations that do not match the frequency setting.
        if not is_final_step and self._evaluation_count % self.eval_config.evaluation_frequency != 0:
            logger.debug("Skipping generation eval at step %d.", state.global_step)
            return

        try:
            results = self._run_generation_eval(model)

        except ModelModeRestoreError:
            # A model left in inference mode would corrupt training, so the
            # error is propagated to abort the run.
            raise

        except Exception:
            # Generation problems must not abort a long training run.
            logger.error(
                "JSON validity evaluation failed at step %d; training continues.",
                state.global_step,
                exc_info=True,
            )
            import torch

            # Free GPU memory retained by the failed generation attempt.
            torch.cuda.empty_cache()

            # Record worst-case scores so best-metric tracking keeps working.
            if metrics is not None and args.metric_for_best_model in GENERATIVE_EVALUATION_METRICS:
                metrics.update(dict.fromkeys(GENERATIVE_EVALUATION_METRICS, 0.0))
                logger.warning(
                    "Recorded worst-case generative scores (0.0) at step %d.",
                    state.global_step,
                )
            return

        # Report the results and merge them into the trainer metrics.
        logger.info(
            "Step %d | Evaluation on %d samples | JSON-valid=%.1f%%, Schema-valid=%.1f%%",
            state.global_step,
            min(self.eval_config.sample_size, len(self.eval_dataset)),
            results["json_valid_pct"],
            results["schema_valid_pct"],
        )
        if metrics is not None:
            metrics["eval_json_valid"] = results["json_valid_pct"]
            metrics["eval_schema_valid"] = results["schema_valid_pct"]
