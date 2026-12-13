# Imports
from pathlib import Path
from typing import Literal

from pydantic import Field, computed_field, model_validator

from src.config.base import BaseConfig, PathConfig, apply_overrides
from src.config.data import DataConfig
from src.config.hub import HubConfig, extract_repository_name_from_id
from src.config.logging_config import LoggingConfig
from src.config.model import LoRAConfig
from src.config.training import ExperimentConfig, GenerationEvalConfig, TrainingConfig


class FineTuningConfig(BaseConfig):
    """
    Main configuration object for the model fine-tuning process.

    This class aggregates sub-configurations for paths, data, LoRA parameters,
    training hyperparameters, hub interactions, and logging. It handles
    dynamic path generation and experiment-specific overrides.

    Attributes:
        paths: Configuration for filesystem paths.
        data: Configuration for dataset loading and processing.
        lora: Hyperparameters for Low-Rank Adaptation (LoRA).
        training: Hyperparameters and settings for the training loop.
        hub: Configuration for Hugging Face Hub interactions.
        logging: Configuration for logging levels and intervals.
        experiment (ExperimentConfig): Configuration for experiment-specific settings.
        is_experiment: Flag indicating if the current run is an experiment.
        checkpointing_strategy: The checkpointing strategy to use ("unsloth").
    """

    paths: PathConfig = Field(default_factory=PathConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    generation_eval: GenerationEvalConfig = Field(default_factory=GenerationEvalConfig)
    hub: HubConfig = Field(default_factory=HubConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    is_experiment: bool = Field(default=False)
    checkpointing_strategy: Literal["unsloth"] = Field(default="unsloth")

    @computed_field
    @property
    def fine_tuned_repo_id(self) -> str:
        """
        Generates the unique repository ID for the fine-tuned model.

        Returns:
            str: The formatted repository ID.
        """
        # Generate the base ID using the LoRA base model configuration
        repo_id = self.hub.generate_fine_tuned_repo_id(self.lora.base_model_id)
        if self.is_experiment:
            return f"{repo_id}{self.experiment.output_suffix}"
        return repo_id

    @computed_field
    @property
    def output_dir(self) -> Path:
        """
        Determines the local directory where outputs will be stored.

        Returns:
            Path: The absolute path to the output directory.
        """
        return self.paths.model_dir / extract_repository_name_from_id(self.fine_tuned_repo_id)

    @property
    def required_directories(self) -> list[Path]:
        """
        Returns a list of directories required for the fine-tuning pipeline.

        Returns:
            list[Path]: A list of directory paths.
        """
        return [
            self.paths.log_dir,
            self.paths.raw_data_dir,
            self.paths.processed_data_dir,
            self.paths.model_dir,
            self.paths.results_dir,
            self.output_dir,
        ]

    @model_validator(mode="after")
    def apply_experiment_overrides(self) -> "FineTuningConfig":
        """
        Apply experiment-specific overrides to training configuration if enabled.

        If `is_experiment` is true, merges `experiment.training_overrides`
        into the training configuration.

        Returns:
            FineTuningConfig: The updated configuration instance.
        """
        if self.is_experiment:
            self.training = apply_overrides(self.training, self.experiment.training_overrides)
        return self
