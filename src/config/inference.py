# Imports
from typing import Literal

from pydantic import Field

from src.config.base import BaseConfig, PathConfig
from src.config.hub import HubConfig, extract_repository_name_from_id
from src.config.logging_config import LoggingConfig
from src.config.model import GenerationSettings, ModelConfig
from src.core.constants import EXPERIMENT_OUTPUT_SUFFIX


class InferenceSettings(BaseConfig):
    """
    Settings for model inference execution.

    Attributes:
        model (ModelConfig): The model configuration to use for inference.
        source (str): The source of the model, either "local" or "hub".
        model_path (str | None): Local file path to the model, if any.
        experiment_artifact (bool): Whether the model is an experiment artifact.
        experiment_suffix (str): Suffix used for experiment output naming.
        generation (GenerationSettings): Parameters for the generation process.
    """

    model: ModelConfig = Field(default_factory=ModelConfig)
    source: Literal["local", "hub"] = Field(default="hub")
    model_path: str | None = Field(default=None)
    experiment_artifact: bool = Field(default=False)
    experiment_suffix: str = Field(default=EXPERIMENT_OUTPUT_SUFFIX)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)

    def resolve_model_location(self, paths: PathConfig, hub: HubConfig) -> str:
        """
        Resolve the path or repository ID for the model.

        Args:
            paths (PathConfig):The path configuration providing the model directory.
            hub (HubConfig): The hub configuration used to generate repository IDs.

        Returns:
            str: The resolved model path or the Hugging Face repository ID.
        """
        if self.model_path:
            return self.model_path

        repo_id = hub.generate_fine_tuned_repo_id(self.model.base_model_id)
        if self.experiment_artifact:
            repo_id = f"{repo_id}{self.experiment_suffix}"

        if self.source == "hub":
            return repo_id

        return str(paths.model_dir / extract_repository_name_from_id(repo_id))


class InferenceConfig(BaseConfig):
    """
    Top-level configuration for inference pipeline.

    Attributes:
        paths (PathConfig): Path configuration for project directories and files.
        hub (HubConfig): HuggingFace configuration.
        logging (LoggingConfig): Logging configuration.
        inference (InferenceSettings): Inference-specific parameters.
        text_column (str): The name of the input column for text processing.
    """

    paths: PathConfig = Field(default_factory=PathConfig)
    hub: HubConfig = Field(default_factory=HubConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    inference: InferenceSettings = Field(default_factory=InferenceSettings)
    text_column: str = Field(default="text")
