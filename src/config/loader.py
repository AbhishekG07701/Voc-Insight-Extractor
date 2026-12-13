# Imports
import copy
import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml
from pydantic import ValidationError

from src.config.base import BaseConfig
from src.config.evaluation import EvaluationConfig
from src.config.finetuning import FineTuningConfig
from src.config.inference import InferenceConfig
from src.core.constants import EXPERIMENT_HUB_OVERRIDES, PROJECT_ROOT_ENV_VAR
from src.core.exceptions import ConfigurationError
from src.core.types import ResumeFrom
from src.services.environment import SecretResolver

# Initialize module-level logger
logger = logging.getLogger(__name__)

# Type variable bound to BaseConfig
ConfigT = TypeVar("ConfigT", bound=BaseConfig)


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """
    Recursively merge two mappings, with override taking precedence.

    Args:
        base (Mapping[str, Any]): The base mapping to merge into.
        override (Mapping[str, Any]): The mapping whose values take precedence.

    Returns:
        dict[str, Any]: A new dictionary containing the merged result.
    """
    merged = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def parse_set_overrides(assignments: Sequence[str]) -> dict[str, Any]:
    """
    Parses a list of override strings into a nested dictionary.

    Args:
        assignments (Sequence[str]): A sequence of "key=value" strings.

    Returns:
        dict[str, Any]: A nested dictionary representing the overrides.

    Raises:
        ConfigurationError: If an assignment does not follow the key=value format.
    """
    result: dict[str, Any] = {}
    for assignment in assignments:
        # Split the assignment into the key and the value components
        key, separator, raw_value = assignment.partition("=")
        key = key.strip()

        # Validate the assignment follows the required KEY=VALUE format
        if not separator or not key or not all(key.split(".")):
            raise ConfigurationError(f"Invalid --set value '{assignment}': expected KEY=VALUE.")

        # Break the key into nested parents and the final leaf node
        *parents, leaf = key.split(".")
        node = result

        # Traverse and build the nested dictionary structure for parent keys
        for parent in parents:
            child = node.setdefault(parent, {})

            # If the path is occupied by a scalar value, we cannot nest further
            if not isinstance(child, dict):
                raise ConfigurationError(
                    f"--set '{assignment}' conflicts with an earlier scalar value for '{parent}'."
                )
            node = child

        # Parse the value component using YAML and assign it to the leaf
        try:
            node[leaf] = yaml.safe_load(raw_value)
        except yaml.YAMLError as exc:
            raise ConfigurationError(f"Invalid YAML value in --set '{assignment}': {exc}") from exc

    return result


class ConfigLoader:
    """
    Loads, merges, and validates configuration files into typed Pydantic models.

    Handles YAML file reading, environment-based defaults, secret injection,
    CLI override merging, and Pydantic model validation.
    """

    def __init__(self, secrets: SecretResolver | None = None) -> None:
        """
        Initialize the loader.

        Args:
            secrets (SecretResolver | None): A SecretResolver instance.
                Defaults to a .
        """
        self._secrets = secrets or SecretResolver()

    @staticmethod
    def _read_yaml(path: Path) -> dict[str, Any]:
        """
        Read and parse a YAML configuration file.

        Args:
            path (Path): The path to the YAML file.

        Returns:
            dict[str, Any]: The dictionary representation of the YAML content.

        Raises:
            ConfigurationError: If the file is missing or contains invalid YAML.
        """
        if not path.is_file():
            raise ConfigurationError(f"Configuration file not found: '{path}'")

        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigurationError(f"Invalid YAML in '{path}': {exc}") from exc

        if not isinstance(loaded, dict):
            raise ConfigurationError(f"Top level of '{path}' must be a mapping.")
        return loaded

    @staticmethod
    def _build(model_cls: type[ConfigT], data: Mapping[str, Any], source: str) -> ConfigT:
        """
        Validate raw configuration data against a Pydantic model.

        Args:
            model_cls (type[ConfigT]): The Pydantic model class to validate against.
            data (Mapping[str, Any]): The raw configuration mapping.
            source (str):A human-readable description of the data source for
                error messages.

        Returns:
            ConfigT: An instantiated and validated configuration model.

        Raises:
            ConfigurationError: If Pydantic validation fails.
        """
        try:
            return model_cls.model_validate(dict(data))
        except ValidationError as exc:
            lines = [
                f"  - {'.'.join(str(part) for part in err['loc']) or '<root>'}: {err['msg']}"
                for err in exc.errors()
            ]
            raise ConfigurationError(f"Invalid configuration ({source}):\n" + "\n".join(lines)) from exc

    def _inject_environment(self, data: dict[str, Any]) -> dict[str, Any]:
        """
        Inject environment-derived defaults into the configuration data.

        Sets the project root from an environment variable if present, and
        populates Hub authentication and namespace from resolved secrets
        when not already configured.

        Args:
            data (dict[str, Any]): The configuration dictionary to augment in place.

        Returns:
            dict[str, Any]: The dictionary with environment-based values.
        """
        # Inject the project root directory from the environment, if set.
        root = os.environ.get(PROJECT_ROOT_ENV_VAR)
        if root:
            data.setdefault("paths", {})["project_root"] = root

        # Ensure the hub section exists before injecting auth details.
        hub = data.setdefault("hub", {})

        # Resolve and inject the Hugging Face token if not already present.
        token = self._secrets.resolve("HF_TOKEN")
        if token and not hub.get("auth"):
            hub.setdefault("auth", {})["token"] = token

        # Resolve and inject the Hugging Face namespace if not already set.
        namespace = self._secrets.resolve("HF_NAMESPACE")
        if namespace and "namespace" not in hub:
            hub["namespace"] = namespace
        return data

    def _prepare(self, config_path: Path, overrides: Mapping[str, Any] | None) -> dict[str, Any]:
        """
        Read a YAML file, inject environment values, and apply overrides.

        CLI overrides take precedence over file contents and environment
        defaults.

        Args:
            config_path (Path): Path to the YAML configuration file.
            overrides (Mapping[str, Any] | None): Nested dictionary of CLI-supplied overrides.

        Returns:
            dict[str, Any] : The merged configuration dictionary ready for model validation.
        """
        data = self._inject_environment(self._read_yaml(config_path))
        return deep_merge(data, overrides or {})

    def _finalize_finetuning(
        self,
        data: dict[str, Any],
        source: str,
        experiment_path: Path | None,
    ) -> FineTuningConfig:
        """
        Apply experiment-specific settings and build fine-tuning configuration.

        When experiment mode is enabled, an optional experiment YAML file is
        merged into the experiment configuration, and the standard experiment
        Hub overrides are applied. The supplied data mapping is updated in place.

        Args:
            data (dict[str, Any]): Prepared configuration values to finalize.
            source (str): Human-readable configuration source used in logging
                and configuration-building diagnostics.
            experiment_path (Path | None): Optional YAML file containing
                experiment-specific configuration values.

        Returns:
            FineTuningConfig: The configuration built from the finalized data.
        """
        # Apply experiment-specific overlays before constructing the config model.
        if data.get("is_experiment"):
            if experiment_path is not None:
                data["experiment"] = deep_merge(
                    data.get("experiment", {}),
                    self._read_yaml(experiment_path),
                )
            data["hub"] = deep_merge(data.get("hub", {}), EXPERIMENT_HUB_OVERRIDES)

        # Record the configuration source and delegate model construction.
        logger.info("Loading fine-tuning configuration from %s.", source)
        return self._build(FineTuningConfig, data, source)

    def load_finetuning(
        self,
        config_path: Path,
        *,
        experiment: bool | None = None,
        experiment_path: Path | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> FineTuningConfig:
        """
        Load and finalize a fine-tuning configuration from a file.

        Args:
            config_path (Path): Path to the primary fine-tuning YAML file.
            experiment (bool | None): Whether to run in experiment mode.
            experiment_path (Path | None): Path to experiment-specific config.
            overrides (Mapping[str, Any] | None): Dictionary of CLI-supplied overrides.

        Returns:
            FineTuningConfig: The finalized fine-tuning configuration.
        """
        # Prepare the base configuration before applying explicit mode settings.
        data = self._prepare(config_path, overrides)

        # An explicit experiment argument takes precedence over prepared data.
        if experiment is not None:
            data["is_experiment"] = experiment

        # Finalize experiment overlays and construct the typed configuration.
        return self._finalize_finetuning(data, f"'{config_path}'", experiment_path)

    def build_finetuning(self, values: Mapping[str, Any]) -> FineTuningConfig:
        """
        Build fine-tuning configuration from programmatic values.

        Args:
            values (Mapping[str, Any]): Configuration values to merge over the
                environment-injected base configuration.

        Returns:
            FineTuningConfig: The finalized fine-tuning configuration.
        """
        # Merge programmatic values into the environment-injected base mapping.
        data = deep_merge(self._inject_environment({}), values)

        # Programmatic construction has no separate experiment file to merge.
        return self._finalize_finetuning(data, "programmatic values", None)

    def load_inference(
        self, config_path: Path, overrides: Mapping[str, Any] | None = None
    ) -> InferenceConfig:
        """
        Load and validate an inference configuration.

        Args:
            config_path (Path): Path to the inference YAML file.
            overrides (Mapping[str, Any] | None): CLI overrides.

        Returns:
            InferenceConfig: A validated InferenceConfig instance.
        """
        return self._build(InferenceConfig, self._prepare(config_path, overrides), str(config_path))

    def load_evaluation(
        self, config_path: Path, overrides: Mapping[str, Any] | None = None
    ) -> EvaluationConfig:
        """
        Load and validate an evaluation configuration.

        Args:
            config_path (Path): Path to the evaluation YAML file.
            overrides (Mapping[str, Any] | None): CLI overrides.

        Returns:
            EvaluationConfig: A validated EvaluationConfig instance.
        """
        return self._build(EvaluationConfig, self._prepare(config_path, overrides), str(config_path))


def build_run_configuration(
    is_experiment: bool,
    resume_from: ResumeFrom,
    project_root_dir: Path | None = None,
    base_model_id: str | None = None,
    load_from: Literal["local", "hub"] | None = None,
    upload_model_to_hub: bool | None = None,
    upload_datasets_to_hub: bool | None = None,
) -> FineTuningConfig:
    """
    Constructs a FineTuningConfig object based on the provided parameters.

    This function assembles the configuration dictionary, injects
    environment-specific variables using the ConfigLoader, and applies
    experiment-related overrides to the hub settings.

    Args:
        is_experiment (bool): Whether the current run is flagged as an experiment.
        resume_from (ResumeFrom): The state or checkpoint to resume from.
        project_root_dir (Path | None): The filesystem path to the project root.
        base_model_id (str | None): The identifier for the base model if used in LoRA.
        load_from (Literal["local", "hub"] | None): The source of the training data.
        upload_model_to_hub (bool | None): Whether the resulting model should be uploaded to the model hub.
        upload_datasets_to_hub (bool | None): Whether raw and processed datasets should be uploaded.

    Returns:
        FineTuningConfig: The fully assembled and validated configuration-object.
    """
    # Initialize the core configuration data structure
    data: dict[str, Any] = {
        "is_experiment": is_experiment,
        "training": {"resume_from": resume_from},
    }

    # Set the project root path if provided
    if project_root_dir is not None:
        data.setdefault("paths", {})["project_root"] = str(project_root_dir)

    # Add LoRA-specific configuration
    if base_model_id is not None:
        data["lora"] = {"base_model_id": base_model_id}

    # Add data-source configuration
    if load_from is not None:
        data["data"] = {"load_from": load_from}

    # Aggregate hub-related upload settings
    hub: dict[str, Any] = {}
    if upload_model_to_hub is not None:
        hub["upload_model"] = upload_model_to_hub

    if upload_datasets_to_hub is not None:
        hub["upload_raw_dataset"] = upload_datasets_to_hub
        hub["upload_processed_dataset"] = upload_datasets_to_hub

    if hub:
        data["hub"] = hub

    # Build and return the final typed configuration object
    return ConfigLoader().build_finetuning(data)
