# Imports
import logging
from typing import Any

from src.config.base import PathConfig
from src.config.hub import HubConfig
from src.config.inference import InferenceSettings
from src.core.exceptions import ModelLoadError
from src.core.prompts import ChatPromptBuilder
from src.models.base_loader import BaseModelLoader

# Initialize the module-level logger
logger = logging.getLogger(__name__)


class InferenceModelLoader:
    """
    Loads a fine-tuned model and prepares it for inference.

    Resolves the model location from the supplied configuration and delegates
    model and tokenizer loading to a :class:`BaseModelLoader` implementation.
    """

    def __init__(
        self,
        settings: InferenceSettings,
        paths: PathConfig,
        hub: HubConfig,
        loader: BaseModelLoader | None = None,
    ) -> None:
        """
        Initialize the loader with inference and environment configuration.

        Args:
            settings (InferenceSettings): Inference settings containing model configuration.
            paths (PathConfig): Path configuration used when resolving local model locations.
            hub (HubConfig): Hub configuration used to resolve remote model locations and credentials.
            loader (BaseModelLoader | None): Pre-configured base model loader. When omitted, a
                default :class:`BaseModelLoader` is created using the model name from `settings`
                and the Hub authentication token.
        """
        # Resolve the model location once so repeated load() calls and the
        # `model_location` property remain consistent with the initial settings.
        self._location = settings.resolve_model_location(paths, hub)

        # Fall back to the default loader when no custom loader is supplied.
        self._loader = loader or BaseModelLoader(
            settings.model,
            hub.auth.get_token_value(),
        )

    @property
    def model_location(self) -> str:
        """
        Return the resolved location of the model to load.

        Returns:
            str: The model path or identifier resolved during initialization.
        """
        return self._location

    def load(self) -> tuple[Any, Any]:
        """
        Loads the fine-tuned model and prepares it for inference.

        The model is loaded through the configured loader, its chat template is
        validated, and the model is switched into inference mode.

        Returns:
            tuple[Any, Any]: The loaded model and its tokenizer.

        Raises:
            ModelLoadError: If the model or tokenizer cannot be prepared for inference.
        """
        # Import lazily so unsloth is only required when a model is loaded.
        from unsloth import FastLanguageModel

        # Load the model and tokenizer from the resolved location.
        logger.info("Loading fine-tuned model for inference from '%s'.", self._location)
        model, tokenizer = self._loader.load(self._location)
        try:
            # Prepare the tokenizer and model for inference.
            ChatPromptBuilder.ensure_chat_template(tokenizer)
            FastLanguageModel.for_inference(model)
        except Exception as exc:
            raise ModelLoadError(f"Could not prepare '{self._location}' for inference: {exc}") from exc
        return model, tokenizer
