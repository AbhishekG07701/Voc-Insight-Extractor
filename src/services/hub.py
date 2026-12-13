# Imports
import logging
from typing import Any, Literal

from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import HfApi

from src.config.hub import HubConfig
from src.core.exceptions import ConfigurationError, HubError

# Initialize the module-level logger
logger = logging.getLogger(__name__)


def resolve_hub_repo_id(
    repo_id: str,
    repo_type: Literal["model", "dataset"],
    token: str,
) -> str:
    """
    Resolve the Hugging Face Hub repository identifier.

    Queries the Hub for the repository's current identifier. When the returned
    ID differs from the requested one, a warning is logged so the configured name can be
    corrected.

    Args:
        repo_id (str): The configured repository identifier
        repo_type (str): The type of Hub repository, either "model" or "dataset".
        token (str): Hugging Face authentication token used for the API request.

    Returns:
        str: The resolved repository identifier from the Hub, or the original
            `repo_id` if resolution fails.
    """
    # Query the Hub API for repository metadata.
    try:
        resolved = HfApi(token=token).repo_info(repo_id=repo_id, repo_type=repo_type).id
    except Exception:
        logger.warning("Could not resolve the final Hub repo for '%s'.", repo_id, exc_info=True)
        return repo_id

    # Warn if the repository has been renamed so the user can update their configuration.
    if resolved.lower() != repo_id.lower():
        logger.warning(
            "Hub %s repo '%s' redirects to '%s' (it was renamed): content went to '%s'. "
            "Update the configured repo name to match.",
            repo_type,
            repo_id,
            resolved,
            resolved,
        )
    return resolved


class HubDatasetService:
    """
    Service for loading and publishing Hugging Face Hub dataset splits.

    Handles dataset upload and download operations, including split
    loading, sample counting, and repository resolution, using the
    authentication and settings defined in :class:`HubConfig`.
    """

    def __init__(self, hub: HubConfig) -> None:
        """
        Initialize the service with Hub configuration.

        Args:
            hub (HubConfig): HubConfig instance providing repository and auth settings.
        """
        self._hub: HubConfig = hub

    def load_processed_splits(self) -> DatasetDict:
        """
        Loads pre-processed dataset splits from the configured Hub repository.

        Returns:
            DatasetDict: The named splits downloaded from the Hub.

        Raises:
            HubError: If the dataset cannot be loaded or does not contain
                named splits
        """
        repo_id = self._hub.processed_dataset_repo_id
        token = self._hub.auth.get_token_value()

        # Warn if no token is available.
        if token is None:
            logger.warning("No Hub token configured; attempting anonymous access to '%s'.", repo_id)

        logger.info("Loading pre-processed dataset splits from Hub: '%s'", repo_id)
        try:
            # Load the dataset
            splits = load_dataset(repo_id, token=token)
        except Exception as exc:
            raise HubError(f"Failed to load dataset from Hub '{repo_id}': {exc}") from exc

        if not isinstance(splits, DatasetDict):
            raise HubError(f"Hub dataset '{repo_id}' did not contain named splits.")

        logger.info("Loaded splits: %s", {name: len(split) for name, split in splits.items()})
        return splits

    def publish(
        self,
        dataset: Dataset | DatasetDict,
        dataset_type: str,
        repo_id: str,
        commit_message: str,
    ) -> None:
        """
        Uploads a dataset to the configured Hub repository.

        Args:
            dataset (Dataset | DatasetDict): The dataset or dataset dictionary to upload.
            dataset_type (str): Human-readable description of the dataset (e.g. "training"
                or "evaluation") used in log messages.
            repo_id (str): Target repository identifier on the Hub.
            commit_message (str): Commit message recorded with the upload.

        Raises:
            ConfigurationError: If no Hugging Face token is configured.
            HubError: If the upload to the Hub fails.
        """
        token = self._hub.auth.get_token_value()
        if token is None:
            raise ConfigurationError("A Hugging Face token is required to upload datasets.")

        # Calculate total sample count for logging.
        total = (
            sum(len(split) for split in dataset.values())
            if isinstance(dataset, DatasetDict)
            else len(dataset)
        )
        logger.info(
            "Uploading %s dataset (%d samples) to 'https://huggingface.co/datasets/%s' (private=%s).",
            dataset_type,
            total,
            repo_id,
            self._hub.private,
        )

        try:
            dataset.push_to_hub(
                repo_id=repo_id,
                private=self._hub.private,
                token=token,
                commit_message=commit_message,
            )
        except Exception as exc:
            raise HubError(f"Upload of the {dataset_type} dataset to '{repo_id}' failed: {exc}") from exc

        # Resolve after the upload in case the target repo was renamed, so the
        # completion log points at the repository that actually holds the data.
        resolved = resolve_hub_repo_id(repo_id, "dataset", token)
        logger.info("Dataset upload complete: 'https://huggingface.co/datasets/%s'.", resolved)


class HubModelPublisher:
    """
    Service for publishing fine-tuned models to the Hugging Face Hub.

    Handles model uploads based on configuration, merges LoRA adapters during
    the push, and resolves the repository identifier afterward.
    """

    def __init__(self, hub: HubConfig) -> None:
        """
        Initialize the publisher with Hub configuration.

        Args:
            hub (HubConfig): HubConfig instance providing repository and auth settings.
        """
        self._hub: HubConfig = hub

    def publish(
        self,
        model: Any,
        tokenizer: Any,
        repo_id: str,
        metric_name: str,
        best_metric: float | None = None,
    ) -> None:
        """
        Upload the merged fine-tuned model and its tokenizer to the Hub.

        Upload is skipped entirely when model uploads are disabled in the
        configuration. LoRA adapters are merged into a 16-bit model during push.

        Args:
            model (Any): The model to merge and upload.
            tokenizer (Any): The tokenizer associated with the model.
            repo_id (str): Target repository identifier on the Hub.
            metric_name (str): Name of the metric (e.g., "eval_loss") for commit message.
            best_metric (float | None): Best metric value achieved during training. Included in
                the commit message when provided.

        Raises:
            ConfigurationError: If `upload_model` is enabled but no Hugging Face token is configured.
            HubError: If the model upload fails for any reason.
        """
        if not self._hub.upload_model:
            logger.info("Model upload is disabled in the configuration. Skipping.")
            return

        token = self._hub.auth.get_token_value()
        if token is None:
            raise ConfigurationError("Hugging Face token is required to upload the model.")

        # Build a commit message that includes the best metric when available.
        message = "Upload best merged fine-tuned model"
        if best_metric is not None:
            message += f" (best {metric_name}={best_metric:.6f})"

        logger.info("Merging LoRA adapters and uploading to: '%s'.", repo_id)
        try:
            model.push_to_hub_merged(
                repo_id=repo_id,
                tokenizer=tokenizer,
                save_method="merged_16bit",
                private=self._hub.private,
                token=token,
                commit_message=message,
            )
        except Exception as exc:
            raise HubError(f"Failed to upload model to '{repo_id}': {exc}") from exc

        # Resolve the repo ID after upload to detect renames.
        resolved = resolve_hub_repo_id(repo_id, "model", token)
        logger.info("Merged model upload complete: 'https://huggingface.co/%s'.", resolved)
