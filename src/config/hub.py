# Imports
from pydantic import Field, SecretStr, computed_field

from src.config.base import BaseConfig
from src.core.constants import (
    DEFAULT_HUGGINGFACE_NAMESPACE,
    FINE_TUNED_MODEL_SUFFIX,
    PROCESSED_DATASET_REPO,
    RAW_DATASET_REPO,
)


def build_huggingface_repository_id(repository_name: str, namespace: str) -> str:
    """
    Constructs a full Hugging Face repository identifier.

    Args:
        repository_name (str): The name of the repository.
        namespace (str): The organization or user namespace to use.

    Returns:
        str: The formatted repository ID ("namespace/repository_name").
    """
    return f"{namespace}/{repository_name}"


def extract_repository_name_from_id(repo_id: str) -> str:
    """
    Extract the repository name from a Hugging Face repository ID.

    Args:
        repo_id (str): The full repository ID (e.g., "organization/model-name").

    Returns:
        str: The repository name after the last slash.
    """
    # Use rsplit with maxsplit=1 to split only from the right.
    # If no slash is found, the original string is returned.
    return repo_id.rsplit("/", maxsplit=1)[-1]


def build_fine_tuned_repo_id(
    base_model_id: str,
    namespace: str,
    artifact_suffix: str = FINE_TUNED_MODEL_SUFFIX,
) -> str:
    """
    Builds a fine-tuned model repository ID from a base model ID.

    This method takes a base model identifier, extracts its repository name,
    appends a specific suffix, and formats it into a valid HuggingFace
    repository identifier.

    Args:
        base_model_id (str): The base model repository ID.
        namespace (str): The Hugging Face namespace or organization.
        artifact_suffix (str): The suffix appended to the base model name.
            Defaults to FINE_TUNED_MODEL_SUFFIX.

    Returns:
        str: The fine-tuned model repository ID.

    Raises:
        ConfigurationError: If no repository name can be derived from `base_model_id`.
    """
    # Extract the repository name from the provided model ID
    base_name = extract_repository_name_from_id(base_model_id)
    if not base_name:
        raise ValueError(f"Cannot derive artifact name from base model id: '{base_model_id}'")

    return build_huggingface_repository_id(f"{base_name}-{artifact_suffix}", namespace)


class HubTokenConfig(BaseConfig):
    """
    Configuration for Hugging Face authentication tokens.

    Attributes:
        token (SecretStr | None): The API token for HuggingFace.
    """

    token: SecretStr | None = Field(default=None)

    def get_token_value(self) -> str | None:
        """
        Retrieves the raw value of the secret token.

        Returns:
            str | None: The decrypted token string, or None if not set.
        """
        return self.token.get_secret_value() if self.token else None


class HubConfig(BaseConfig):
    """
    Configuration for Hugging Face hub interactions.

    This class manages namespaces, repository names, upload flags, and authentication
    for pushing datasets and models to the Hugging Face Hub.

    Attributes:
        auth (HuggingFaceTokenConfig): Token configuration for authentication.
        namespace (str): The Hugging Face namespace or organization.
        fine_tuned_model_suffix (str): Suffix appended to fine-tuned model names.
        raw_dataset_repo_name (str): Repository name for the raw dataset.
        processed_dataset_repo_name (str): Repository name for the processed dataset.
        private (bool): Whether created repositories should be set to private.
        upload_raw_dataset (bool): Whether to upload the raw dataset.
        upload_processed_dataset (bool): Whether to upload the processed dataset.
        upload_model (bool): Whether to upload the fine-tuned model.
    """

    auth: HubTokenConfig = Field(default_factory=HubTokenConfig)
    namespace: str = Field(default=DEFAULT_HUGGINGFACE_NAMESPACE, min_length=1)
    fine_tuned_model_suffix: str = Field(default=FINE_TUNED_MODEL_SUFFIX)
    raw_dataset_repo_name: str = Field(default=RAW_DATASET_REPO)
    processed_dataset_repo_name: str = Field(default=PROCESSED_DATASET_REPO)
    private: bool = Field(default=True)
    upload_raw_dataset: bool = Field(default=False)
    upload_processed_dataset: bool = Field(default=False)
    upload_model: bool = Field(default=False)

    @computed_field
    @property
    def raw_dataset_repo_id(self) -> str:
        """
        Constructs the full repository identifier for the raw dataset.

        Returns:
            str: The formatted repository ID (namespace/repo_name).
        """
        return build_huggingface_repository_id(self.raw_dataset_repo_name, self.namespace)

    @computed_field
    @property
    def processed_dataset_repo_id(self) -> str:
        """
        Constructs the full repository identifier for the processed dataset.

        Returns:
            str: The formatted repository ID (namespace/repo_name).
        """
        return build_huggingface_repository_id(self.processed_dataset_repo_name, self.namespace)

    def generate_fine_tuned_repo_id(self, base_model_id: str) -> str:
        """
        Generate a fine-tuned model repository ID for a given base model.

        Args:
            base_model_id (str): The base model repository ID.

        Returns:
            str: The generated fine-tuned model repository ID.
        """
        return build_fine_tuned_repo_id(base_model_id, self.namespace, self.fine_tuned_model_suffix)
