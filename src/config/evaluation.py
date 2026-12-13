# Imports
from typing import Any, Literal

from pydantic import Field, HttpUrl, model_validator

from src.config.base import BaseConfig, PathConfig
from src.config.data import DataConfig
from src.config.hub import HubConfig
from src.config.inference import InferenceSettings
from src.config.logging_config import LoggingConfig
from src.core.constants import DEFAULT_REQUESTS_PER_MINUTE, SAFE_FILENAME_PART
from src.core.exceptions import ConfigurationError


class TimeoutConfig(BaseConfig):
    """
    HTTP client timeout settings for a provider.

    Attributes:
        connect_seconds (float): Maximum time to establish a connection.
        read_seconds (float): Maximum time to wait for response data.
        write_seconds (float): Maximum time to send request data.
        pool_seconds (float): Maximum time to acquire a connection from the pool.
    """

    connect_seconds: float = Field(default=10.0, gt=0)
    read_seconds: float = Field(default=120.0, gt=0)
    write_seconds: float = Field(default=30.0, gt=0)
    pool_seconds: float = Field(default=30.0, gt=0)


class RetryConfig(BaseConfig):
    """
    Retry policy configuration for transient HTTP failures.

    Attributes:
        max_attempts (int): Maximum number of attempts, including the initial request.
        base_delay_seconds (float): Base delay between retries.
        max_delay_seconds (float): Upper bound on the delay between retries.
        max_retry_after_seconds (float): Upper bound applied to a server `Retry-After` value.
        retry_status_codes (frozenset[int]): HTTP status codes treated as transient.
    """

    max_attempts: int = Field(default=3, ge=1)
    base_delay_seconds: float = Field(default=1.0, gt=0)
    max_delay_seconds: float = Field(default=60.0, gt=0)
    max_retry_after_seconds: float = Field(default=120.0, gt=0)
    retry_status_codes: frozenset[int] = Field(default=frozenset({408, 429, 500, 502, 503, 504}))

    @model_validator(mode="after")
    def validate_delays(self) -> "RetryConfig":
        """
        Ensure the base retry delay does not exceed the maximum retry delay.

        Returns:
            RetryConfig: The validated configuration instance.

        Raises:
            ValueError: If `base_delay_seconds` is greater than `max_delay_seconds`.
        """
        if self.base_delay_seconds > self.max_delay_seconds:
            raise ValueError("base_delay_seconds must be <= max_delay_seconds")
        return self


class NimProviderConfig(BaseConfig):
    """
    Configuration for a single NVIDIA NIM provider.

    Defines connection, authentication, rate-limiting, timeout, retry, and
    request parameter settings used when communicating with a NIM endpoint.

    Attributes:
        provider_id (str): Unique identifier for the provider.
        enabled (bool): Whether the provider is enabled.
        base_url (HttpUrl): Base URL of the NIM provider endpoint.
        model (str): Model identifier used by the provider.
        api_key_env_var (str): Name of the env variable holding the primary API key.
        extra_api_key_env_vars (list[str]): Names of env variables holding additional API keys.
        requests_per_minute (float): Maximum requests per minute permitted for the provider.
        burst (int): Maximum burst size for request rate limiting.
        shared_requests_per_minute (float | None): Shared request limit across all API keys.
        max_concurrent_requests (int): Maximum number of concurrent requests allowed.
        timeouts (TimeoutConfig): Timeout configuration for provider requests.
        retry (RetryConfig | None): Retry configuration, if any.
        request_params (dict[str, Any]): Default request parameters passed to the provider.
        include_error_detail (bool): Whether to keep a truncated error message in records.
    """

    provider_id: str
    enabled: bool = True
    base_url: HttpUrl
    model: str = Field(min_length=1)
    api_key_env_var: str = Field(
        min_length=1,
        description="Name of the environment variable holding the (first) API key.",
    )
    extra_api_key_env_vars: list[str] = Field(
        default_factory=list,
        description="Names of environment variables holding additional API keys for the same endpoint.",
    )
    requests_per_minute: float = Field(
        default=float(DEFAULT_REQUESTS_PER_MINUTE),
        gt=0,
    )
    burst: int = Field(default=1, ge=1)
    shared_requests_per_minute: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Request-start limit shared by all keys. Set it when the keys belong to one account "
            "or organization; leave it unset only when each key has an independent quota."
        ),
    )
    max_concurrent_requests: int = Field(default=4, ge=1)
    timeouts: TimeoutConfig = Field(default_factory=TimeoutConfig)
    retry: RetryConfig | None = Field(default=None)
    request_params: dict[str, Any] = Field(
        default_factory=lambda: {
            "temperature": 0.0,
            "max_tokens": 8192,
        }
    )
    include_error_detail: bool = Field(default=False)

    @property
    def api_key_env_var_names(self) -> list[str]:
        """
        Return the full list of API key environment variable names.

        Returns:
            list[str]: The primary API key environment variable name followed
                by any additional API key environment variable names.
        """
        return [self.api_key_env_var, *self.extra_api_key_env_vars]

    @model_validator(mode="after")
    def validate_api_key_env_vars(self) -> "NimProviderConfig":
        """
        Validate API key environment variable names after model initialization.

        Ensures that all configured API key environment variable names are
        non-empty and unique.

        Returns:
            NimProviderConfig: The validated configuration instance.

        Raises:
            ValueError: If any environment variable name is empty or consists
                only of whitespace, or if duplicate names are detected.
        """
        names = self.api_key_env_var_names

        if any(not name.strip() for name in names):
            raise ValueError("API-key environment variable names must not be empty")
        if len(set(names)) != len(names):
            raise ValueError("API-key environment variable names must be unique")

        return self


class EvaluationDatasetConfig(BaseConfig):
    """
    Configuration for the evaluation dataset source.

    Attributes:
        source (Literal["local", "hub"]): Source of the evaluation dataset. Defaults to "hub".
        split (str): Name of the dataset split to evaluate. Defaults to "test".
        sample_limit (int | None): Maximum number of samples to evaluate. None evaluates the whole split.
    """

    source: Literal["local", "hub"] = "hub"
    split: str = "test"
    sample_limit: int | None = Field(default=None, ge=1, description="None = whole split.")


class EvaluationConfig(BaseConfig):
    """
    Configuration for an evaluation run.

    Aggregates the nested configuration sections such as the judge
    provider, run identifier, and progress logging interval.

    Attributes:
        run_id (str | None): Identifier for the evaluation run.
        paths (PathConfig): File-system path configuration.
        data (DataConfig): Dataset loading and splitting configuration.
        hub (HubConfig): Hub-related configuration.
        logging (LoggingConfig): Logging configuration.
        dataset (EvaluationDatasetConfig): Evaluation dataset configuration.
        inference (InferenceSettings): Model inference settings.
        judge (NimProviderConfig | None): LLM judge used to evaluate the model.
        retry (RetryConfig): Retry behavior configuration.
        progress_log_interval (int): Interval at which evaluation progress is logged.
            Must be at least 1.
    """

    run_id: str | None = None
    paths: PathConfig = Field(default_factory=PathConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    hub: HubConfig = Field(default_factory=HubConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    dataset: EvaluationDatasetConfig = Field(default_factory=EvaluationDatasetConfig)
    inference: InferenceSettings = Field(default_factory=InferenceSettings)
    judge: NimProviderConfig | None = Field(
        default=None,
        description="LLM judge used to evaluate the model.",
    )
    retry: RetryConfig = Field(default_factory=RetryConfig)
    progress_log_interval: int = Field(default=10, ge=1)

    def require_judge(self) -> NimProviderConfig:
        """
        Return the configured LLM judge provider.

        The provider must both exist and be enabled. A disabled provider is
        therefore treated the same as an omitted provider by this method.

        Returns:
            NimProviderConfig: The configured, enabled judge provider.

        Raises:
            ConfigurationError: If no judge is configured or the configured
                judge provider is disabled.
        """
        if self.judge is None or not self.judge.enabled:
            raise ConfigurationError("No enabled `judge` provider is configured in the evaluation config.")
        return self.judge

    @model_validator(mode="after")
    def validate_judge(self) -> "EvaluationConfig":
        """
        Validate the judge provider identifier after model initialization.

        Ensures that, when a judge is configured, its provider identifier
        contains only characters safe for use in filenames.

        Returns:
            EvaluationConfig: The validated configuration instance.

        Raises:
            ValueError: If `judge.provider_id` contains characters other than
                letters, digits, '.', '_', and '-'.
        """
        if self.judge is not None and not SAFE_FILENAME_PART.fullmatch(self.judge.provider_id):
            raise ValueError("judge.provider_id may only contain letters, digits, '.', '_' and '-'")
        return self
