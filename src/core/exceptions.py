class VoCPipelineError(Exception):
    """
    Base class for all project-specific errors.
    """


class ConfigurationError(VoCPipelineError, ValueError):
    """
    Invalid or missing configuration, detected at startup.
    """


class DataValidationError(VoCPipelineError, ValueError):
    """
    Input records or datasets violate the expected schema or invariants.
    """


class EnvironmentSetupError(VoCPipelineError, RuntimeError):
    """
    The runtime environment (GPU, secrets, drive) is not usable.
    """


class DatasetBuildError(VoCPipelineError, RuntimeError):
    """
    Dataset construction (merge, format, split, publish) failed.
    """


class HubError(VoCPipelineError, RuntimeError):
    """
    A Hugging Face Hub operation failed.
    """


class ModelLoadError(VoCPipelineError, RuntimeError):
    """
    Model or tokenizer could not be loaded or configured.
    """


class TrainingError(VoCPipelineError, RuntimeError):
    """
    Fine-tuning failed.
    """


class ModelModeRestoreError(TrainingError):
    """
    The model could not be switched back to training mode after generation.
    """


class InferenceError(VoCPipelineError, RuntimeError):
    """
    Local inference failed.
    """


class EvaluationError(VoCPipelineError, RuntimeError):
    """
    Evaluation orchestration failed.
    """


class ProviderError(VoCPipelineError):
    """
    Normalized failure of a remote inference provider request.

    Attributes:
        kind: Short machine-readable category (e.g. `http_429`, `read_timeout`).
        status_code: HTTP status code when the failure came from a response.
        retry_after_seconds: Server-provided delay (`Retry-After`) when present.
        detail: Optional redacted diagnostic text.
        retryable: Whether the request may be attempted again.
        disables_provider: Whether the fault is provider-wide (credentials, endpoint)
            rather than specific to the sample, so the provider should leave rotation.
    """

    retryable: bool = False
    disables_provider: bool = False

    def __init__(
        self,
        message: str,
        *,
        kind: str,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds
        self.detail = detail


class RetryableProviderError(ProviderError):
    """
    Transient failure: timeouts, transport errors, 408/5xx, empty or malformed bodies.
    """

    retryable = True


class RateLimitedError(RetryableProviderError):
    """
    HTTP 429. Triggers a provider-wide cooldown before any further dispatch.
    """


class ResponseFormatError(RetryableProviderError):
    """
    The response body was not valid JSON, lacked the expected structure, or was empty.
    """


class NonRetryableProviderError(ProviderError):
    """
    Permanent failure of this request (e.g. 400, 409, unexpected local error).
    """


class ProviderConfigurationError(NonRetryableProviderError):
    """
    Provider-wide permanent fault (401/403/404): the endpoint or credentials are wrong.
    """

    disables_provider = True
