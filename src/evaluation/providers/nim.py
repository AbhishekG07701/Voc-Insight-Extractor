# Imports
import asyncio
import json
import logging
import random
import time
from typing import Any, cast

import openai
from openai.types.chat import ChatCompletionMessageParam

from src.config.evaluation import NimProviderConfig, RetryConfig
from src.core.exceptions import (
    NonRetryableProviderError,
    ProviderConfigurationError,
    ProviderError,
    RateLimitedError,
    ResponseFormatError,
    RetryableProviderError,
)
from src.core.prompts import ChatPromptBuilder
from src.core.types import GenerationOutput, GenerationRequest
from src.evaluation.providers.rate_limiter import AsyncRateLimiter
from src.evaluation.providers.retry import RetryPolicy, parse_retry_after

logger = logging.getLogger(__name__)

# Constants for error handling
PROVIDER_FATAL_HINTS: dict[int, str] = {
    401: "unauthorized: check the API key",
    403: "forbidden: key lacks access",
    404: "not found: check base_url and model",
}
ERROR_DETAIL_LIMIT: int = 200


class NimProvider:
    """
    Generates chat completions through a NVIDIA NIM-compatible OpenAI endpoint.

    Handles building prompts, enforcing concurrency and rate limits, calling
    the OpenAI SDK, mapping provider errors to domain exceptions, tracking consecutive
    failures, and returning structured generation output.
    """

    def __init__(
        self,
        config: NimProviderConfig,
        api_key: str,
        retry: RetryConfig,
        *,
        prompt_builder: ChatPromptBuilder | None = None,
        http_client: Any | None = None,
        limiter: AsyncRateLimiter | None = None,
        rng: random.Random | None = None,
        provider_id: str | None = None,
    ) -> None:
        """
        Initialize the provider with configuration, credentials, and dependencies.

        Args:
            config (NimProviderConfig): Provider-specific configurations.
            api_key (str): API key used to authenticate with the provider.
            retry (RetryConfig): Retry configuration used to construct the retry policy.
            prompt_builder (ChatPromptBuilder | None): Prompt builder used to construct chat messages.
            http_client (Any | None): HTTP client passed to the OpenAI SDK.
            limiter (AsyncRateLimiter | None): Async rate limiter.
            rng (random.Random | None): Random number generator used for jitter in retry delays.
            provider_id (str): Unique identifier for the provider.

        Raises:
            ValueError: Propagated from AsyncRateLimiter if requests_per_minute
                or burst values are invalid.
        """
        # Store configuration and resolve the provider identifier.
        self._config = config
        self._provider_id = provider_id or config.provider_id

        # Initialize prompt construction and retry policy.
        self._prompts = prompt_builder or ChatPromptBuilder()
        self._retry = RetryPolicy(retry, rng)

        # Set up rate limiting and concurrency controls.
        self._limiter = limiter or AsyncRateLimiter(config.requests_per_minute, config.burst)
        self._semaphore = asyncio.Semaphore(config.max_concurrent_requests)

        # Construct the underlying async OpenAI client with configured timeouts.
        timeouts = config.timeouts
        self._client = openai.AsyncOpenAI(
            base_url=str(config.base_url),
            api_key=api_key,
            timeout=openai.Timeout(
                connect=timeouts.connect_seconds,
                read=timeouts.read_seconds,
                write=timeouts.write_seconds,
                pool=timeouts.pool_seconds,
            ),
            max_retries=0,
            http_client=http_client,
        )

        # Initialize provider health tracking state.
        self._consecutive_failures = 0
        self._disabled_reason: str | None = None

    def __repr__(self) -> str:
        """
        Returns a string representation of the provider instance.
        """
        return f"NimProvider(provider_id={self.provider_id!r}, model={self._config.model!r})"

    @property
    def provider_id(self) -> str:
        """
        Returns a string identifier of the configured provider instance.
        """
        return self._provider_id

    @property
    def max_concurrency(self) -> int:
        """
        Returns the maximum number of allowed concurrent requests.
        """
        return self._config.max_concurrent_requests

    @property
    def retry_policy(self) -> RetryPolicy:
        """
        Returns the current retry policy instance in use.
        """
        return self._retry

    @property
    def is_usable(self) -> bool:
        """
        Checks if the provider is currently active (not disabled).
        """
        return self._disabled_reason is None

    async def wait_until_ready(self) -> None:
        """
        Waits until the provider's rate limiter cooldown has elapsed.
        """
        await self._limiter.wait_for_cooldown()

    async def aclose(self) -> None:
        """
        Closes the underlying async OpenAI client.
        """
        await self._client.close()

    def _error_detail(self, exc: openai.APIStatusError) -> str | None:
        """
        Formats a detailed error message from an API status error.

        Args:
             exc (openai.APIStatusError): The OpenAI API status error to inspect.

        Returns:
            str | None: A formatted error string or None if not available.
        """
        # Collect structured error fields, optionally including the server-supplied message.
        parts = [str(value) for value in (exc.type, exc.code) if value is not None]
        if self._config.include_error_detail and isinstance(exc.body, dict) and exc.body.get("message"):
            parts.append(str(exc.body["message"]))

        # Join and truncate to the configured limit, returning None if empty.
        return " ".join(parts)[:ERROR_DETAIL_LIMIT] or None

    def _status_error(self, exc: openai.APIStatusError) -> ProviderError:
        """
        Maps HTTP status codes to specific ProviderErrors.

        Args:
            exc (openai.APIStatusError): The OpenAI API status error.

        Returns:
            ProviderError: A domain-specific exception instance corresponding to
                the status code and retry configuration.
        """
        # Build the common error payload shared by all status-derived failures.
        status = exc.status_code
        common: dict[str, Any] = {
            "kind": f"http_{status}",
            "status_code": status,
            "retry_after_seconds": parse_retry_after(exc.response.headers.get("retry-after")),
            "detail": self._error_detail(exc),
        }
        message = f"{self.provider_id}: HTTP {status}"

        # Map status codes to specific error types based on retry semantics.
        if status == 429:
            return RateLimitedError(f"{message} (rate limited)", **common)

        if status in self._retry.retry_status_codes:
            return RetryableProviderError(f"{message} (transient)", **common)

        if status in PROVIDER_FATAL_HINTS:
            return ProviderConfigurationError(f"{message} ({PROVIDER_FATAL_HINTS[status]})", **common)

        return NonRetryableProviderError(f"{message} (not retryable)", **common)

    @staticmethod
    def _transport_kind(exc: openai.APIConnectionError, default: str) -> str:
        """
        Identifies the type of underlying transport error type from a connection error.

        Args:
            exc (openai.APIConnectionError): The OpenAI API connection error.
            default (str): Fallback string used when no underlying cause is present.

        Returns:
            str: The class name of the underlying exception cause, or the default
                value if no cause is available.
        """
        return type(exc.__cause__).__name__ if exc.__cause__ is not None else default

    @staticmethod
    def _extract_completion(completion: Any) -> tuple[str, str | None]:
        """
        Extract generated text and finish reason from an SDK completion response.

        Args:
            completion (Any): The raw completion object returned by the OpenAI SDK.

        Returns:
            tuple[str, str | None]: The extracted text content and the finish reason,
                or None if no finish reason is available.

        Raises:
            ResponseFormatError: If the response is not valid JSON, has an unexpected
                structure, or contains empty content.
        """
        # Reject raw string responses that indicate malformed JSON.
        if isinstance(completion, str):
            raise ResponseFormatError("Response body not valid JSON", kind="malformed_json")

        # Navigate the expected response structure to retrieve content.
        try:
            choice = completion.choices[0]
            content = choice.message.content
        except (AttributeError, IndexError, TypeError) as exc:
            raise ResponseFormatError("Unexpected response structure", kind="unexpected_structure") from exc

        # Normalize list-based content by concatenating text parts.
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))

        # Validate that usable text content was returned.
        if not isinstance(content, str) or not content.strip():
            reasoning_only = bool(getattr(choice.message, "reasoning_content", None))
            hint = (
                " (only reasoning_content returned: raise max_tokens or disable thinking)"
                if reasoning_only
                else ""
            )
            raise ResponseFormatError(f"Empty completion{hint}", kind="empty_completion")

        return content, choice.finish_reason

    async def _create_completion(self, request: GenerationRequest) -> Any:
        """
        Send a chat completion request to the OpenAI-compatible endpoint.

        Args:
            request (GenerationRequest): The generation request containing
                the input text and metadata.

        Returns:
            Any: The raw completion object returned by the OpenAI SDK.

        Raises:
            RetryableProviderError: If the request times out or encounters a
                connection error.
            ResponseFormatError: If the response body contains invalid JSON.
        """
        try:
            # build_messages yields role/content dicts, matching the SDK's message shape
            return await self._client.chat.completions.create(
                model=self._config.model,
                messages=cast(
                    list[ChatCompletionMessageParam],
                    self._prompts.build_messages(request.email_text),
                ),
                extra_body=self._config.request_params,
            )

        except openai.APIStatusError as exc:
            raise self._status_error(exc) from exc

        except openai.APITimeoutError as exc:
            raise RetryableProviderError(
                f"{self.provider_id}: request timed out", kind=self._transport_kind(exc, "timeout")
            ) from exc

        except openai.APIConnectionError as exc:
            raise RetryableProviderError(
                f"{self.provider_id}: connection error", kind=self._transport_kind(exc, "connection_error")
            ) from exc

        except json.JSONDecodeError as exc:
            raise ResponseFormatError(
                f"{self.provider_id}: response body not valid JSON", kind="malformed_json"
            ) from exc

    def _register_failure(self, error: ProviderError) -> None:
        """
        Record a provider failure and update internal backoff state.

        Permanent faults disable the provider for the remainder of the run.
        Retryable failures increment the consecutive-failure counter and pause
        the rate limiter for a policy-derived delay.

        Args:
            error (ProviderError): The classified provider error to register.
        """
        # Disable the provider permanently if the error is fatal.
        if error.disables_provider:
            self._disabled_reason = error.kind
            logger.error(
                "Provider disabled for this run after a permanent fault.",
                extra={
                    "provider_id": self.provider_id,
                    "error_kind": error.kind,
                    "status_code": error.status_code,
                },
            )
            return

        # Ignore non-retryable errors and response format issues.
        if not error.retryable or isinstance(error, ResponseFormatError):
            return

        # Increment failure count and compute a penalty delay.
        self._consecutive_failures += 1
        delay = self._retry.penalty_seconds(error, self._consecutive_failures)

        # Only a 429 is evidence about the shared quota; other transient errors are per key.
        self._limiter.pause_for(delay, propagate=isinstance(error, RateLimitedError))

        logger.warning(
            "Provider request failed; pausing dispatch to this provider.",
            extra={
                "provider_id": self.provider_id,
                "error_kind": error.kind,
                "status_code": error.status_code,
                "retry_delay_s": round(delay, 3),
            },
        )

    async def generate(self, request: GenerationRequest) -> GenerationOutput:
        """
        Generate a completion for the supplied request.

        Acquires the concurrency semaphore and rate limiter slot, invokes the
        completion endpoint, extracts the response text, and returns structured
        output. On provider errors, records the failure before re-raising.

        Args:
            request (GenerationRequest): The generation request to process.

        Returns:
            GenerationOutput: The generated text and metadata.

        Raises:
            ProviderError: If the generation fails and is not retryable.
        """
        # Enforce concurrency limits and wait for rate limiter availability.
        async with self._semaphore:
            await self._limiter.acquire()
            started = time.perf_counter()

            # Dispatch the request and extract the completion.
            try:
                completion = await self._create_completion(request)
                text, finish_reason = self._extract_completion(completion)
            except ProviderError as error:
                self._register_failure(error)
                raise

            # Reset failure tracking on success and build the output.
            self._consecutive_failures = 0
            return GenerationOutput(
                sample_id=request.sample_id,
                text=text,
                backend_id=self.provider_id,
                latency_seconds=time.perf_counter() - started,
                finish_reason=finish_reason,
            )
