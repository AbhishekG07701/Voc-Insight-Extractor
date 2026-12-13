# Imports
from typing import Protocol, runtime_checkable

from src.core.types import GenerationOutput, GenerationRequest
from src.evaluation.providers.retry import RetryPolicy


@runtime_checkable
class InferenceProvider(Protocol):
    """
    Interface for asynchronous inference providers.

    Classes implementing the members of this protocol are recognized as
    inference providers by runtime `isinstance` checks. Providers manage
    their own readiness, concurrency limits, retry behavior, request
    generation, and resource cleanup.
    """

    @property
    def provider_id(self) -> str:
        """
        Get the unique identifier for this provider.

        Returns:
            str: The provider ID string.
        """
        ...

    @property
    def max_concurrency(self) -> int:
        """
        Get the maximum number of concurrent requests allowed.

        Returns:
            int: The concurrency limit.
        """
        ...

    @property
    def retry_policy(self) -> RetryPolicy:
        """
        Get the retry policy associated with this provider.

        Returns:
            RetryPolicy: The retry policy configuration.
        """
        ...

    @property
    def is_usable(self) -> bool:
        """
        Check if the provider is currently available and functioning correctly.

        Returns:
            bool: True if usable, False otherwise.
        """
        ...

    async def wait_until_ready(self) -> None:
        """
        Wait until the provider is fully initialized and ready to process requests.

        This should be called before initiating generation to ensure connection
        setup or model loading is complete.
        """
        ...

    async def generate(self, request: GenerationRequest) -> GenerationOutput:
        """
        Generate content based on the provided request.

        Args:
            request (GenerationRequest): The request containing prompts and
                generation parameters.

        Returns:
            GenerationOutput: The generated content and associated metadata.
        """
        ...

    async def aclose(self) -> None:
        """
        Perform asynchronous cleanup of resources used by the provider.

        This includes closing network sessions, releasing file handles, or
        clearing memory.
        """
        ...
