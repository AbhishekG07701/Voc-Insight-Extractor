# Imports
import math
import random
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from src.config.evaluation import RetryConfig
from src.core.constants import MAX_BACKOFF_EXPONENT
from src.core.exceptions import ProviderError


def parse_retry_after(value: str | None, now: datetime | None = None) -> float | None:
    """
    Parse an HTTP `Retry-After` header value into a non-negative delay in seconds.

    The header may contain either a non-negative integer number of seconds or an
    HTTP-date timestamp. Invalid, negative, NaN, or infinite values yield `None`.

    Args:
        value (str | None): Raw `Retry-After` header value. `None` or whitespace-only returns `None`.
        now (datetime | None): Reference time for HTTP-date calculation. Defaults to current UTC time.

    Returns:
        float | None: Delay in seconds as a non-negative float, or `None` if the value is absent,
            unparsable, negative, NaN, or infinite.
    """
    # Absent or blank values indicate no retry-after directive.
    if value is None or not value.strip():
        return None

    text = value.strip()

    # Attempt to parse as a simple numeric count of seconds
    try:
        seconds = float(text)
    except ValueError:
        # Fallback to parsing as an HTTP-date string
        try:
            when = parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return None

        # Ensure the datetime is timezone-aware for comparison
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)

        # Calculate the delta between the target date and reference
        seconds = (when - (now or datetime.now(timezone.utc))).total_seconds()

    # Validate against non-finite results
    if math.isnan(seconds) or math.isinf(seconds):
        return None

    return max(0.0, seconds)


class RetryPolicy:
    """
    Manages retry delays using exponential backoff with jitter.

    Combines a configurable exponential backoff schedule with optional
    server-provided retry hints, ensuring that the effective delay never
    exceeds the configured maximum.
    """

    def __init__(self, config: RetryConfig, rng: random.Random | None = None) -> None:
        """
        Initializes the policy with its configuration and randomness source.

        Args:
            config (RetryConfig): Retry configuration containing rate limits.
            rng (random.Random | None): Random number generator used for jitter.
        """
        self._config = config
        self._rng = rng or random.Random()

    @property
    def max_attempts(self) -> int:
        """
        Returns the maximum number of attempts permitted by the configuration.
        """
        return self._config.max_attempts

    @property
    def retry_status_codes(self) -> frozenset[int]:
        """
        The set of HTTP status codes that should trigger a retry.
        """
        return self._config.retry_status_codes

    def backoff_seconds(self, consecutive_failures: int) -> float:
        """
        Calculates the exponential backoff delay with jitter.

        The base delay doubles for each consecutive failure, capped at the
        configured maximum. Jitter is applied by selecting a random value in
        the upper half of the computed step interval.

        Args:
            consecutive_failures (int): Number of consecutive failures observed so far.

        Returns:
            float: The backoff delay in seconds.
        """
        # Calculate the base step size based on exponential growth
        exponent = min(max(0, consecutive_failures - 1), MAX_BACKOFF_EXPONENT)
        step = min(self._config.max_delay_seconds, self._config.base_delay_seconds * (2**exponent))
        # Apply jitter: return a value between [step/2, step]
        return step / 2 + self._rng.uniform(0, step / 2)

    def penalty_seconds(self, error: ProviderError, consecutive_failures: int) -> float:
        """
        Calculates the effective retry delay for a provider error.

        Returns the maximum of the calculated local backoff and
        the server-provided retry-after duration.

        Args:
            error (ProviderError): The provider error that may carry a retry hint.
            consecutive_failures (int): The number of failed attempts so far.

        Returns:
            float: The effective delay in seconds before the next retry.
        """
        backoff = self.backoff_seconds(consecutive_failures)
        if error.retry_after_seconds is None:
            return backoff

        # Clamp the server hint to the configured maximum limit
        server_hint = min(max(error.retry_after_seconds, 0.0), self._config.max_retry_after_seconds)

        return max(server_hint, backoff)
