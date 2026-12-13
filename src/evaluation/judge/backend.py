# Imports
import logging
from collections.abc import Callable
from typing import Any

from src.config.evaluation import EvaluationConfig, NimProviderConfig
from src.core.exceptions import ConfigurationError
from src.core.prompts import ChatPromptBuilder
from src.evaluation.judge.prompts import JUDGE_SYSTEM_PROMPT, JUDGE_USER_INSTRUCTION
from src.evaluation.providers.nim import NimProvider
from src.evaluation.providers.rate_limiter import AsyncRateLimiter
from src.evaluation.providers.scheduler import ProviderScheduler
from src.services.environment import SecretResolver

# Initialize module-level logger
logger = logging.getLogger(__name__)


def build_judge_backend(
    config: EvaluationConfig,
    secrets: SecretResolver | None = None,
    client_factory: Callable[[NimProviderConfig], Any] | None = None,
) -> ProviderScheduler:
    """
    Build a provider scheduler for the evaluation judge.

    Resolves the judge's API keys, validates that no duplicate keys are
    configured, constructs optional shared and per-key rate limiters, builds
    individual NimProvider instances, and wraps them in a ProviderScheduler.

    Args:
        config (EvaluationConfig): Evaluation configuration containing the judge provider settings.
        secrets (SecretResolver | None): Resolver used to obtain the judge API key. If omitted,
            a default `SecretResolver` is created.
        client_factory (Callable[[NimProviderConfig], Any] | None): Factory used to create an
            HTTP client for the judge provider.

    Returns:
        ProviderScheduler: A scheduler wrapping the configured judge providers.

    Raises:
        ConfigurationError: If two configured API key environment variables
            resolve to the same API key value, since duplicates would be
            treated as separate quotas.
    """
    # Resolve the judge configuration from the evaluation config.
    judge = config.require_judge()
    names = judge.api_key_env_var_names

    # Resolve all API key environment variable names to their secret values.
    resolved = (secrets or SecretResolver()).require_all(names)
    keys = [resolved[name] for name in names]

    # Reject duplicate API key values because each key is treated as a eparate quota
    # Two variables holding one secret would be scheduled as two quotas.
    if len(set(keys)) != len(keys):
        raise ConfigurationError(
            f"Two of {names} hold the same API key; duplicates would be treated as separate quotas."
        )

    # Create an optional shared rate limiter when a shared request limit is configured
    # Otherwise each key gets an independent quota.
    shared = (
        AsyncRateLimiter(judge.shared_requests_per_minute, 1)
        if judge.shared_requests_per_minute is not None
        else None
    )

    # Warn when multiple keys are configured without a shared limit, since
    # they are assumed to have independent quotas.
    if len(keys) > 1 and shared is None:
        logger.warning(
            "%d API keys configured without shared_requests_per_minute: keys are assumed to have "
            "independent quotas. Set it if they belong to one account.",
            len(keys),
            extra={"provider_id": judge.provider_id},
        )

    # Build the shared prompt builder used by all judge providers.
    prompts = ChatPromptBuilder(JUDGE_SYSTEM_PROMPT, JUDGE_USER_INSTRUCTION)

    # Fall back to the evaluation config's retry policy.
    retry = judge.retry or config.retry

    # Construct one NimProvider per resolved API key.
    providers = [
        NimProvider(
            judge,
            key,
            retry,
            prompt_builder=prompts,
            http_client=client_factory(judge) if client_factory else None,
            limiter=AsyncRateLimiter(judge.requests_per_minute, judge.burst, parent=shared),
            provider_id=judge.provider_id if len(keys) == 1 else f"{judge.provider_id}#{slot}",
        )
        for slot, key in enumerate(keys, start=1)
    ]

    # Log the final judge configuration for operational visibility.
    logger.info(
        "Configured judge '%s' (model=%s, keys=%d, %g rpm per key, shared=%s rpm, %d concurrent per key).",
        judge.provider_id,
        judge.model,
        len(keys),
        judge.requests_per_minute,
        judge.shared_requests_per_minute,
        judge.max_concurrent_requests,
    )

    return ProviderScheduler(providers)
