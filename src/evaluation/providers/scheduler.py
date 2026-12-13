# Imports
import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

from src.core.exceptions import EvaluationError, ProviderError
from src.core.types import GenerationRequest
from src.evaluation.providers.base import InferenceProvider
from src.evaluation.schemas import AttemptRecord, PredictionOutcome

# Initialize module-level logger
logger = logging.getLogger(__name__)

# Type alias for a callback that handles a prediction outcome.
OutcomeCallback = Callable[[PredictionOutcome], Awaitable[None]]

# Maximum number of times a request can be deferred to another provider.
MAX_DEFERRALS = 3


@dataclass(slots=True)
class _WorkItem:
    """
    Internal representation of an individual prediction request within the scheduler.

    Attributes:
        request (GenerationRequest): The request data to be processed.
        attempts (list[AttemptRecord]): History of attempts made for this request.
        budget_used (int): Number of retry attempts consumed for this request.
        avoid_provider (str | None): The ID of a provider to skip for next retry.
        deferrals (int): Count of times this item has been deferred.
    """

    request: GenerationRequest
    attempts: list[AttemptRecord] = field(default_factory=list)
    budget_used: int = 0
    avoid_provider: str | None = None
    deferrals: int = 0


@dataclass(slots=True)
class _RunContext:
    """
    Runtime context shared by all worker tasks during a `predict` invocation.

    Attributes:
        queue (asyncio.Queue): The queue containing work items to be processed.
        on_outcome (OutcomeCallback): Callback triggered upon completion or failure.
    """

    queue: asyncio.Queue[_WorkItem]
    on_outcome: OutcomeCallback


class ProviderScheduler:
    """
    Orchestrates execution of predictions across multiple inference providers.

    The scheduler manages a pool of workers that consume requests from a shared
    queue, handles logic for provider-specific failures, and manages exponential retries.
    """

    def __init__(
        self,
        providers: list[InferenceProvider],
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        """
        Initialize the scheduler with providers and optional clock.

        Args:
            providers (list[InferenceProvider]): list of available inference providers.
            recovery_round (int): The current scheduling round/version.
            clock (Callable[[], float]): Function used to obtain timestamps.
        """
        if not providers:
            raise EvaluationError("ProviderScheduler needs at least one provider.")
        self._providers = list(providers)
        self._clock = clock

    @property
    def providers(self) -> list[InferenceProvider]:
        """
        Return a list of the providers managed by this scheduler.
        """
        return self._providers

    async def aclose(self) -> None:
        """
        Gracefully closes all managed providers.
        """
        # Close all providers concurrently and capture potential exceptions.
        results = await asyncio.gather(
            *(provider.aclose() for provider in self._providers),
            return_exceptions=True,
        )

        for provider, result in zip(self._providers, results, strict=True):
            if isinstance(result, BaseException):
                logger.error(
                    "Failed to close provider.",
                    exc_info=result,
                    extra={"provider_id": provider.provider_id},
                )

    async def predict(
        self,
        requests: Sequence[GenerationRequest],
        on_outcome: OutcomeCallback,
    ) -> None:
        """
        Submits a batch of requests for prediction.

        This method initializes the work context, spawns worker tasks, and
        waits until all requests are processed or failed.

        Args:
            requests (Sequence[GenerationRequest]): List of Generation requests to process.
            on_outcome (OutcomeCallback): Callback to handle results for each request.
        """
        if not requests:
            return

        # Initialize the shared context for this batch.
        ctx = _RunContext(asyncio.Queue(), on_outcome)
        for request in requests:
            ctx.queue.put_nowait(_WorkItem(request))

        # Spawn workers based on each provider's concurrency limits.
        workers: list[asyncio.Task] = [
            asyncio.create_task(self._worker(provider, ctx), name=f"{provider.provider_id}-{slot}")
            for provider in self._providers
            for slot in range(provider.max_concurrency)
        ]

        # Monitor the queue until it is empty.
        join_task = asyncio.create_task(ctx.queue.join(), name="queue-join")
        live: set[asyncio.Task] = set(workers)

        try:
            # Wait until the queue is joined or a worker terminates unexpectedly.
            while not join_task.done():
                done, _ = await asyncio.wait({join_task, *live}, return_when=asyncio.FIRST_COMPLETED)

                # Remove completed workers from the live set and propagate failures.
                for task in done - {join_task}:
                    live.discard(task)
                    if not task.cancelled() and (error := task.exception()) is not None:
                        raise error

                # If the queue is not done and no workers remain, work is stranded.
                if not live and not ctx.queue.empty():
                    raise EvaluationError(
                        f"All provider workers stopped with {ctx.queue.qsize()} sample(s) unfinished."
                    )
        finally:
            # Cancel all tasks regardless of how the try block exits.
            for task in (join_task, *workers):
                task.cancel()

            # Await cancellation without propagating cancellation exceptions.
            await asyncio.gather(join_task, *workers, return_exceptions=True)

    async def _worker(self, provider: InferenceProvider, ctx: _RunContext) -> None:
        """
        Main loop that processes items from the queue.

        Workers pull items from the shared queue, wait for the provider to be ready,
        then delegate to `_handle`. The provider's `wait_until_ready` is called before
        taking work to avoid blocking the queue on a cooling-down provider.

        Args:
            provider (InferenceProvider): The provider assigned to this worker.
            ctx (_RunContext): The shared execution context.
        """
        while provider.is_usable:
            await provider.wait_until_ready()  # Wait for the provider to be ready.
            item = await ctx.queue.get()  # Fetch the next item from the queue.
            try:
                await self._handle(provider, item, ctx)
            finally:
                ctx.queue.task_done()

    def _has_other_usable(self, provider: InferenceProvider) -> bool:
        """
        Check if any provider other than the given one is currently usable.

        Args:
            provider (InferenceProvider): Provider to exclude from the check.

        Returns:
            bool: True if at least one other provider is usable.
        """
        return any(p is not provider and p.is_usable for p in self._providers)

    async def _handle(self, provider: InferenceProvider, item: _WorkItem, ctx: _RunContext) -> None:
        """
        Process one work item with the given provider.

        Handles provider usability checks, deferrals, generation, success
        recording, and error routing.

        Args:
            provider (InferenceProvider): The provider being used.
            item (_WorkItem): Work item to process.
            ctx (_RunContext): Shared runtime context.
        """
        # If the provider became disabled while waiting, requeue the item.
        if not provider.is_usable:
            await self._requeue_or_fail(item, None, ctx)
            return

        # Logic for deferring a request if the current provider is being avoided.
        if (
            item.avoid_provider == provider.provider_id
            and item.deferrals < MAX_DEFERRALS
            and self._has_other_usable(provider)
        ):
            item.deferrals += 1
            ctx.queue.put_nowait(item)
            await asyncio.sleep(0)
            return

        started = self._clock()
        try:
            output = await provider.generate(item.request)

        except ProviderError as error:
            await self._on_failure(provider, item, error, self._clock() - started, ctx)

        except Exception as exc:
            logger.exception(
                "Unexpected provider exception.",
                extra={
                    "provider_id": provider.provider_id,
                    "sample_id": item.request.sample_id,
                },
            )
            wrapped = ProviderError(f"Unexpected {type(exc).__name__}", kind="unexpected")
            await self._on_failure(provider, item, wrapped, self._clock() - started, ctx)

        else:
            # Handle successful generation.
            item.attempts.append(
                AttemptRecord(
                    attempt=len(item.attempts) + 1,
                    provider_id=provider.provider_id,
                    outcome="success",
                    elapsed_seconds=self._clock() - started,
                )
            )
            logger.debug(
                "Sample completed.",
                extra={
                    "provider_id": provider.provider_id,
                    "sample_id": item.request.sample_id,
                    "attempt": len(item.attempts),
                    "terminal_status": "success",
                },
            )
            await ctx.on_outcome(PredictionOutcome(item.request.sample_id, output, item.attempts))

    async def _on_failure(
        self,
        provider: InferenceProvider,
        item: _WorkItem,
        error: ProviderError,
        elapsed: float,
        ctx: _RunContext,
    ) -> None:
        """
        Record a failed attempt and decide whether to retry or fail terminally.

        Args:
            provider (InferenceProvider): Provider that produced the error.
            item (_WorkItem): Work item being processed.
            error (ProviderError): Provider error describing the failure.
            elapsed (float): Seconds spent on the failed attempt.
            ctx (_RunContext): Shared run context for queue and outcome callback.
        """
        item.attempts.append(
            AttemptRecord(
                attempt=len(item.attempts) + 1,
                provider_id=provider.provider_id,
                outcome="retryable_error" if error.retryable else "fatal_error",
                status_code=error.status_code,
                error_kind=error.kind,
                elapsed_seconds=elapsed,
                retry_after_seconds=error.retry_after_seconds,
            )
        )

        # If the provider itself is disabled, don't spend the sample budget.
        if error.disables_provider:
            await self._requeue_or_fail(item, error, ctx)
            return

        # If the error is retryable, check budget.
        if error.retryable:
            item.budget_used += 1
            if item.budget_used < provider.retry_policy.max_attempts:
                item.avoid_provider = provider.provider_id
                await self._requeue_or_fail(item, error, ctx)
                return
            await self._fail(
                item,
                error.kind,
                f"Retry budget exhausted after {item.budget_used} attempt(s); last error: {error}",
                ctx,
            )
            return

        # Non-retryable error.
        await self._fail(item, error.kind, str(error), ctx)

    async def _requeue_or_fail(self, item: _WorkItem, error: ProviderError | None, ctx: _RunContext) -> None:
        """
        Requeue the item if any provider is usable otherwise fail all remaining work items.

        Args:
            item (_WorkItem): Work item to requeue or fail.
            error (ProviderError | None): Error that triggered the failure, if any.
            ctx (_RunContext): Shared run context for queue and outcome callback.
        """
        # If any provider remains usable, return this item to the queue.
        if any(p.is_usable for p in self._providers):
            ctx.queue.put_nowait(item)
            return

        # No provider can serve work: fail this item and drain the queue.
        reason = (
            f"No usable provider remains; last error: {error}" if error else "No usable provider remains."
        )
        await self._fail(item, error.kind if error else "no_usable_provider", reason, ctx)

        # Drain the rest of the queue.
        while True:
            try:
                pending = ctx.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            await self._fail(pending, "no_usable_provider", reason, ctx)
            ctx.queue.task_done()

    async def _fail(self, item: _WorkItem, kind: str, message: str, ctx: _RunContext) -> None:
        """
        Logs a terminal failure and triggers the outcome callback.

        Args:
            item (_WorkItem): Work item that failed terminally.
            kind (str): Error kind string for the outcome record.
            message (str): Human-readable failure message.
            ctx (_RunContext): Shared run context for the outcome callback.
        """
        logger.error(
            "Sample failed terminally.",
            extra={
                "sample_id": item.request.sample_id,
                "attempt": len(item.attempts),
                "error_kind": kind,
                "terminal_status": "failed",
            },
        )
        await ctx.on_outcome(PredictionOutcome(item.request.sample_id, None, item.attempts, kind, message))
