# Imports
import asyncio
import logging
import time
from collections.abc import Sequence
from typing import Protocol

from src.core.constants import LOCAL_BACKEND_ID
from src.core.types import GenerationOutput, GenerationRequest
from src.evaluation.providers.scheduler import OutcomeCallback
from src.evaluation.schemas import AttemptRecord, PredictionOutcome
from src.inference.engine import PROMPT_TOO_LONG, LocalGenerationEngine

# Initialize module-level logger
logger = logging.getLogger(__name__)


class PredictionBackend(Protocol):
    """
    Protocol defining the interface for prediction backends.

    A prediction backend accepts a batch of generation requests, invokes
    the underlying model or service, and reports outcomes asynchronously
    via a callback.
    """

    async def predict(
        self,
        requests: Sequence[GenerationRequest],
        on_outcome: OutcomeCallback,
    ) -> None:
        """
        Generate predictions for the given requests.

        Args:
            requests (Sequence[GenerationRequest]): Requests to process.
            on_outcome (OutcomeCallback): Callback invoked for each
                completed request with its outcome.
        """
        ...

    async def aclose(self) -> None:
        """
        Release any resources held by the backend.
        """
        ...


class LocalPredictionBackend:
    """
    Prediction backend backed by a local generation engine.

    Processes requests in batches, sorting them by descending prompt
    length to improve batching efficiency. Failures are reported per
    request through the outcome callback.
    """

    def __init__(
        self,
        engine: LocalGenerationEngine,
        batch_size: int,
        backend_id: str = LOCAL_BACKEND_ID,
    ) -> None:
        """
        Initialize the local prediction backend.

        Args:
            engine (LocalGenerationEngine): Engine used to run generation.
            batch_size (int): Number of requests to process per batch.
            backend_id (str): Identifier recorded in attempt metadata.
        """
        self._engine = engine
        self._batch_size = batch_size
        self._backend_id = backend_id

    def _build_outcome(
        self,
        sample_id: str,
        elapsed_seconds: float,
        *,
        output: GenerationOutput | None = None,
        error_kind: str | None = None,
        error_message: str | None = None,
    ) -> PredictionOutcome:
        """
        Builds a prediction outcome containing its single generation attempt.

        The attempt is recorded as successful when `output` is provided and
        as a fatal error otherwise.

        Args:
            sample_id (str): Identifier of the sample being predicted.
            elapsed_seconds (float): Elapsed time for the generation attempt.
            output (GenerationOutput | None): Generated output, or `None`
                when generation failed.
            error_kind (str | None): Category of the generation error, if any.
            error_message (str | None): Error details associated with a failed
                generation.

        Returns:
            PredictionOutcome: Outcome containing the generated output, if any,
            and a single attempt record.
        """
        # Record the sole generation attempt and its success or failure status.
        attempt = AttemptRecord(
            attempt=1,
            provider_id=self._backend_id,
            outcome="success" if output is not None else "fatal_error",
            error_kind=error_kind,
            elapsed_seconds=elapsed_seconds,
        )

        # Assemble the prediction outcome with the single recorded attempt.
        return PredictionOutcome(
            sample_id,
            output,
            [attempt],
            error_kind,
            error_message,
        )

    async def predict(
        self,
        requests: Sequence[GenerationRequest],
        on_outcome: OutcomeCallback,
    ) -> None:
        """
        Generate predictions for the given requests.

        Requests are sorted by descending prompt length and processed in
        batches. Each request produces exactly one outcome callback,
        whether it succeeds, is rejected for length, or fails.

        Args:
            requests (Sequence[GenerationRequest]): Requests to process.
            on_outcome (OutcomeCallback): Callback invoked for each
                completed request with its outcome.
        """
        # Process longer inputs first, then divide them into fixed-size batches.
        ordered = sorted(requests, key=lambda r: len(r.email_text), reverse=True)
        for start in range(0, len(ordered), self._batch_size):
            chunk = ordered[start : start + self._batch_size]
            started = time.perf_counter()

            # Run synchronous engine generation outside the event-loop thread.
            try:
                outputs = await asyncio.to_thread(self._engine.generate, chunk)
            except Exception as exc:
                kind = type(exc).__name__
                logger.exception(
                    "Local generation failed.",
                    extra={"provider_id": self._backend_id, "error_kind": kind},
                )
                elapsed = time.perf_counter() - started

                # Report the batch failure separately for every affected request.
                for request in chunk:
                    await on_outcome(
                        self._build_outcome(
                            request.sample_id,
                            elapsed,
                            error_kind=kind,
                            error_message=f"Local generation failed: {exc}",
                        )
                    )
                continue

            # Convert each engine output into an outcome and its attempt record.
            for output in outputs:
                if output.finish_reason == PROMPT_TOO_LONG:
                    outcome = self._build_outcome(
                        output.sample_id,
                        output.latency_seconds,
                        error_kind=PROMPT_TOO_LONG,
                        error_message="Prompt leaves no room for generation within max_sequence_length.",
                    )
                else:
                    outcome = self._build_outcome(output.sample_id, output.latency_seconds, output=output)
                await on_outcome(outcome)

    async def aclose(self) -> None:
        """
        Close the backend without performing additional cleanup.
        """
        pass
