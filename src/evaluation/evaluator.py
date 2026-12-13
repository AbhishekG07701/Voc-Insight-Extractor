# Imports
import asyncio
import logging
from collections.abc import Sequence
from datetime import datetime, timezone

from src.core.schemas import parse_generated_insight
from src.core.types import GenerationRequest
from src.evaluation.backends import PredictionBackend
from src.evaluation.metrics.aggregator import METRIC_DEFINITIONS, MetricAggregator
from src.evaluation.report_writer import ReportWriter
from src.evaluation.result_store import ResultStore
from src.evaluation.schemas import (
    EvaluationReport,
    EvaluationSample,
    PredictionOutcome,
    ProviderStats,
    RunStatus,
    SampleResult,
    SkippedSample,
)
from src.inference.engine import PROMPT_TOO_LONG

# Initialize module-level logger
logger = logging.getLogger(__name__)


class Evaluator:
    """
    Orchestrates the evaluation of a set of samples.

    The Evaluator manages the state of an evaluation run, identifies
    pending samples, processes backend-callbacks, and produces
    final reports.
    """

    def __init__(
        self,
        run_id: str,
        samples: Sequence[EvaluationSample],
        backend: PredictionBackend,
        backend_name: str,
        targets: dict[str, str],
        store: ResultStore,
        writer: ReportWriter,
        skipped: Sequence[SkippedSample] = (),
        aggregator: MetricAggregator | None = None,
        progress_interval: int = 10,
    ) -> None:
        """
        Initializes the Evaluator with necessary dependencies.

        Args:
            run_id (str): Unique identifier for this evaluation run.
            samples (Sequence[EvaluationSample]): Evaluation samples to process.
            backend (PredictionBackend): Prediction backend used to generate outputs.
            backend_name (str): Human-readable name of the backend.
            targets (dict[str, str]): Mapping of target identifiers to their descriptions.
            store (ResultStore): Result store for persisting sample results.
            writer (ReportWriter): Report writer for generating output artifacts.
            skipped (Sequence[SkippedSample]): List of skipped samples.
            aggregator (MetricAggregator | None): Optional metric aggregator.
            progress_interval (int): How often to log progress.
        """
        self._run_id = run_id
        self._samples = list(samples)
        self._samples_by_id = {s.sample_id: s for s in self._samples}
        self._backend = backend
        self._backend_name = backend_name
        self._targets = targets
        self._store = store
        self._writer = writer
        self._skipped = list(skipped)
        self._aggregator = aggregator or MetricAggregator()
        self._progress_interval = progress_interval
        self._lock = asyncio.Lock()
        self._existing: dict[str, SampleResult] = {}
        self._finished_count = 0
        self._current_recovery_round = 0
        self._started = datetime.now(timezone.utc)

    @staticmethod
    def next_recovery_round(existing: dict[str, SampleResult]) -> int:
        """
        Determines the next recovery round based on existing results.

        Args:
            existing (dict[str, SampleResult]): Mapping of sample ID to
                previously stored results.

        Returns:
            int: The next round number, or 0 if no results exist.
        """
        return max((r.recovery_round for r in existing.values()), default=-1) + 1

    def select_pending(
        self,
        existing: dict[str, SampleResult],
        failed_only: bool = False,
    ) -> list[EvaluationSample]:
        """
        Identifies samples that need to be processed.

        Excludes samples already marked successful. When `failed_only` is
        set, samples with no prior record are also excluded.

        Args:
            existing (dict[str, SampleResult]):Mapping of sample ID to previously stored results.
            failed_only (bool): If True, only returns samples that failed previously.

        Returns:
            list[EvaluationSample]: A list of samples ready for evaluation.
        """
        # Iterate samples and apply filtering rules to build the pending list.
        pending: list[EvaluationSample] = []
        for sample in self._samples:
            record = existing.get(sample.sample_id)

            # Skip samples that already succeeded.
            if record and record.status == "success":
                continue

            # In failed-only mode, skip samples with no prior record.
            if failed_only and record is None:
                continue

            pending.append(sample)
        return pending

    async def _handle_outcome(self, outcome: PredictionOutcome) -> None:
        """
        Callback to process backend predictions.

        Args:
            outcome (PredictionOutcome): The prediction outcome to process.
        """
        # Look up the sample and any prior result for this sample.
        sample = self._samples_by_id.get(outcome.sample_id)
        if sample is None:
            logger.error(
                "Received an outcome for an unknown sample; ignoring.",
                extra={"run_id": self._run_id, "sample_id": outcome.sample_id},
            )
            return
        round_no = self._current_recovery_round
        prior = self._existing.get(outcome.sample_id)

        # Ensure recovery rounds are stamped for backends that don't track them natively.
        new_attempts = [
            a.model_copy(update={"recovery_round": self._current_recovery_round}) for a in outcome.attempts
        ]
        attempts = (prior.attempts if prior else []) + new_attempts

        # Determine failure status and provider identity from the outcome.
        output = outcome.output
        failed = output is None or output.finish_reason == PROMPT_TOO_LONG
        provider_id = attempts[-1].provider_id if attempts else None
        completed_at = datetime.now(timezone.utc)

        # Build a failed result when output is missing or rejected.
        if failed:
            result = SampleResult(
                sample_id=sample.sample_id,
                status="failed",
                backend=self._backend_name,
                provider_id=provider_id,
                reference=sample.reference,
                error_kind=outcome.error_kind or "unknown",
                error_message=outcome.error_message,
                attempts=attempts,
                recovery_round=round_no,
                completed_at=completed_at,
            )

        # Build a success result with parsed prediction metadata.
        else:
            parsed = parse_generated_insight(output.text)
            result = SampleResult(
                sample_id=sample.sample_id,
                status="success",
                backend=self._backend_name,
                provider_id=output.backend_id,
                prediction=output.text,
                reference=sample.reference,
                json_valid=parsed.is_json,
                schema_valid=parsed.is_schema_valid,
                parse_error=parsed.error,
                attempts=attempts,
                recovery_round=round_no,
                latency_seconds=output.latency_seconds,
                finish_reason=output.finish_reason,
                completed_at=completed_at,
            )

        # Persist the result and emit progress logs under the lock.
        async with self._lock:
            await asyncio.to_thread(self._store.append, result)
            self._finished_count += 1
            if self._finished_count % self._progress_interval == 0:
                logger.info(
                    "Evaluation progress: %d sample(s) finished this pass.",
                    self._finished_count,
                    extra={"run_id": self._run_id},
                )

    def _provider_stats(self, results: Sequence[SampleResult]) -> dict[str, ProviderStats]:
        """
        Aggregate attempt statistics grouped by provider.

        Args:
            results (Sequence[SampleResult]): The sample results to
                inspect for provider attempts.

        Returns:
            dict[str, ProviderStats]: A dictionary of statistics keyed by ID.
        """
        stats: dict[str, ProviderStats] = {}
        for result in results:
            for attempt in result.attempts:
                entry = stats.setdefault(attempt.provider_id, ProviderStats())
                entry.attempts += 1

                # Classify the attempt outcome.
                if attempt.outcome == "success":
                    entry.successes += 1
                elif attempt.outcome == "retryable_error":
                    entry.retryable_errors += 1
                else:
                    entry.fatal_errors += 1

                # Track rate-limited attempts by HTTP status code.
                entry.rate_limited += attempt.status_code == 429
        return stats

    def build_report(self, recovery_round: int, interrupted: bool) -> EvaluationReport:
        """
        Construct an evaluation report from current stored results.

        Args:
            recovery_round (int): The recovery round number for this report.
            interrupted (bool): Whether the run was interrupted.

        Returns:
            EvaluationReport: A fully populated EvaluationReport instance.
        """
        current = [r for sid, r in self._store.snapshot().items() if sid in self._samples_by_id]
        metrics = self._aggregator.summarize(current, len(self._samples))

        # Determine run status based on interruption and metric counts.
        status: RunStatus = (
            "interrupted"
            if interrupted or metrics.pending
            else "completed_with_failures"
            if metrics.failed
            else "completed"
        )

        # Compute run duration and assemble the report.
        finished = datetime.now(timezone.utc)
        return EvaluationReport(
            run_id=self._run_id,
            backend=self._backend_name,
            targets=self._targets,
            status=status,
            recovery_round=recovery_round,
            started_at=self._started,
            finished_at=finished,
            duration_seconds=(finished - self._started).total_seconds(),
            metrics=metrics,
            retried_samples=sum(len(r.attempts) > 1 for r in current),
            provider_stats=self._provider_stats(current),
            failed_sample_ids=sorted(r.sample_id for r in current if r.status == "failed"),
            skipped_samples=self._skipped,
            artifacts={
                "results": str(self._store.path),
                "report": str(self._writer.report_path),
                "failed_samples": str(self._writer.failed_path),
                "config_snapshot": str(self._writer.config_path),
            },
            metric_definitions=METRIC_DEFINITIONS,
        )

    async def run(self, failed_only: bool = False) -> EvaluationReport:
        """
        Execute the evaluation pipeline and produce a report.

        Loads existing results, selects pending samples, dispatches them to
        the backend, and writes the final report. The report is written even
        when the run is interrupted.

        Args:
            failed_only (bool): When True, only retry samples that previously failed.

        Returns:
            EvaluationReport: The final EvaluationReport for this run.
        """
        # Load prior results and determine the recovery round.
        self._existing = self._store.load()
        round_no = self.next_recovery_round(self._existing)
        self._current_recovery_round = round_no

        # Select samples to process.
        pending = self.select_pending(self._existing, failed_only)
        logger.info(
            "Evaluation starting: %d pending of %d samples (recovery_round=%d).",
            len(pending),
            len(self._samples),
            round_no,
            extra={"run_id": self._run_id},
        )

        # Run predictions, tracking interruption via the finally block.
        interrupted = True
        try:
            if pending:
                await self._backend.predict(
                    [GenerationRequest(s.sample_id, s.text) for s in pending],
                    self._handle_outcome,
                )
            interrupted = False
        finally:
            # Write final report artifacts.
            self._store.compact()
            report = self.build_report(round_no, interrupted)
            self._writer.write_report(report)
            self._writer.write_failed_samples(
                [
                    r
                    for r in self._store.snapshot().values()
                    if r.status == "failed" and r.sample_id in self._samples_by_id
                ],
            )

            # Log the final run summary.
            logger.info(
                "Evaluation %s: completed=%d failed=%d pending=%d.",
                report.status,
                report.metrics.completed,
                report.metrics.failed,
                report.metrics.pending,
                extra={"run_id": self._run_id},
            )
        return report
