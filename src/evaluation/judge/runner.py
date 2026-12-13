# Imports
import asyncio
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.config.evaluation import NimProviderConfig
from src.core.exceptions import EvaluationError
from src.core.schemas import GeneratedInsight, parse_generated_insight
from src.core.types import GenerationRequest
from src.evaluation.backends import PredictionBackend
from src.evaluation.judge.aggregator import JUDGE_METRIC_DEFINITIONS, summarize_judgments
from src.evaluation.judge.prompts import build_judge_payload
from src.evaluation.judge.schemas import JudgeReport, SampleJudgment, parse_verdict
from src.evaluation.metrics.field_metrics import FieldMetricsCalculator
from src.evaluation.result_store import JudgmentStore
from src.evaluation.schemas import EvaluationSample, PredictionOutcome, RunStatus, SampleResult
from src.services.io import FileSystemService

# Initialize module-level logger
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _JudgeInput:
    """
    Immutable bundle of input data needed to judge a single sample.

    Attributes:
        sample (EvaluationSample): Sample being evaluated.
        prediction (str): Raw prediction passed to the judge.
        core_exact (bool): Whether the prediction's core fields exactly match
            the reference.
    """

    sample: EvaluationSample
    prediction: str
    core_exact: bool


class JudgeRunner:
    """
    Drives the end-to-end judging process for a run.

    Loads existing judgments, selects pending samples, dispatches generation
    requests to a backend, handles outcomes, and produces a final report.
    """

    def __init__(
        self,
        run_id: str,
        samples: Sequence[EvaluationSample],
        results: Mapping[str, SampleResult],
        backend: PredictionBackend,
        judge: NimProviderConfig,
        store: JudgmentStore,
        report_path: Path,
        progress_interval: int = 10,
    ) -> None:
        """
        Initialize a judging run and its resumable state.

        Args:
            run_id (str): Identifier of the evaluation run.
            samples (Sequence[EvaluationSample]): Samples available for judging.
            results (Mapping[str, SampleResult]): Prediction results.
            backend (PredictionBackend): Backend used to request judgments.
            judge (NimProviderConfig): Judge provider and model configuration.
            store (JudgmentStore): Persistent store for sample judgments.
            report_path (Path): Destination for the JSON judging report.
            progress_interval (int): Interval at which evaluation progress is logged.
        """
        self._run_id = run_id
        self._inputs = self._build_inputs(samples, results)
        self._backend = backend
        self._judge = judge
        self._store = store
        self._report_path = report_path
        self._progress_interval = progress_interval
        self._lock = asyncio.Lock()
        self._existing: dict[str, SampleJudgment] = {}
        self._finished_count = 0
        self._started = datetime.now(timezone.utc)

    @staticmethod
    def _build_inputs(
        samples: Sequence[EvaluationSample],
        results: Mapping[str, SampleResult],
    ) -> dict[str, _JudgeInput]:
        """
        Build judge inputs from successful, schema-valid predictions.

        Args:
            samples (Sequence[EvaluationSample]): Samples to consider for judging.
            results (Mapping[str, SampleResult]): Prediction results.

        Returns:
            dict[str, _JudgeInput]: Judge inputs keyed by sample identifier.
            Samples without a successful prediction or parsed insight are omitted.
        """
        inputs: dict[str, _JudgeInput] = {}

        # Retain only successful predictions whose generated insight can be parsed.
        for sample in samples:
            result = results.get(sample.sample_id)
            if result is None or result.status != "success" or result.prediction is None:
                continue

            parsed = parse_generated_insight(result.prediction)
            if parsed.insight is None:
                continue

            # Compare the parsed prediction with the validated reference insight.
            reference = GeneratedInsight.model_validate_json(sample.reference)
            core_exact = FieldMetricsCalculator.compare(parsed.insight, reference).core_exact
            inputs[sample.sample_id] = _JudgeInput(sample, result.prediction, core_exact)

        return inputs

    def _check_judge_identity(self) -> None:
        """
        Ensure stored judgments were produced by the configured judge model.

        Raises:
            EvaluationError: If the store contains judgments from a different
                judge model.
        """
        # Mixing judge models would make resumed results incomparable.
        foreign = {
            judgment.judge_model
            for judgment in self._existing.values()
            if judgment.judge_model != self._judge.model
        }
        if foreign:
            raise EvaluationError(
                f"'{self._store.path}' holds judgments from {sorted(foreign)}, "
                f"but the configured judge model is '{self._judge.model}'. "
                "Use a new judge provider_id (or delete the file)."
            )

    def _select_pending(self) -> list[_JudgeInput]:
        """
        Select inputs that are new or whose previous judgment was unsuccessful.

        Returns:
            list[_JudgeInput]: Inputs requiring a judgment in this pass.
        """
        # Successful stored judgments are reused; all others are retried.
        return [
            item
            for sample_id, item in self._inputs.items()
            if sample_id not in self._existing or self._existing[sample_id].status != "success"
        ]

    async def _handle_outcome(self, outcome: PredictionOutcome) -> None:
        """
        Persist one prediction outcome and update progress accounting.

        Outcomes for unknown samples are logged and ignored. Raw output is
        retained only when output exists but cannot be parsed into a verdict.

        Args:
            outcome (PredictionOutcome): Backend outcome to convert into a stored
                sample judgment.
        """
        # Ignore outcomes that do not belong to the eligible input set.
        item = self._inputs.get(outcome.sample_id)
        if item is None:
            logger.error(
                "Received an outcome for an unknown sample; ignoring.",
                extra={"run_id": self._run_id, "sample_id": outcome.sample_id},
            )
            return

        prior = self._existing.get(outcome.sample_id)
        output = outcome.output

        # Missing output and invalid verdicts produce distinct failure details.
        verdict, parse_error = (None, None) if output is None else parse_verdict(output.text)
        error_kind: str | None = None
        error_message: str | None = None
        if output is None:
            error_kind, error_message = (
                outcome.error_kind or "unknown",
                outcome.error_message,
            )
        elif verdict is None:
            error_kind, error_message = "invalid_verdict", parse_error

        # Preserve earlier attempts while recording the latest outcome.
        judgment = SampleJudgment(
            sample_id=item.sample.sample_id,
            status="success" if verdict is not None else "failed",
            judge_id=self._judge.provider_id,
            judge_model=self._judge.model,
            core_exact=item.core_exact,
            verdict=verdict,
            raw_output=(output.text if output is not None and verdict is None else None),
            error_kind=error_kind,
            error_message=error_message,
            attempts=(prior.attempts if prior else []) + outcome.attempts,
            latency_seconds=(output.latency_seconds if output is not None else None),
            completed_at=datetime.now(timezone.utc),
        )

        # Serialize storage updates and progress accounting across callbacks.
        async with self._lock:
            await asyncio.to_thread(self._store.append, judgment)
            self._finished_count += 1
            if self._finished_count % self._progress_interval == 0:
                logger.info(
                    "Judging progress: %d sample(s) finished this pass.",
                    self._finished_count,
                    extra={"run_id": self._run_id},
                )

    def _build_report(self, interrupted: bool) -> JudgeReport:
        """
        Build a report from stored judgments for the current input set.

        Args:
            interrupted (bool): Whether judging ended before completing normally.

        Returns:
            JudgeReport: Report containing current metrics, failures, artifact
            paths, and the run status.
        """
        # Ignore unrelated judgments that may share the same persistent store.
        current = [
            judgment for sample_id, judgment in self._store.snapshot().items() if sample_id in self._inputs
        ]
        metrics = summarize_judgments(current, len(self._inputs))

        # Pending work takes precedence over failures when deriving run status.
        status: RunStatus = (
            "interrupted"
            if interrupted or metrics.pending
            else "completed_with_failures"
            if metrics.failed
            else "completed"
        )

        return JudgeReport(
            run_id=self._run_id,
            judge_id=self._judge.provider_id,
            judge_model=self._judge.model,
            status=status,
            started_at=self._started,
            finished_at=datetime.now(timezone.utc),
            metrics=metrics,
            failed_sample_ids=sorted(
                judgment.sample_id for judgment in current if judgment.status == "failed"
            ),
            artifacts={
                "judgments": str(self._store.path),
                "report": str(self._report_path),
            },
            metric_definitions=JUDGE_METRIC_DEFINITIONS,
        )

    async def run(self) -> JudgeReport:
        """
        Run pending judgments and write a report for the current run.

        Existing judgments are loaded to support resumption. Storage is
        compacted and a report is written even when judging is interrupted or
        the backend raises an exception.

        Returns:
            JudgeReport: The report written to the configured report path.

        Raises:
            EvaluationError: If there are no eligible inputs or the store
                contains judgments from a different judge model.
        """
        if not self._inputs:
            raise EvaluationError("No schema-valid predictions to judge in this run.")

        # Load prior results before selecting work so successful judgments resume.
        self._existing = self._store.load()
        self._check_judge_identity()
        pending = self._select_pending()
        logger.info(
            "Judging starting: %d pending of %d eligible samples (judge=%s).",
            len(pending),
            len(self._inputs),
            self._judge.model,
            extra={"run_id": self._run_id},
        )

        interrupted = True
        try:
            # Submit all pending requests through the existing prediction backend.
            if pending:
                await self._backend.predict(
                    [
                        GenerationRequest(
                            item.sample.sample_id,
                            build_judge_payload(
                                item.sample.text,
                                item.sample.reference,
                                item.prediction,
                            ),
                        )
                        for item in pending
                    ],
                    self._handle_outcome,
                )
            interrupted = False
        finally:
            # Always compact and report, so a resume starts from a clean file.
            self._store.compact()
            report = self._build_report(interrupted)
            FileSystemService.write_json(self._report_path, report.model_dump(mode="json"))
            logger.info(
                "Judging %s: judged=%d failed=%d pending=%d.",
                report.status,
                report.metrics.judged,
                report.metrics.failed,
                report.metrics.pending,
                extra={"run_id": self._run_id},
            )

        return report
