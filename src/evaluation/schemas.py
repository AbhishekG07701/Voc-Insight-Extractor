# Imports
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from src.core.types import GenerationOutput

# Status values for individual evaluation samples.
SampleStatus = Literal["success", "failed"]

# Outcome values for individual provider attempts.
AttemptOutcome = Literal[
    "success",
    "retryable_error",
    "fatal_error",
]

# Status values for an overall evaluation run.
RunStatus = Literal[
    "completed",
    "completed_with_failures",
    "interrupted",
]


@dataclass(frozen=True, slots=True)
class EvaluationSample:
    """
    Represents a single evaluation input with its reference annotation.

    Attributes:
        sample_id (str): Unique identifier for the sample.
        text (str): The input text to be evaluated.
        reference (str): The ground truth reference text.
    """

    sample_id: str
    text: str
    reference: str


class SkippedSample(BaseModel):
    """
    Represents a sample that was skipped during data loading.

    Attributes:
        sample_id (str): Unique identifier for the skipped sample.
        reason: The reason why the sample was skipped.
    """

    sample_id: str
    reason: str


class AttemptRecord(BaseModel):
    """
    Metadata for a single provider generation attempt.

    Attributes:
        attempt (int): The sequence number of this specific attempt.
        provider_id (str): The ID of the provider used for this attempt.
        outcome (AttemptOutcome): The result of the attempt.
        status_code (int | None): HTTP status code received, if applicable.
        error_kind (str | None): The specific type of error encountered.
        elapsed_seconds (float): Time taken for the attempt.
        retry_after_seconds (float | None): Server-requested retry delay when provided.
        recovery_round (int): Recovery round in which this attempt occurred.
    """

    attempt: int
    provider_id: str
    outcome: AttemptOutcome
    status_code: int | None = None
    error_kind: str | None = None
    elapsed_seconds: float
    retry_after_seconds: float | None = None
    recovery_round: int = 0


@dataclass(slots=True)
class PredictionOutcome:
    """
    Raw outcome returned by a prediction backend for one sample.

    Attributes:
        sample_id (str): Unique identifier of the sample this outcome belongs to.
        output (GenerationOutput | None): Generated output, or None when generation failed.
        attempts (list[AttemptRecord]): List of attempt records associated with this outcome.
        error_kind (str | None): Error type if the prediction failed.
        error_message (str | None): Detailed error message if applicable.
    """

    sample_id: str
    output: GenerationOutput | None
    attempts: list[AttemptRecord] = field(default_factory=list)
    error_kind: str | None = None
    error_message: str | None = None


class SampleRecord(BaseModel):
    """
    Base record representing a single evaluation sample.

    Attributes:
        sample_id (str): Unique identifier for the sample.
    """

    sample_id: str


class SampleResult(SampleRecord):
    """
    Result of evaluating a single sample.

    Extends `SampleRecord` with prediction output, validation outcomes,
    error details, and execution metadata for one evaluation attempt.

    Attributes:
        sample_id (str): Unique identifier for the evaluation sample.
        status (SampleStatus): Final status of the sample evaluation.
        backend (str): Backend used to produce the prediction.
        provider_id (str | None): Identifier of the provider used, if any.
        prediction (str | None): Model-generated prediction, if available.
        reference (str): Ground-truth reference value.
        json_valid (bool | None): Whether the prediction is valid JSON.
        schema_valid (bool | None): Whether the prediction passed the schema validation.
        parse_error (str | None): Error message if parsing failed.
        error_kind (str | None): Category of error encountered, if any.
        error_message (str | None): Detailed error message, if any.
        attempts (list[AttemptRecord]): Recorded attempts for this sample.
        recovery_round (int): Zero-based index of the recovery round.
        latency_seconds (float | None): Time taken to complete the sample, in seconds.
        finish_reason (str | None): Reason the model finished generating.
        completed_at (datetime): Timestamp when evaluation completed.
    """

    status: SampleStatus
    backend: str
    provider_id: str | None = None
    prediction: str | None = None
    reference: str
    json_valid: bool | None = None
    schema_valid: bool | None = None
    parse_error: str | None = None
    error_kind: str | None = None
    error_message: str | None = None
    attempts: list[AttemptRecord] = Field(default_factory=list)
    recovery_round: int = 0
    latency_seconds: float | None = None
    finish_reason: str | None = None
    completed_at: datetime


class ProviderStats(BaseModel):
    """
    Aggregated statistics per prediction provider.

    Attributes:
        attempts (int): Total number of attempts made.
        successes (int): Number of successful attempts.
        retryable_errors (int): Number of attempts that failed with a retryable error.
        fatal_errors (int): Number of attempts that failed with a fatal error.
        rate_limited (int): Number of attempts rejected with HTTP 429.
    """

    attempts: int = 0
    successes: int = 0
    retryable_errors: int = 0
    fatal_errors: int = 0
    rate_limited: int = 0


class MetricSummary(BaseModel):
    """
    Aggregated metrics for the entire evaluation run.

    Attributes:
        total_samples (int): Total number of samples in the evaluation run.
        completed (int): Number of samples with a successful prediction.
        failed (int): Number of samples that failed prediction.
        pending (int): Number of samples not yet attempted.
        coverage (float | None): Fraction of samples completed, or None when total is zero.
        json_valid_rate (float | None): Fraction of completed predictions that parsed as JSON.
        schema_valid_rate (float | None): Fraction of completed samples passing schema validation.
        scored_samples (int): Number of schema-valid predictions used for field-level metrics.
        field_accuracy (dict[str, float | None]): Accuracy scores per categorical field.
        urgency_within_one (float | None): Fraction of predictions with urgency error of at most one.
        urgency_mae (float | None): Mean absolute error of urgency predictions.
        aspect_exact_match (float | None): Fraction of matching normalized aspect values.
        reported_cause_presence_match (float | None): Fraction of samples where cause presence matched.
        entities_precision (float | None): Precision score for entities.
        entities_recall (float | None): Recall score for entities.
        entities_f1 (float | None): F1 score for entities.
        summary_token_f1 (float | None): F1 score for summary text.
        core_exact_match (float | None): Accuracy where all categorical fields are correct.
        end_to_end_core_exact_match (float | None): Overall end-to-end accuracy.
        notes (list[str]): Additional notes regarding the metric results.
    """

    total_samples: int
    completed: int
    failed: int
    pending: int
    coverage: float | None
    json_valid_rate: float | None
    schema_valid_rate: float | None
    scored_samples: int
    field_accuracy: dict[str, float | None]
    urgency_within_one: float | None
    urgency_mae: float | None
    aspect_exact_match: float | None
    reported_cause_presence_match: float | None
    entities_precision: float | None
    entities_recall: float | None
    entities_f1: float | None
    summary_token_f1: float | None
    core_exact_match: float | None
    end_to_end_core_exact_match: float | None
    notes: list[str] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    """
    The final report generated after an evaluation run.

    Attributes:
        run_id (str): Unique identifier for the evaluation run.
        backend (str): Name of the backend used for predictions.
        targets (dict[str, str]): Mapping of target identifiers to their descriptions.
        status (RunStatus): The final status of the run.
        recovery_round (int): The number of recovery rounds performed.
        started_at (datetime): Timestamp when the run began.
        finished_at (datetime): Timestamp when the run finished.
        duration_seconds (float): Total duration of the run in seconds.
        metrics (MetricSummary): Aggregated metric results.
        retried_samples (int): Count of samples that were retried.
        provider_stats (dict[str, ProviderStats]): Statistics per provider.
        failed_sample_ids (list[str]): List of IDs for failed samples.
        skipped_samples (list[SkippedSample]): List of samples that were skipped.
        artifacts (dict[str, str]): Paths to generated output files.
        metric_definitions (dict[str, str]): Definitions of metrics used in the report.
    """

    run_id: str
    backend: str
    targets: dict[str, str]
    status: RunStatus
    recovery_round: int
    started_at: datetime
    finished_at: datetime
    duration_seconds: float
    metrics: MetricSummary
    retried_samples: int
    provider_stats: dict[str, ProviderStats]
    failed_sample_ids: list[str]
    skipped_samples: list[SkippedSample]
    artifacts: dict[str, str]
    metric_definitions: dict[str, str]
