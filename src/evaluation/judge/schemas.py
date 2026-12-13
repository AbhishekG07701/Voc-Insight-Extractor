# Imports
from datetime import datetime

from pydantic import BaseModel, Field, ValidationError

from src.core.constants import THINK_BLOCK
from src.core.schemas import format_validation_errors
from src.evaluation.schemas import AttemptRecord, RunStatus, SampleRecord, SampleStatus


class JudgeVerdict(BaseModel):
    """
    Structured verdict produced by a judge for a single sample.

    Attributes:
        summary_faithfulness (int): Faithfulness score from 1 to 5, inclusive.
        summary_completeness (int): Completeness score from 1 to 5, inclusive.
        aspect_equivalent (bool): Whether the aspects are equivalent.
        cause_grounded (bool | None): Whether the cause is grounded, or `None`
            when this assessment is unavailable.
        classification_acceptable (bool): Whether the classification is acceptable.
        rationale (str): Explanation supporting the verdict. Defaults to an empty
            string.
    """

    summary_faithfulness: int = Field(ge=1, le=5)
    summary_completeness: int = Field(ge=1, le=5)
    aspect_equivalent: bool
    cause_grounded: bool | None = None
    classification_acceptable: bool
    rationale: str = ""


class SampleJudgment(SampleRecord):
    """
    Judging outcome and execution details for a single sample.

    Attributes:
        status (SampleStatus): Current status of the judging operation.
        judge_id (str): Identifier of the judge.
        judge_model (str): Model used by the judge.
        core_exact (bool): Whether the core content matched exactly.
        verdict (JudgeVerdict | None): Structured verdict, if judging succeeded.
        raw_output (str | None): Unprocessed judge output, when available.
        error_kind (str | None): Category of the judging error, if one occurred.
        error_message (str | None): Details about the judging error.
        attempts (list[AttemptRecord]): Records of attempts made for the sample.
        latency_seconds (float | None): Elapsed judging time in seconds, when known.
        completed_at (datetime): Time at which judging completed.
    """

    status: SampleStatus
    judge_id: str
    judge_model: str
    core_exact: bool
    verdict: JudgeVerdict | None = None
    raw_output: str | None = None
    error_kind: str | None = None
    error_message: str | None = None
    attempts: list[AttemptRecord] = Field(default_factory=list)
    latency_seconds: float | None = None
    completed_at: datetime


class JudgeMetrics(BaseModel):
    """
    Aggregate metrics and explanatory notes for a judging run.

    Summarizes counts, mean scores, rates, and core-mismatch statistics
    for a judge run.

    Attributes:
        eligible_samples (int): Number of samples eligible for judging.
        judged (int): Number of samples judged.
        failed (int): Number of samples for which judging failed.
        pending (int): Number of samples still pending judgment.
        summary_faithfulness_mean (float | None): Mean summary faithfulness score.
        summary_completeness_mean (float | None): Mean summary completeness score.
        aspect_equivalent_rate (float | None): Rate of aspect-equivalent samples.
        cause_grounded_rate (float | None): Rate of samples with grounded causes.
        classification_acceptable_rate (float | None): Rate of acceptable classifications.
        core_mismatch_judged (int): Number of judged samples with a core mismatch.
        core_mismatch_acceptable_rate (float | None): Acceptable-classification
            rate among judged samples with a core mismatch.
        notes (list[str]): Additional notes associated with the metrics.
    """

    eligible_samples: int
    judged: int
    failed: int
    pending: int
    summary_faithfulness_mean: float | None
    summary_completeness_mean: float | None
    aspect_equivalent_rate: float | None
    cause_grounded_rate: float | None
    classification_acceptable_rate: float | None
    core_mismatch_judged: int
    core_mismatch_acceptable_rate: float | None
    notes: list[str] = Field(default_factory=list)


class JudgeReport(BaseModel):
    """
    Results, metrics, and artifact references for a judging run.

    Attributes:
        run_id (str): Identifier of the judging run.
        judge_id (str): Identifier of the judge.
        judge_model (str): Model used by the judge.
        status (RunStatus): Final status of the judging run.
        started_at (datetime): Time at which the run started.
        finished_at (datetime): Time at which the run finished.
        metrics (JudgeMetrics): Aggregated metrics for the run.
        failed_sample_ids (list[str]): Identifiers of samples that failed judging.
        artifacts (dict[str, str]): Artifact names mapped to their locations.
        metric_definitions (dict[str, str]): Descriptions keyed by metric name.
    """

    run_id: str
    judge_id: str
    judge_model: str
    status: RunStatus
    started_at: datetime
    finished_at: datetime
    metrics: JudgeMetrics
    failed_sample_ids: list[str]
    artifacts: dict[str, str]
    metric_definitions: dict[str, str]


def parse_verdict(text: str) -> tuple[JudgeVerdict | None, str | None]:
    """
    Extract and validate a judge verdict from raw judge output.

    Think blocks are removed before parsing. The JSON candidate spans from the
    first opening brace to the last closing brace in the remaining text.
    Validation errors are summarized using at most the first three problems.

    Args:
        text (str): Raw judge output containing a verdict.

    Returns:
        tuple[JudgeVerdict | None, str | None]: The validated verdict and
        `None` on success, or `None` and an error description when no JSON
        object is found or validation fails.
    """
    # Remove any think-block content before searching for JSON.
    cleaned = THINK_BLOCK.sub("", text)

    # Locate the outermost JSON object boundaries.
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None, "invalid_verdict: no JSON object found"

    # Attempt to validate the extracted JSON payload.
    try:
        return JudgeVerdict.model_validate_json(cleaned[start : end + 1]), None
    except ValidationError as exc:
        return None, f"invalid_verdict: {format_validation_errors(exc)}"
