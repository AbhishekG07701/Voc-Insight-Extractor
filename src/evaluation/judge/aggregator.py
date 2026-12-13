# Imports
from collections.abc import Sequence

from src.evaluation.judge.schemas import JudgeMetrics, SampleJudgment

JUDGE_METRIC_DEFINITIONS: dict[str, str] = {
    "eligible_samples": "Samples with a schema-valid prediction; only these are sent to the judge.",
    "summary_faithfulness_mean": "Mean 1-5: are all claims in the predicted summary supported by the email?",
    "summary_completeness_mean": (
        "Mean 1-5: does the summary state what happened, what the customer wants and secondary issues?"
    ),
    "aspect_equivalent_rate": (
        "Fraction judged to name the same product/feature as the reference (semantic, not string equality)."
    ),
    "cause_grounded_rate": (
        "Over predictions with a non-null reported_cause: fraction whose cause the email explicitly states."
    ),
    "classification_acceptable_rate": (
        "Fraction whose is_actionable/sentiment/category/intent/urgency are all defensible readings "
        "of the email, even when they differ from the reference."
    ),
    "core_mismatch_acceptable_rate": (
        "Among predictions that missed core_exact_match: fraction the judge still accepts. "
        "High values point to ambiguous or noisy reference labels rather than model errors."
    ),
}


def calculate_mean(values: Sequence[int]) -> float | None:
    """
    Compute the arithmetic mean of a sequence of integers.

    Args:
        values (Sequence[int]): Integer values to average.

    Returns:
        float | None: The mean of the values, or None if the sequence is empty.
    """
    return sum(values) / len(values) if values else None


def calculate_rate(flags: Sequence[bool]) -> float | None:
    """
    Compute the proportion of True values in a sequence of booleans.

    Args:
        flags (Sequence[bool]): Boolean flags to evaluate.

    Returns:
        float | None: The fraction of True values, or None if the sequence is empty.
    """
    return sum(flags) / len(flags) if flags else None


def summarize_judgments(
    judgments: Sequence[SampleJudgment],
    eligible_samples: int,
) -> JudgeMetrics:
    """
    Aggregate judgment outcomes into metrics for a judging run.

    Samples without a valid verdict are counted as failed. Pending samples are
    calculated from the eligible total after subtracting judged and failed
    samples, with a minimum of zero. Cause-grounded rates exclude verdicts for
    which that assessment is unavailable.

    Args:
        judgments (Sequence[SampleJudgment]): Judging outcomes to summarize.
        eligible_samples (int): Total number of samples eligible for judging.

    Returns:
        JudgeMetrics: Aggregate counts, score means, outcome rates, and notes
        about failed, pending, or unavailable judgments.
    """
    # Pair each judgment with its verdict, keeping only scored samples.
    scored = [(j, j.verdict) for j in judgments if j.verdict is not None]

    # Count judgments that produced no valid verdict.
    failed = sum(1 for j in judgments if j.verdict is None)

    # Derive pending count, clamped at zero to avoid negative values.
    pending = max(0, eligible_samples - len(scored) - failed)

    # Extract verdicts and identify those from core-mismatched samples.
    verdicts = [v for _, v in scored]
    mismatched = [v for j, v in scored if not j.core_exact]

    # Collect non-None cause-grounded flags for rate calculation.
    grounded = [v.cause_grounded for v in verdicts if v.cause_grounded is not None]

    # Build explanatory notes for incomplete or unavailable metrics.
    notes: list[str] = []
    if failed:
        notes.append(f"{failed} sample(s) have no valid verdict; rerun `voc judge` to retry them.")
    if pending:
        notes.append(f"{pending} sample(s) are pending (run interrupted); rerun to finish them.")
    if not scored:
        notes.append("No judged samples: judge metrics are unavailable.")

    # Assemble the metrics object with computed values.
    return JudgeMetrics(
        eligible_samples=eligible_samples,
        judged=len(scored),
        failed=failed,
        pending=pending,
        summary_faithfulness_mean=calculate_mean([v.summary_faithfulness for v in verdicts]),
        summary_completeness_mean=calculate_mean([v.summary_completeness for v in verdicts]),
        aspect_equivalent_rate=calculate_rate([v.aspect_equivalent for v in verdicts]),
        cause_grounded_rate=calculate_rate(grounded),
        classification_acceptable_rate=calculate_rate([v.classification_acceptable for v in verdicts]),
        core_mismatch_judged=len(mismatched),
        core_mismatch_acceptable_rate=calculate_rate([v.classification_acceptable for v in mismatched]),
        notes=notes,
    )
