# Imports
from collections.abc import Sequence

from src.core.schemas import GeneratedInsight, parse_generated_insight
from src.evaluation.metrics.field_metrics import FieldComparison, FieldMetricsCalculator
from src.evaluation.schemas import MetricSummary, SampleResult

# Definitions of metrics and their descriptive purposes for reporting.
METRIC_DEFINITIONS: dict[str, str] = {
    "coverage": (
        "completed / total_samples. Samples without a prediction (failed or pending) "
        "lower coverage; they are never dropped from the denominator."
    ),
    "json_valid_rate": "Fraction of completed predictions that parse as JSON (strict, no repair).",
    "schema_valid_rate": "Fraction of completed predictions that validate as GeneratedInsight.",
    "field_accuracy": (
        "Exact match per categorical field over schema-valid predictions "
        "(is_actionable, sentiment, category, intent, urgency)."
    ),
    "urgency_within_one / urgency_mae": "Ordinal closeness of urgency (|diff| <= 1; mean |diff|).",
    "aspect_exact_match": "Case- and whitespace-insensitive equality of aspect (null == null).",
    "reported_cause_presence_match": "Both null or both non-null; wording is not compared.",
    "entities_precision/recall/f1": "Micro-averaged over exact, stripped, case-sensitive strings.",
    "summary_token_f1": (
        "Bag-of-words F1 against the reference summary: a lexical-overlap proxy, "
        "not a faithfulness or quality judgement."
    ),
    "core_exact_match": "All five categorical fields correct, over schema-valid predictions.",
    "end_to_end_core_exact_match": (
        "core_exact_match counted over ALL samples: invalid, failed and pending samples count as incorrect."
    ),
}


class MetricAggregator:
    """
    Aggregates individual sample results into a comprehensive metric summary.

    This class utilizes a FieldMetricsCalculator to process individual
    comparisons and aggregate them into final statistical metrics.
    """

    def __init__(self, calculator: FieldMetricsCalculator | None = None) -> None:
        """
        Initializes the MetricAggregator with an optional calculator.

        Args:
            calculator (FieldMetricsCalculator): A custom FieldMetricsCalculator to use.
                If None, a default instance is created.
        """
        self._calculator = calculator or FieldMetricsCalculator()

    def summarize(self, results: Sequence[SampleResult], total_samples: int) -> MetricSummary:
        """
        Processes a collection of sample results to produce a MetricSummary.

        Args:
            results (Sequence[SampleResult]): A sequence of evaluation results to process.
            total_samples (int): The total number of samples expected in the batch.

        Returns:
            MetricSummary: Calculated metrics and diagnostic notes.
        """
        # Filter results by status for targeted processing.
        completed = [r for r in results if r.status == "success"]
        failed = [r for r in results if r.status == "failed"]

        comparisons: list[FieldComparison] = []
        json_valid = 0

        # Process successful samples to generate field-level comparisons.
        for result in completed:
            json_valid += bool(result.json_valid)
            outcome = parse_generated_insight(result.prediction or "")

            if outcome.insight is not None:
                reference = GeneratedInsight.model_validate_json(result.reference)
                comparisons.append(self._calculator.compare(outcome.insight, reference))

        # Aggregate individual comparisons into final metrics.
        scored = len(comparisons)
        fields = self._calculator.aggregate(comparisons)

        # Calculate end-to-end accuracy across all samples.
        end_to_end = sum(c.core_exact for c in comparisons) / total_samples if total_samples else None

        # Generate diagnostic notes based on the state of results.
        notes: list[str] = []
        pending = max(0, total_samples - len(completed) - len(failed))

        if failed:
            notes.append(f"{len(failed)} sample(s) failed and have no prediction; see failed_samples.jsonl.")

        if pending:
            notes.append(f"{pending} sample(s) are pending (run interrupted); resume the run to finish them.")

        if completed and scored == 0:
            notes.append("No schema-valid predictions: field-level metrics are unavailable.")

        if not completed:
            notes.append("No completed predictions: validity and field metrics are unavailable.")

        if fields["entities_precision"] is None:
            notes.append("Entity metrics unavailable: no entities in references or predictions.")

        return MetricSummary(
            total_samples=total_samples,
            completed=len(completed),
            failed=len(failed),
            pending=pending,
            coverage=len(completed) / total_samples if total_samples else None,
            json_valid_rate=json_valid / len(completed) if completed else None,
            schema_valid_rate=scored / len(completed) if completed else None,
            scored_samples=scored,
            end_to_end_core_exact_match=end_to_end,
            notes=notes,
            **fields,
        )
