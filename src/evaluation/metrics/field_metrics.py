# Imports
import re
from collections.abc import Sequence
from dataclasses import dataclass

from src.core.schemas import GeneratedInsight
from src.evaluation.metrics.text_metrics import token_f1

# Names of categorical fields evaluated for exact matching.
CATEGORICAL_FIELDS: tuple[str, ...] = (
    "is_actionable",
    "sentiment",
    "category",
    "intent",
    "urgency",
)

# Regex for normalizing whitespace in strings.
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class FieldComparison:
    """
    Represents the result of a comparison between two GeneratedInsights.

    Attributes:
        matches (dict[str, bool]): A mapping of categorical field names to their match status.
        urgency_abs_error (int): The absolute difference in urgency levels.
        aspect_match (bool): Whether the aspect fields match (case-insensitive).
        cause_presence_match (bool): Whether both or neither insight reported a cause.
        entity_tp (int): Count of true positive entities.
        entity_fp (int): Count of false positive entities.
        entity_fn (int): Count of false negative entities.
        summary_f1 (float): The F1 score for the summary text.
    """

    matches: dict[str, bool]
    urgency_abs_error: int
    aspect_match: bool
    cause_presence_match: bool
    entity_tp: int
    entity_fp: int
    entity_fn: int
    summary_f1: float

    @property
    def core_exact(self) -> bool:
        """
        Checks if all categorical fields match exactly.

        Returns:
            True if all values in matches are True, False otherwise.
        """
        return all(self.matches.values())


def _ratio(numerator: float, denominator: float) -> float | None:
    """
    Safely calculates the ratio between two numbers.

    Args:
        numerator (float): The value to be divided.
        denominator (float): The value to divide by.

    Returns:
        float | None: The ratio or None if the denominator is zero.
    """
    return numerator / denominator if denominator else None


def _normalize_aspect(value: str | None) -> str | None:
    """
    Normalizes an aspect string for comparison.

    Args:
        value (str | None): The aspect string to normalize.

    Returns:
        str | None: The normalized, lowercase string, or None if input is None.
    """
    return _WHITESPACE.sub(" ", value).strip().casefold() if value is not None else None


class FieldMetricsCalculator:
    """
    Utility class for calculating and aggregating evaluation metrics.
    """

    @staticmethod
    def compare(prediction: GeneratedInsight, reference: GeneratedInsight) -> FieldComparison:
        """
        Compares two insights to generate individual comparison metrics.

        Args:
            prediction (GeneratedInsight): The predicted insight.
            reference (GeneratedInsight): The ground truth insight.

        Returns:
            FieldComparison: An object containing the comparison results between the two insights.
        """
        # Calculate categorical matches.
        matches = {name: getattr(prediction, name) == getattr(reference, name) for name in CATEGORICAL_FIELDS}

        # Process entities using set operations.
        predicted = {e.strip() for e in prediction.entities}
        expected = {e.strip() for e in reference.entities}

        # Return the comparison object.
        return FieldComparison(
            matches=matches,
            urgency_abs_error=abs(prediction.urgency - reference.urgency),
            aspect_match=_normalize_aspect(prediction.aspect) == _normalize_aspect(reference.aspect),
            cause_presence_match=(prediction.reported_cause is None) == (reference.reported_cause is None),
            entity_tp=len(predicted & expected),
            entity_fp=len(predicted - expected),
            entity_fn=len(expected - predicted),
            summary_f1=token_f1(prediction.summary, reference.summary),
        )

    @staticmethod
    def aggregate(
        comparisons: Sequence[FieldComparison],
    ) -> dict[str, float | None | dict[str, float | None]]:
        """
        Aggregates multiple comparisons into a statistical summary.

        Args:
            comparisons (Sequence[FieldComparison]): Sequence of per-sample field
                comparisons to aggregate.

        Returns:
            dict[str, float | None | dict[str, float | None]]: A dictionary containing
                aggregated metrics across all samples.
        """
        # Aggregate counts from all comparisons.
        n = len(comparisons)
        tp = sum(c.entity_tp for c in comparisons)
        fp = sum(c.entity_fp for c in comparisons)
        fn = sum(c.entity_fn for c in comparisons)

        precision: float | None = None
        recall: float | None = None
        f1: float | None = None

        # Calculate precision and recall for entities.
        if tp + fp + fn > 0:
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

        # Construct the final metric dictionary.
        return {
            "field_accuracy": {
                name: _ratio(sum(c.matches[name] for c in comparisons), n) for name in CATEGORICAL_FIELDS
            },
            "urgency_within_one": _ratio(sum(c.urgency_abs_error <= 1 for c in comparisons), n),
            "urgency_mae": _ratio(sum(c.urgency_abs_error for c in comparisons), n),
            "aspect_exact_match": _ratio(sum(c.aspect_match for c in comparisons), n),
            "reported_cause_presence_match": _ratio(sum(c.cause_presence_match for c in comparisons), n),
            "entities_precision": precision,
            "entities_recall": recall,
            "entities_f1": f1,
            "summary_token_f1": _ratio(sum(c.summary_f1 for c in comparisons), n),
            "core_exact_match": _ratio(sum(c.core_exact for c in comparisons), n),
        }
