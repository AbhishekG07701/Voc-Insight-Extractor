# Imports
import re
from collections.abc import Sequence

from src.core.schemas import parse_generated_insight

# Pattern for identifying words during tokenization.
_TOKEN_PATTERN = re.compile(r"\w+")


class JsonSchemaScorer:
    """
    Scorer for evaluating strings against JSON formatting and schema compliance.
    """

    @staticmethod
    def score(text: str) -> tuple[bool, bool]:
        """
        Evaluates whether a string is valid JSON and follows the expected schema.

        Args:
            text (str): The raw string to be evaluated.

        Returns:
            tuple[bool, bool]: A tuple containing (is_json, is_schema_valid).
        """
        outcome = parse_generated_insight(text)
        return outcome.is_json, outcome.is_schema_valid

    @staticmethod
    def count_valid(texts: Sequence[str]) -> tuple[int, int]:
        """
        Counts the number of valid JSON and schema-compliant strings in a sequence.

        Args:
            texts (Sequence[str]): A sequence of strings to process.

        Returns:
            tuple[int, int]: A tuple containing (total_json_valid, total_schema_valid).
        """
        json_valid = 0
        schema_valid = 0

        # Iterate through each text entry and accumulate counts
        for text in texts:
            is_json, is_schema = JsonSchemaScorer.score(text)
            if is_json:
                json_valid += 1
                if is_schema:
                    schema_valid += 1

        return json_valid, schema_valid


def token_f1(prediction: str, reference: str) -> float:
    """
    Calculates the F1 score between two strings based on token overlap.

    Args:
        prediction (str): The predicted string.
        reference (str): The ground truth reference string.

    Returns:
        float: The calculated F1 score as a float between 0.0 and 1.0.
    """
    # Tokenize and normalize inputs for case-insensitive comparison
    pred_tokens = _TOKEN_PATTERN.findall(prediction.lower())
    ref_tokens = _TOKEN_PATTERN.findall(reference.lower())

    # Handle edge cases where one or both inputs are empty
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    # Create a frequency map of the reference tokens
    remaining: dict[str, int] = {}
    for token in ref_tokens:
        remaining[token] = remaining.get(token, 0) + 1

    # Determine the intersection between predicted and reference tokens
    overlap = 0
    for token in pred_tokens:
        if remaining.get(token, 0) > 0:
            remaining[token] -= 1
            overlap += 1

    # If no tokens overlap, the F1 score is zero
    if overlap == 0:
        return 0.0

    # Calculate precision, recall, and the harmonic mean (F1)
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)
