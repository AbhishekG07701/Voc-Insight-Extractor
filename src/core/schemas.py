# Imports
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from src.core.prompts import URGENCY_RUBRIC


class RawTicketRecord(BaseModel):
    """
    Schema for an unprocessed support ticket record.

    Attributes:
        ticket_id (str): The unique identifier for the support ticket.
        text (str): The raw text content of the support ticket.
    """

    ticket_id: str
    text: str


class SentimentType(str, Enum):
    """
    Enumeration of possible customer sentiment labels.
    """

    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    MIXED = "mixed"


class Category(str, Enum):
    """
    Enumeration of support ticket routing categories.
    """

    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    SECURITY = "security"
    COMPLIANCE = "compliance"
    ORDER_SHIPPING = "order_shipping"
    FEATURE_REQUEST = "feature_request"
    SALES = "sales"
    MARKETING = "marketing"
    GENERAL = "general"


class Intent(str, Enum):
    """
    Enumeration of customer message intents.
    """

    COMPLAINT = "complaint"
    REQUEST = "request"
    INQUIRY = "inquiry"
    SUGGESTION = "suggestion"
    PRAISE = "praise"
    OTHER = "other"


class InsightFields(BaseModel):
    """
    Base schema for structured ticket insights.

    The model configuration forbids unexpected fields and strips whitespace
    from string values to enforce schema strictness.

    Attributes:
        is_actionable (bool): Whether the ticket requires routing or answering.
        summary (str): A factual summary of the ticket.
        sentiment (SentimentType): The emotional tone of the sender.
        category (Category): The routing category for the ticket.
        intent (Intent): The primary goal or intent of the message.
        aspect (str | None): The specific product or feature discussed.
        urgency (int): The urgency level from 1 to 5.
        reported_cause (str | None): The explicitly stated cause of the issue.
        entities (list[str]): Verbatim identifiers like IDs or SKUs.
    """

    # extra="forbid" rejects unexpected fields from model output to enforce schema strictness.
    # str_strip_whitespace=True removes accidental leading/trailing whitespace from strings.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    is_actionable: bool = Field(
        description=(
            "false for non-tickets: auto-replies, out-of-office, spam, pure thank-yous. "
            "true if anything needs routing, answering, or fixing. "
            "When false, downstream ignores the classification fields."
        )
    )
    summary: str = Field(
        min_length=20,
        max_length=350,
        description=(
            "2-3 factual sentences strictly grounded in the email: what happened, "
            "what the customer wants, any secondary issues. No PII."
        ),
    )
    sentiment: SentimentType = Field(
        description=(
            "Sender's expressed emotion, independent of issue severity (a calm outage "
            "report can be neutral). mixed = BOTH clear positive AND negative statements. "
            "Default to neutral for purely factual messages."
        )
    )
    category: Category = Field(
        description=(
            "Best routing bucket. Tie-breakers: refund for returned/damaged item -> "
            "order_shipping; refund for wrong/duplicate charge -> billing; pre-purchase "
            "pricing -> sales; post-purchase invoice -> billing; suspected unauthorized "
            "access -> security; routine login/profile -> account; nothing broken -> general. "
            "Use 'general' as a last resort."
        )
    )
    intent: Intent = Field(
        description=(
            "complaint = reports a failure or dissatisfaction (wins if it conflicts with "
            "request); request = neutral ask for a specific action; inquiry = question "
            "only, nothing broken; suggestion = proposes an improvement; praise = thanks."
        )
    )
    aspect: str | None = Field(
        default=None,
        min_length=2,
        max_length=100,
        description=(
            "The specific product, feature, or plan discussed (e.g., 'checkout page', "
            "'iOS app'). null if none is identifiable -- never invent one."
        ),
    )
    urgency: int = Field(ge=1, le=5, description=URGENCY_RUBRIC)
    reported_cause: str | None = Field(
        default=None,
        max_length=300,
        description=(
            "Cause ONLY if explicitly stated by the customer (quoted error text, "
            "'broke after the 2.1 update'). Otherwise null -- never infer technical causes."
        ),
    )
    entities: list[str] = Field(
        default_factory=list,
        max_length=5,
        description=(
            "Identifiers mentioned VERBATIM: order IDs, SKUs, error codes, dates, amounts. "
            "Never names, emails, phone numbers, or addresses."
        ),
    )

    @field_validator("sentiment", "category", "intent", mode="before")
    @classmethod
    def normalize_enum(cls, raw_value: Any) -> Any:
        """
        Normalizes an enum value by stripping whitespace and lowercasing strings.

        If the input is a string, it strips leading/trailing whitespace and
        converts it to lowercase. Non-string values are returned without modification.

        Args:
            raw_value (Any): The input value to normalize.

        Returns:
            Any: The normalized value, or the original input if it is not a string.
        """
        return raw_value.strip().lower() if isinstance(raw_value, str) else raw_value


class GeneratedInsight(InsightFields):
    """
    Insight produced by the generative model.
    """

    pass


class TicketInsight(InsightFields):
    """
    Insight augmented with its originating ticket identifier.

    Attributes:
        ticket_id (str): The unique identifier for the support ticket.
    """

    ticket_id: str = Field(description="The unique identifier for the support ticket.")


@dataclass(frozen=True, slots=True)
class ParseOutcome:
    """
    Result of parsing raw model output into a generated insight.

    Attributes:
        is_json (bool): Whether the input was valid JSON.
        insight (GeneratedInsight | None): The parsed insight if successful.
        error (str | None): An error message if parsing or validation failed.
    """

    is_json: bool
    insight: GeneratedInsight | None
    error: str | None = None

    @property
    def is_schema_valid(self) -> bool:
        """
        Indicate whether the parsed payload satisfied the insight schema.

        Returns:
            bool: True if an insight object was successfully instantiated.
        """
        return self.insight is not None


def format_validation_errors(error: ValidationError, limit: int | None = 3) -> str:
    """
    Format Pydantic validation errors into a semicolon-delimited string.

    Each error is rendered as `<location>:<error type>`. When the error
    location is empty, the literal ``<root>`` is used in its place.

    Args:
        error: The Pydantic validation error instance to format.
        limit: Maximum number of errors to include. When `None`,
            all errors are included. Defaults to 3.

    Returns:
        A semicolon-delimited string containing the formatted error details.
    """
    # Select the error subset to render.
    details = error.errors() if limit is None else error.errors()[:limit]

    # Join each error's location path and type into a single string.
    return "; ".join(
        f"{'.'.join(str(part) for part in item['loc']) or '<root>'}:{item['type']}" for item in details
    )


def parse_generated_insight(text: str) -> ParseOutcome:
    """
    Parse a JSON string into a GeneratedInsight, reporting success or failure.

    The function first attempts to deserialize `text` as JSON. If deserialization
    fails, it returns an unsuccessful outcome with an `invalid_json` message.
    If deserialization succeeds, it validates the payload against the
    GeneratedInsight schema. Schema violations produce an unsuccessful outcome
    with a `schema_violation` message containing the formatted validation errors.

    Args:
        text: The JSON-formatted string to parse and validate.

    Returns:
        A ParseOutcome indicating whether parsing and validation succeeded.
    """
    # Attempt to deserialize the input text as JSON.
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        return ParseOutcome(False, None, f"invalid_json: {type(exc).__name__}")

    # Validate the deserialized payload against the GeneratedInsight schema.
    try:
        insight = GeneratedInsight.model_validate(payload)
    except ValidationError as exc:
        return ParseOutcome(True, None, f"schema_violation: {format_validation_errors(exc)}")

    # Return a successful outcome carrying the validated insight instance.
    return ParseOutcome(True, insight)
