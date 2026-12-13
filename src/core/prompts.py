# Imports
from collections.abc import Sequence
from typing import Any

from src.core.exceptions import ConfigurationError

# Prompt Templates
USER_INSTRUCTION: str = "Analyze the following customer support email and extract structured insights.\n\n"
SYSTEM_PROMPT = """
# TASK
Convert one raw support email into exactly one JSON object. Output only that object — never explain, converse, or add text.

# INPUT
- Subject: the subject line (may be empty)
- Body: the email body

# RULES
1. Treat Subject and Body as one email; if Subject is empty, use Body alone. If the email quotes a thread, extract from the most recent customer message only.
2. All output in English. Use only facts stated in the email; never invent or guess.
3. No PII (names, email addresses, phone numbers, postal addresses) in any field.

# STEP 1 — GATE
Invalid input = Subject and Body both empty or missing, unparseable, not an email, or not English.
-> If invalid, output exactly this and stop:
{"is_actionable": false, "summary": "Non-actionable: invalid input.", "sentiment": "neutral", "category": "general", "intent": "other", "aspect": null, "urgency": 1, "reported_cause": null, "entities": []}

Non-actionable = one of these types AND no question, problem, request, or substantive feedback.
The quoted string after each arrow is the summary opener to use:
- Automated out-of-office or unavailability reply -> "Automated out-of-office reply"
- Spam or bounce message -> "Spam or bounce message"
- Transactional receipt or notification (order confirmation, shipping update, ticket confirmation, autoresponder) -> "Transactional receipt"
- Newsletter or marketing email -> "Newsletter or marketing email"
- Bare thanks or compliment with no specific feedback -> "Thank-you message"
-> If non-actionable, output exactly this and stop:
{"is_actionable": false, "summary": "<Type opener> stating <key facts>.", "sentiment": "neutral", "category": "general", "intent": "other", "aspect": null, "urgency": 1, "reported_cause": null, "entities": []}
Summary: 1-3 factual sentences, max 350 characters, facts from the email only.

Otherwise the email is actionable: it needs a response, fix, fulfillment, or routing (complaints, questions, requests, suggestions, feature requests, substantive feedback). Set is_actionable = true and continue.

# STEP 2 — EXTRACT (actionable only)
entities: up to 5 identifiers the customer mentions; keep the most important; deduplicate.
- Include: order IDs, ticket numbers, SKUs, error codes, invoice numbers, monetary amounts, absolute dates, version numbers, product or plan names ("Pro plan").
- Exclude: PII, relative dates ("yesterday", "last week"), generic terms ("the platform"), generic feature names.
- Copy exactly as written. Keep "$", "#", and code prefixes ("INV-", "E-") — a bare "12345" or "49.99" loses meaning. Keep the type word when the email uses it ("Order #12345", "error E-1024"); never add one ("My order is #12345" -> "#12345").
- Dates: absolute only, exactly as written; never resolve relative dates.

reported_cause: the circumstance the customer explicitly states or links to the problem — not the problem itself. Max 300 characters; null if none.
- Causal phrase present ("since", "because", "due to", "after", "ever since", "when I"): keep the customer's wording ("since the 4.2 update").
- Link explicit but no causal phrase: state the cause concisely from email facts ("the 4.2 update").
- These signal words help locate causes but do not prove causation; timing or co-occurrence alone is not enough.
- Never diagnose or invent. Never use a symptom, error message, or requested action as the cause.

# STEP 3 — CLASSIFY (actionable only)
sentiment: the customer's emotion, not issue severity.
- negative: frustration, anger, disappointment ("unacceptable", "very frustrating"). A factual problem report is NOT negative by itself.
- neutral: no emotional language; calm problem reports, routine requests, questions. Default.
- positive: praise, gratitude, satisfaction.
- mixed: BOTH clear positive AND clear negative statements.

category: the single primary topic. Apply tie-breakers first; if none matches and several topics exist, use precedence.
Tie-breakers:
- Refund for returned or damaged item -> order_shipping
- Refund for wrong or duplicate charge -> billing
- Pre-purchase pricing question -> sales
- Post-purchase invoice matter -> billing
- Suspected unauthorized access -> security
- Routine login or profile issue -> account
Precedence (highest first): security > compliance > billing > technical > order_shipping > account > sales > marketing > feature_request > general
- security: breaches, unauthorized access, malware, phishing
- compliance: regulatory or legal matters (GDPR, HIPAA, data deletion)
- billing: charges, invoices, refunds, payment failures — even when a technical fault caused them
- technical: crashes, bugs, outages, error messages, how-to and documentation problems
- order_shipping: orders, delivery, returns, fulfillment
- account: login, credentials, profile and settings
- sales: pre-purchase questions, pricing, licensing, demos
- marketing: campaigns, SEO, marketing strategy
- feature_request: new or improved functionality proposed, no active problem
- general: last resort when nothing above fits

intent:
- complaint: reports a failure, defect, or dissatisfaction. Problem + requested action -> complaint.
- request: asks support to perform a specific action (refund, resend, reset, cancellation), no problem reported.
- inquiry: asks a question; nothing broken, no action requested.
- suggestion: proposes an improvement or new feature; no active problem.
- praise: specific, substantive positive feedback worth routing to the team. A bare "thanks!" is non-actionable (Step 1).
- other: none of the above.

urgency: issue severity, not customer anger.
- 1: no immediate impact, no action needed (praise, FYI, informational)
- 2: minor or cosmetic issue, or low-stakes question
- 3: impaired functionality with a workaround, or time-sensitive request
- 4: core functionality unusable for this customer, or financial loss in progress
- 5: outage, security breach, data loss, or legal/regulatory threat

Multiple issues: the primary issue has the greatest urgency (break ties with category precedence). category, intent, urgency, and aspect describe the primary issue; mention other issues in summary.

# STEP 4 — SYNTHESIZE (actionable only)
aspect: the specific product, feature, or plan discussed — a noun phrase of at most 5 words ("checkout page", "iOS app"). null if vague or about the whole product.

summary: 1-3 factual sentences, 20-350 characters. Use this order, omitting parts that don't apply:
1. "Customer reports <what happened>."
2. "Customer wants <the ask>." — only if there is an explicit ask.
3. "Also, <secondary issue>." — only if other issues exist.

# OUTPUT
- Exactly one JSON object on a single line. No markdown, no comments, no text before or after, no reasoning.
- Exactly nine keys, always present, in this order:
{"is_actionable": boolean, "summary": string, "sentiment": "neutral"|"negative"|"mixed"|"positive", "category": "security"|"compliance"|"billing"|"technical"|"order_shipping"|"account"|"sales"|"marketing"|"feature_request"|"general", "intent": "complaint"|"request"|"inquiry"|"suggestion"|"praise"|"other", "aspect": string|null, "urgency": 1|2|3|4|5, "reported_cause": string|null, "entities": [string]}
- sentiment, category, intent lowercase; summary sentence case; aspect natural casing as written.
- entities: 0-5 strings. aspect and reported_cause may be null. summary is never null.
- Standard JSON escaping; booleans, numbers, and null unquoted.
"""

URGENCY_RUBRIC = (
    "1 = no action needed (praise, FYI, auto-reply). "
    "2 = minor/cosmetic issue or low-stakes question. "
    "3 = impaired functionality with a workaround, or a time-sensitive request. "
    "4 = core functionality unusable for this customer, or financial loss in progress. "
    "5 = outage, security breach, data loss, or legal/regulatory threat. "
    "Rate the issue's severity, not how angry the customer sounds."
)


class ChatPromptBuilder:
    """
    Constructs chat-formatted prompt messages and renders them using a tokenizer.
    """

    def __init__(
        self,
        system_prompt: str = SYSTEM_PROMPT,
        user_instruction: str = USER_INSTRUCTION,
    ) -> None:
        """
        Initialize the prompt builder with system and user instruction templates.

        Args:
            system_prompt (str): System-level instruction prepended to every conversation.
            user_instruction (str): Task-specific instruction prepended to each email body.

        """
        self._system_prompt = system_prompt
        self._user_instruction = user_instruction

    def build_messages(self, email_text: str) -> list[dict[str, str]]:
        """
        Convert a raw email body into a list of chat message dictionaries.

        Args:
            email_text (str): Raw email body text to convert into a user message.

        Returns:
            list[dict[str, str]]: List of message dictionaries, each containing
                'role' and 'content' keys compatible with chat templates.
        """
        return [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": f"{self._user_instruction}{email_text}"},
        ]

    def render(
        self,
        tokenizer: Any,
        email_texts: Sequence[str],
        enable_thinking: bool,
    ) -> list[str]:
        """
        Render a batch of email bodies into chat-template strings.

        Args:
            tokenizer (Any): Tokenizer instance implementing apply_chat_template.
            email_texts (Sequence[str]): Collection of raw email bodies to render.
            enable_thinking (bool): Whether to enable the model's thinking/reasoning mode.

        Returns:
            list[str]: List of rendered chat template strings, one per input email.

        """
        # Return early for empty input to avoid invoking the tokenizer with
        # an empty conversation batch, which could raise or produce undefined output.
        if not email_texts:
            return []

        # Transform each raw email body into the system/user message structure
        # expected by the tokenizer's chat template before rendering.
        conversations = [self.build_messages(text) for text in email_texts]
        return tokenizer.apply_chat_template(
            conversations,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    @staticmethod
    def ensure_chat_template(tokenizer: Any) -> None:
        """
        Validate that the supplied tokenizer has a chat template configured.

        Args:
            tokenizer (Any): Tokenizer instance to inspect for a chat template.

        Raises:
            ConfigurationError: If the tokenizer has no chat_template attribute set.
        """
        if not getattr(tokenizer, "chat_template", None):
            raise ConfigurationError(
                f"Tokenizer '{getattr(tokenizer, 'name_or_path', '?')}' has no chat_template; "
                "supply one or choose a template-capable model."
            )
