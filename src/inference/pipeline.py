# Imports
import hashlib
import json
import logging
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config.inference import InferenceConfig
from src.core.constants import SUPPORTED_FILE_TYPES
from src.core.exceptions import InferenceError
from src.core.schemas import GeneratedInsight, parse_generated_insight
from src.core.types import GenerationRequest
from src.inference.engine import PROMPT_TOO_LONG, LocalGenerationEngine
from src.models.inference_loader import InferenceModelLoader
from src.services.io import FileIO, FileSystemService

# Initialize the module-level logger
logger = logging.getLogger(__name__)

PREDICT_FILE_CHUNK_ROWS: int = 256


@dataclass(frozen=True, slots=True)
class InferenceRecord:
    """
    Immutable record representing the inference result for a single sample.

    Attributes:
        sample_id: Unique identifier for the input sample.
        raw_output: The raw text produced by the generation model.
        insight: Structured data extracted from the raw output.
        is_json: Whether the raw output was parseable as JSON.
        is_schema_valid: Whether the parsed insight conforms to the expected schema.
        error: An error message if processing failed, otherwise None.
    """

    sample_id: str
    raw_output: str
    insight: GeneratedInsight | None
    is_json: bool
    is_schema_valid: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the record to a JSON-compatible dictionary.

        Returns:
            A dictionary containing all record fields, with insight
            serialized to JSON.
        """
        payload = asdict(self)
        payload["insight"] = self.insight.model_dump(mode="json") if self.insight else None
        return payload


class InferencePipeline:
    """
    Orchestrates end-to-end inference pipeline.

    Handles model loading, prompt rendering, batched text generation,
    insight parsing, and result serialization. The engine is initialized
    lazily on first use unless one is injected at construction.
    """

    def __init__(
        self,
        config: InferenceConfig,
        *,
        loader: InferenceModelLoader | None = None,
        engine: LocalGenerationEngine | None = None,
    ) -> None:
        """
        Initialize the pipeline with configuration and dependencies.

        Args:
            config (InferenceConfig): Top-level inference configuration (model, generation, paths, I/O).
            loader (InferenceModelLoader): Optional model loader. If None, a default is created.
            engine (LocalGenerationEngine): Optional generation engine. If None, it is initialized lazily.
        """
        self._config = config
        self._engine = engine
        self._loader = loader or InferenceModelLoader(
            config.inference,
            config.paths,
            config.hub,
        )

    @property
    def engine(self) -> LocalGenerationEngine:
        """
        Lazily initializes the generation engine.

        Returns:
            The LocalGenerationEngine instance used for inference.
        """
        if self._engine is None:
            settings = self._config.inference
            model, tokenizer = self._loader.load()
            self._engine = LocalGenerationEngine(
                model,
                tokenizer,
                settings.generation,
                settings.model.max_sequence_length,
                enable_thinking=settings.model.enable_thinking,
            )
        return self._engine

    @staticmethod
    def derive_sample_id(email_text: str) -> str:
        """
        Generates a short SHA256 hash identifier from the input text.

        Args:
            email_text: Raw email content to hash.

        Returns:
            A 16-character hexadecimal representation of the SHA256 hash.
        """
        return hashlib.sha256(email_text.encode("utf-8")).hexdigest()[:16]

    def predict_batch(
        self,
        emails: Sequence[str],
        sample_ids: Sequence[str] | None = None,
    ) -> list[InferenceRecord]:
        """
        Generate insights for a sequence of emails.

        Empty or non-string inputs are recorded without being sent to the
        generation engine. Results are returned in the original input order.

        Args:
            emails (Sequence[str]): Sequence of email texts to process.
            sample_ids (Sequence[str] | None): Optional identifiers for each email. If None,
                IDs are derived automatically.

        Returns:
            A list of InferenceRecord for each input email.

        Raises:
            InferenceError: If the number of sample identifiers differs from
                the number of emails.
        """
        if sample_ids is not None and len(sample_ids) != len(emails):
            raise InferenceError("sample_ids must have the same length as emails")

        # Prepare IDs and tracking structures
        ids = list(sample_ids) if sample_ids is not None else [self.derive_sample_id(str(e)) for e in emails]
        records: dict[int, InferenceRecord] = {}
        requests: list[GenerationRequest] = []
        positions: list[int] = []

        # Filter out empty inputs and prepare requests
        for position, (sample_id, email) in enumerate(zip(ids, emails, strict=True)):
            # The model was trained on non-empty emails; do not feed empty input.
            if not isinstance(email, str) or not email.strip():
                records[position] = InferenceRecord(sample_id, "", None, False, False, "empty_input")
                continue
            requests.append(GenerationRequest(sample_id, email))
            positions.append(position)

        # Execute inference for valid requests
        outputs = self.engine.generate(requests) if requests else []
        for position, output in zip(positions, outputs, strict=True):
            if output.finish_reason == PROMPT_TOO_LONG:
                records[position] = InferenceRecord(output.sample_id, "", None, False, False, PROMPT_TOO_LONG)
                continue

            parsed = parse_generated_insight(output.text)
            error = "empty_output" if not output.text.strip() else parsed.error

            records[position] = InferenceRecord(
                output.sample_id,
                output.text,
                parsed.insight,
                parsed.is_json,
                parsed.is_schema_valid,
                error,
            )

        # Restore original input order, including records for skipped inputs.
        return [records[i] for i in range(len(ids))]

    def predict(self, email_text: str, sample_id: str | None = None) -> InferenceRecord:
        """
        Generate an insight for a single email.

        Args:
            email_text (str): Raw email content to process.
            sample_id (str | None): Optional identifier for the sample.

        Returns:
            The InferenceRecord for the single email.
        """
        ids = [sample_id] if sample_id is not None else None
        return self.predict_batch([email_text], ids)[0]

    def predict_file(self, input_path: Path, output_path: Path) -> dict[str, int]:
        """
        Reads a file, runs inference, and saves results to JSONL.

        Args:
            input_path (Path): Path to the input file.
            output_path (Path): Path where the output JSONL will be saved.

        Returns:
            A summary containing total count, valid schemas, and error counts.

        Raises:
            InferenceError: If the input file is missing the required column.
        """
        frame = FileIO(SUPPORTED_FILE_TYPES).read(input_path)
        column = self._config.text_column

        if column not in frame.columns:
            raise InferenceError(f"Input file has no '{column}' column: {list(frame.columns)}")

        # Extract and clean data
        emails = [
            "" if pd.api.types.is_scalar(value) and pd.isna(value) else str(value)
            for value in frame[column].tolist()
        ]
        del frame
        summary = {"total": 0, "schema_valid": 0, "errors": 0}

        def serialized_records() -> Iterator[str]:
            """
            Run prediction in fixed-size batches and yield serialized records.

            Yields:
                str: A JSON-serialized prediction record with non-ASCII characters
                    preserved.
            """
            # Process emails in fixed-size chunks to bound each prediction batch.
            for start in range(0, len(emails), PREDICT_FILE_CHUNK_ROWS):
                # Predict the current chunk and update counters before serializing records.
                for record in self.predict_batch(emails[start : start + PREDICT_FILE_CHUNK_ROWS]):
                    summary["total"] += 1
                    summary["schema_valid"] += record.is_schema_valid
                    summary["errors"] += record.error is not None
                    yield json.dumps(record.to_dict(), ensure_ascii=False)

                # Report cumulative progress after each completed prediction batch.
                logger.info(
                    "Inference progress: %d/%d rows.",
                    summary["total"],
                    len(emails),
                )

        # Persist results
        FileSystemService.write_jsonl(output_path, serialized_records())
        logger.info("Inference finished: %s -> '%s'", summary, output_path)
        return summary
