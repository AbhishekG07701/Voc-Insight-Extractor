# Imports
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.evaluation.schemas import EvaluationReport, SampleResult
from src.services.io import FileSystemService

# Initialize module-level logger
logger = logging.getLogger(__name__)


class ReportWriter:
    """
    Handles persistence of evaluation results and configuration data.

    Constructs output paths for the configuration snapshot, evaluation report,
    and failed samples file, and delegates serialization to :class:`FileSystemService`.
    """

    def __init__(self, run_dir: Path) -> None:
        """
        Initializes the ReportWriter with a target directory.

        Args:
            run_dir (Path): The directory path for saving output files.
        """
        self._run_dir = run_dir

    @property
    def config_path(self) -> Path:
        """
        Path to the configuration snapshot JSON file.

        Returns:
            Path: The full path to the configuration snapshot file.
        """
        return self._run_dir / "config_snapshot.json"

    @property
    def report_path(self) -> Path:
        """
        Path to the evaluation report JSON file.

        Returns:
            Path: The full path to the evaluation report file.
        """
        return self._run_dir / "report.json"

    @property
    def failed_path(self) -> Path:
        """
        Path to the failed samples JSONL file.

        Returns:
            Path: The full path to the failed samples file.
        """
        return self._run_dir / "failed_samples.jsonl"

    def write_config_snapshot(self, payload: Mapping[str, Any]) -> None:
        """
        Writes the configuration payload to a JSON file.

        Args:
            payload (Mapping[str, Any]): The configuration data to save.
        """
        FileSystemService.write_json(self.config_path, dict(payload))

    def write_report(self, report: EvaluationReport) -> None:
        """
        Writes the final evaluation report to a JSON file.

        Args:
            report (EvaluationReport): The evaluation report to persist.
        """
        FileSystemService.write_json(self.report_path, report.model_dump(mode="json"))
        logger.info("Evaluation report written to '%s'.", self.report_path)

    def write_failed_samples(self, failures: Sequence[SampleResult]) -> None:
        """
        Writes failed samples to a JSONL file.

        Args:
            failures (Sequence[SampleResult]): A sequence of failed sample results.
        """
        FileSystemService.write_jsonl(
            self.failed_path,
            (failure.model_dump_json() for failure in failures),
        )
