# Imports
import logging
import threading
from pathlib import Path
from typing import Generic, TypeVar

from pydantic import ValidationError

from src.evaluation.judge.schemas import SampleJudgment
from src.evaluation.schemas import SampleRecord, SampleResult
from src.services.io import FileSystemService

# Initialize module-level logger
logger = logging.getLogger(__name__)

# Generic type variable for SampleRecord.
RecordT = TypeVar("RecordT", bound=SampleRecord)


class JsonlStore(Generic[RecordT]):
    """
    Thread-safe JSONL store for strongly typed records.

    Manages reading, writing, and compaction of JSONL files where each line
    is a serialized Pydantic model instance. All mutating and reading
    operations are guarded by a lock to support concurrent access.

    Type Parameters:
        RecordT: The Pydantic model type stored in this JSONL file.
    """

    def __init__(self, path: Path, record_cls: type[RecordT]) -> None:
        """
        Initialize the JSONL store with a path and record model class.

        Args:
            path (Path): Filesystem path to the JSONL file.
            record_cls (type[RecordT]): Pydantic model class used to validate
                and serialize records.
        """
        self._path = path
        self._record_cls = record_cls
        self._records: dict[str, RecordT] = {}
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        """
        Return the filesystem path to the underlying JSONL file.

        Returns:
            Path: Path to the JSONL file managed by this store.
        """
        return self._path

    def load(self) -> dict[str, RecordT]:
        """
        Load and validate all records from the JSONL file.

        Reads each line from the file, validates it against the configured
        record class, and indexes valid records by their `sample_id`. Lines
        that fail validation are counted and skipped. After loading, the
        in-memory index is replaced and a copy is returned.

        Returns:
            dict[str, RecordT]: A copy of the loaded records keyed by ID.
        """
        loaded: dict[str, RecordT] = {}
        corrupt_count = 0

        # Iterate over lines and validate each record individually so that a
        # single corrupt line does not prevent loading the rest of the file.
        for line in FileSystemService.iter_lines(self._path):
            try:
                record = self._record_cls.model_validate_json(line)
            except ValidationError:
                corrupt_count += 1
                continue
            loaded[record.sample_id] = record

        # Warn about any lines that could not be parsed or validated.
        if corrupt_count > 0:
            logger.warning(
                "Ignored %d unreadable line(s) in '%s'.",
                corrupt_count,
                self._path,
            )

        # Replace the in-memory index and return a copy.
        with self._lock:
            self._records = loaded
            return dict(self._records)

    def append(self, record: RecordT) -> None:
        """
        Append a record to the JSONL file and update the in-memory index.

        The record is serialized to JSON and appended to the underlying file,
        then added to the in-memory index keyed by `sample_id`.

        Args:
            record (RecordT): The record to append and index.
        """
        # Serialize and persist the record, then update the local index while
        # holding the lock to prevent concurrent writes from interleaving.
        with self._lock:
            FileSystemService.append_line(self._path, record.model_dump_json())
            self._records[record.sample_id] = record

    def snapshot(self) -> dict[str, RecordT]:
        """
        Return a copy of the current in-memory record index.

        Returns:
            dict[str, RecordT]: A shallow copy of all records currently held
                in memory, keyed by their sample ID.
        """
        with self._lock:
            return dict(self._records)

    def compact(self) -> None:
        """
        Rewrite the JSONL file from the current in-memory records.

        If there are no records in memory, this method returns immediately
        without modifying the file. Otherwise, all records are serialized and
        written back to the file, effectively dropping any corrupt lines that
        were previously skipped during loading.
        """
        # No work needed when the store is empty.
        with self._lock:
            if not self._records:
                return

            # Rewrite the file with only the valid, in-memory records.
            FileSystemService.write_jsonl(
                self._path,
                (r.model_dump_json() for r in self._records.values()),
            )


class ResultStore(JsonlStore[SampleResult]):
    """
    JSONL store specialized for evaluation sample results.

    Attributes:
        FILENAME (str): Constant filename used for result stores within a
            run directory.
    """

    # Fixed filename for result JSONL files within a run directory.
    FILENAME = "results.jsonl"

    def __init__(self, run_dir: Path) -> None:
        """
        Initialize a result store for the given run directory.

        Args:
            run_dir (Path): Directory containing the run's result files.
        """
        super().__init__(run_dir / self.FILENAME, SampleResult)


class JudgmentStore(JsonlStore[SampleJudgment]):
    """
    JSONL store specialized for judge-generated sample judgments.

    Each judgment store is scoped to a specific judge identifier, which is
    embedded in the filename to avoid collisions between judges.
    """

    def __init__(self, run_dir: Path, judge_id: str) -> None:
        """
        Initialize a judgment store for a specific judge and run directory.

        Args:
            run_dir (Path): Directory containing the run's judgment files.
            judge_id (str): Identifier of the judge, used in the filename.
        """
        super().__init__(run_dir / f"judgments-{judge_id}.jsonl", SampleJudgment)
