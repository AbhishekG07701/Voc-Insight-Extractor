# Imports
import json
import logging
import os
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import pandas as pd
from datasets import Dataset

# Initialize the module-level logger
logger: logging.Logger = logging.getLogger(__name__)

# Mapping of file extensions to reader functions.
# Each function takes a Path object and returns a pd.DataFrame
READERS: dict[str, Callable[[Path], pd.DataFrame]] = {
    "csv": lambda path: pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""]),
    "json": lambda path: pd.read_json(path, orient="records", dtype=False, convert_dates=False),
    "jsonl": lambda path: pd.read_json(path, lines=True, dtype=False, convert_dates=False),
    "parquet": lambda path: pd.read_parquet(path, engine="pyarrow"),
}

# Mapping of file extensions to writer functions.
# Each function takes a DataFrame and a Path object, returning None
WRITERS: dict[str, Callable[[pd.DataFrame, Path], None]] = {
    "csv": lambda df, path: df.to_csv(path, index=False),
    "json": lambda df, path: df.to_json(path, orient="records", indent=4),
    "jsonl": lambda df, path: df.to_json(path, orient="records", lines=True),
    "parquet": lambda df, path: df.to_parquet(path, index=False, engine="pyarrow"),
}


class FileSystemService:
    """
    Provides filesystem operations for directories and text-based run files.

    Includes directory creation, replacement-based JSON and JSONL writes,
    synchronized line appends, and lazy iteration over nonblank file lines.
    """

    @staticmethod
    def ensure_directories(paths: Iterable[Path]) -> None:
        """
        Create directories and any missing parent directories.

        Args:
            paths (Iterable[Path]): An iterable of directory paths to create.
        """
        for directory in paths:
            directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _atomic_write(path: Path, write: Callable[[TextIO], None]) -> None:
        """
        Write a file through a temporary file in the destination directory.

        The parent directory is created if necessary. After the callback writes the
        content, the file is flushed and synchronized before the temporary file
        replaces the destination. If writing or replacement raises an exception,
        the temporary file is removed when possible and the exception is re-raised.

        Args:
            path (Path): Final destination path.
            write (Callable[[TextIO], None]): Callback that writes content to the
                supplied text file handle.

        Raises:
            OSError: If directory creation, temporary-file operations, disk
                synchronization, or replacement fails.
            BaseException: Any exception raised by the write callback is propagated
                after temporary-file cleanup is attempted.
        """
        # Ensure the destination directory exists before creating the temp file.
        path.parent.mkdir(parents=True, exist_ok=True)

        # Create the temporary file beside the destination for the final replace.
        fd, tmp_name = tempfile.mkstemp(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)

        try:
            # Write and synchronize the temporary file before replacing the target.
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                write(handle)
                handle.flush()
                os.fsync(handle.fileno())

            # Atomically move the completed temporary file into its final location.
            tmp_path.replace(path)
        except BaseException:
            # Remove the incomplete temporary file, then preserve the original error.
            tmp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def write_json(path: Path, payload: Mapping[str, Any] | list[Any]) -> None:
        """
        Serialize a JSON payload to a file through a temporary file.

        Args:
            path (Path): Destination JSON file.
            payload (Mapping[str, Any] | list[Any]): JSON-serializable payload.

        Raises:
            OSError: If writing or replacing the file fails.
            TypeError: If the payload contains values that cannot be serialized as JSON.
            ValueError: If JSON serialization otherwise fails.
        """
        # Delegate serialization and replacement to the shared atomic writer.
        FileSystemService._atomic_write(
            path,
            lambda handle: json.dump(
                payload,
                handle,
                indent=2,
                ensure_ascii=False,
            ),
        )

    @staticmethod
    def write_jsonl(path: Path, rows: Iterable[str]) -> None:
        """
        Write rows as newline-delimited text through a temporary file.

        Args:
            path (Path): Destination JSON Lines file.
            rows (Iterable[str]): Serialized rows to write. A newline is
                appended to every row, including a row that already ends in one.

        Raises:
            OSError: If writing or replacing the destination file fails.
        """

        def write_rows(handle: TextIO) -> None:
            """
            Write all supplied rows to the temporary file handle.

            Args:
                handle (TextIO): Open text handle receiving the rows.
            """
            # Preserve row order and append exactly one newline after each row.
            for row in rows:
                handle.write(row + "\n")

        # Reuse the shared temporary-file and replacement behavior.
        FileSystemService._atomic_write(path, write_rows)

    @staticmethod
    def append_line(path: Path, line: str) -> None:
        """
        Append a single line to a file and flush it to disk.

        Opens the file in append mode, writes the line plus a newline, flushes
        the Python buffer, and calls `os.fsync` to ensure data reaches the
        storage device.

        Args:
            path (Path): Destination file path.
            line (str): String to append, without a trailing newline.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    @staticmethod
    def iter_lines(path: Path) -> Iterator[str]:
        """
        Iterate over non-empty lines in a text file.

        Args:
            path (Path): Path to the file to read.

        Yields:
            Iterator[str]: Each non-empty line with the trailing newline removed.
        """
        if not path.is_file():
            return
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield line.rstrip("\n")


class FileIO:
    """
    Read and write data using registered file-format handlers.

    Validates file extensions against a configured set of supported formats
    and delegates to the appropriate pandas reader/writer.
    """

    def __init__(self, supported_types: Iterable[str]) -> None:
        """
        Initialize the file I/O handler with supported file extensions.

        Args:
            supported_types (Iterable[str]): List of supported file extensions.
        """
        # Normalize extensions to lowercase so matching is case-insensitive.
        self._supported: set[str] = {file_type.lower() for file_type in supported_types}

    def _extension(self, path: Path) -> str:
        """
        Validate and return the lowercase file extension.

        Args:
            path (Path): File path to validate.

        Returns:
            str: The validated lowercase file extension without the leading dot.

        Raises:
            ValueError: If the path is a directory, has no extension, or
                the extension is not in the supported set.
        """
        # Reject directories early since they cannot be read as files.
        if path.is_dir():
            raise ValueError(f"Path is a directory, not a file: '{path}'")

        extension = path.suffix.lstrip(".").lower()
        if not extension:
            raise ValueError(f"Unable to determine file format for '{path}'")

        if extension not in self._supported:
            raise ValueError(
                f"Unsupported file type: '{extension}'. Supported types: {sorted(self._supported)}"
            )
        return extension

    def read(self, source_path: Path | str) -> pd.DataFrame:
        """
        Read a data file into a pandas DataFrame.

        Args:
            source_path (Path | str): Path to the source file.

        Returns:
            pd.DataFrame: DataFrame containing the file's data.

        Raises:
            FileNotFoundError: If the source file does not exist.
            ValueError: If the file extension is unsupported.
            Exception: Propagates any exception raised by the underlying reader.
        """
        path = Path(source_path)
        if not path.exists():
            raise FileNotFoundError(f"Source file not found: '{path}'")

        extension = self._extension(path)
        try:
            frame = READERS[extension](path)
        except Exception:
            logger.error("Failed to load data from '%s'.", path.name, exc_info=True)
            raise

        logger.info(
            "Loaded %d rows and %d columns from '%s'.",
            len(frame),
            len(frame.columns),
            path.name,
        )
        return frame

    def write(self, dataframe: pd.DataFrame, destination_path: Path | str) -> None:
        """
        Write a DataFrame to a file in the format implied by its extension.

        Args:
            dataframe (pd.DataFrame): DataFrame to write.
            destination_path (Path | str): Destination file path.

        Raises:
            ValueError: If the file extension is unsupported.
            Exception: Propagates any exception raised by the underlying writer.
        """
        path = Path(destination_path)
        extension = self._extension(path)

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            WRITERS[extension](dataframe, path)
        except Exception:
            logger.error("Failed to save file at '%s'.", path, exc_info=True)
            raise

        logger.info(
            "Saved %d rows to '%s' as %s.",
            len(dataframe),
            path,
            extension.upper(),
        )


class DataFrameConverter:
    """
    Utilities for normalizing and converting pandas DataFrames to HF Dataset.

    Handles missing-value normalization and NumPy array serialization to
    ensure compatibility with the Hugging Face `datasets` library.
    """

    @staticmethod
    def normalize_missing_values(dataframe: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize missing values and convert NumPy arrays to Python lists.

        The `datasets` library does not support `NaN` in object columns or
        NumPy arrays as scalar values. This method:
        1. Casts the entire DataFrame to `object` dtype.
        2. Replaces `NaN`/`None` with `None` (Python null) using `where`.
        3. Converts any NumPy arrays found in non-numeric columns to Python
           lists via `tolist()`.

        Args:
            dataframe (pd.DataFrame): Input DataFrame.

        Returns:
            pd.DataFrame: A new DataFrame with normalized missing values and no NumPy arrays.
        """
        # Identify non-numeric columns that may contain arrays or mixed types.
        non_numeric = [
            name for name, dtype in dataframe.dtypes.items() if not pd.api.types.is_numeric_dtype(dtype)
        ]

        # Cast to object dtype so missing values can be represented as None.
        normalized = dataframe.astype(object).where(dataframe.notna(), None)
        for name in non_numeric:
            series = normalized[name]
            if series.map(lambda cell: isinstance(cell, np.ndarray)).any():
                logger.info("Converting NumPy arrays to lists in column: %s", name)

                # Convert NumPy arrays to Python lists for serialization compatibility.
                normalized[name] = series.map(
                    lambda cell: cell.tolist() if isinstance(cell, np.ndarray) else cell
                )
        return normalized

    @classmethod
    def to_dataset(cls, dataframe: pd.DataFrame) -> Dataset:
        """
        Convert a pandas DataFrame to a Hugging Face Dataset.

        Args:
            dataframe (pd.DataFrame): The DataFrame to convert.

        Returns:
            Dataset: A Hugging Face `Dataset` instance.
        """
        dataset = Dataset.from_pandas(
            cls.normalize_missing_values(dataframe),
            preserve_index=False,
        )
        logger.info("Converted DataFrame with %d rows to Dataset.", len(dataset))
        return dataset
