# Imports
import importlib
import logging
import os
import sys
from importlib import metadata
from typing import Any
from warnings import filterwarnings

from dotenv import load_dotenv

from src.core.exceptions import ConfigurationError, EnvironmentSetupError

# Initialize the module-level logger
logger: logging.Logger = logging.getLogger(__name__)


def configure_process_environment() -> None:
    """
    Configure environment variables and warning filters for the pipeline.

    Sets defaults for tokenizer parallelism and Hugging Face transfer settings,
    and suppresses known deprecation and future warnings that are not relevant.
    """
    # Load environment variables from .env file if present
    load_dotenv()

    # Set default tokenizer parallelism to false to avoid fork-related warnings.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    # Enable high-performance mode for Hugging Face XET transfers.
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

    # Suppress FutureWarning categories globally for this process.
    filterwarnings("ignore", category=FutureWarning)

    # Suppress specific deprecation warnings about CUDA/cudnn/mps/mkldnn checks.
    filterwarnings(
        "ignore",
        message=r"'has_(cuda|cudnn|mps|mkldnn)' is deprecated",
        category=UserWarning,
    )


def import_unsloth() -> None:
    """
    Import the unsloth package or raise an environment setup error.

    Raises:
        EnvironmentSetupError: If unsloth cannot be imported.
    """
    try:
        importlib.import_module("unsloth")
    except (ImportError, NotImplementedError) as exc:
        raise EnvironmentSetupError(
            f"Unsloth could not be imported ({exc}). Install the 'train' extra on a CUDA machine."
        ) from exc


class SecretResolver:
    """
    Resolves required secrets and environment variables.

    Reads values from the environment and normalizes them by stripping
    surrounding whitespace.
    """

    def resolve(self, name: str) -> str | None:
        """
        Resolve a single environment variable by name.

        Args:
            name (str): The environment variable name to resolve.

        Returns:
            str | None: The stripped value if present and non-empty, otherwise None.
        """
        # Retrieve the value from the environment.
        value = os.getenv(name)
        if value is None or not value.strip():
            return None
        return value.strip()

    def require_all(self, names: list[str]) -> dict[str, str]:
        """
        Resolve multiple required environment variables and fails if any are missing.

        Args:
            names (list[str]): A list of environment variable names that must be present.

        Returns:
            dict[str, str]: A mapping of resolved secret names to their values.

        Raises:
            ConfigurationError: If one or more required variables are missing or empty.
        """
        # Resolve every requested name into a dictionary.
        resolved = {name: self.resolve(name) for name in names}

        # Collect missing names in sorted order for deterministic error output.
        missing = sorted(name for name, value in resolved.items() if value is None)

        if missing:
            raise ConfigurationError(
                f"Missing required secret(s)/environment variable(s): "
                f"{', '.join(missing)}. "
                "Set them in the environment (see .env.example) or disable "
                "the provider."
            )

        # Return only the names that were successfully resolved.
        return {name: value for name, value in resolved.items() if value is not None}


class RuntimeEnvironment:
    """
    Reports runtime environment details for training and inference.

    Collects version information for key packages, inspects CUDA GPU properties
    when available, logs the results, and optionally raises an error if no GPU
    is detected.
    """

    @staticmethod
    def _package_version(name: str) -> str:
        """
        Return the installed version of a package or a not-installed marker.

        Args:
            name (str): The distribution package name to query.

        Returns:
            str: The package version string, or "not installed" if the
                package cannot be found.
        """
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return "not installed"

    def report(self, *, require_gpu: bool = True) -> list[str]:
        """
        Build and log a runtime environment report.

        Builds a list of informational strings covering Python, PyTorch, Transformers,
        TRL, GPU, and BF16 support. Each line is logged at the info level. If `require_gpu`
        is true and no CUDA GPU is available, an `EnvironmentSetupError` is raised.

        Args:
            require_gpu (bool): Whether to raise an error when no CUDA GPU is detected.

        Returns:
            list[str]: The list of formatted report lines.

        Raises:
            EnvironmentSetupError: If `require_gpu` is true and no CUDA GPU is available.
        """
        # Assemble static package version lines.
        lines = [
            f"Python       : {sys.version.split()[0]}",
            f"PyTorch      : {self._package_version('torch')}",
            f"Transformers : {self._package_version('transformers')}",
            f"TRL          : {self._package_version('trl')}",
        ]

        # Attempt to import torch and inspect GPU properties.
        gpu_available = False
        try:
            torch = importlib.import_module("torch")
            gpu_available = bool(torch.cuda.is_available())

            if gpu_available:
                props = torch.cuda.get_device_properties(0)
                lines.append(
                    f"GPU          : {props.name} ({props.total_memory / 1024**3:.1f} GiB)",
                )
                lines.append(f"BF16 support : {self._bf16_supported(torch)}")
        except ImportError:
            logger.warning("PyTorch is not installed; GPU details unavailable.")

        # Log each report line individually for traceability.
        for line in lines:
            logger.info("Runtime environment | %s", line)

        # Enforce GPU requirement when requested.
        if require_gpu and not gpu_available:
            raise EnvironmentSetupError(
                "No CUDA GPU detected. Please ensure you are running on a "
                "machine with a CUDA-capable GPU and the appropriate drivers "
                "installed.",
            )

        return lines

    @staticmethod
    def _bf16_supported(torch: Any) -> bool:
        """
        Determine whether BF16 is supported on the current GPU.

        Args:
            torch (Any): The imported torch module.

        Returns:
            bool: True if BF16 is supported, False otherwise.
        """
        try:
            return bool(importlib.import_module("unsloth").is_bf16_supported())
        except (ImportError, AttributeError, NotImplementedError):
            return bool(torch.cuda.is_bf16_supported())
