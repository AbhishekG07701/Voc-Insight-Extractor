# Imports
import gc
import importlib
import logging
from typing import Any

# Initialize the module-level logger
logger: logging.Logger = logging.getLogger(__name__)


def _torch_or_none() -> Any | None:
    """
    Imports PyTorch if available, otherwise return None.

    Attempts to import the `torch` module lazily so that code paths which do
    not require GPU support remain functional when PyTorch is not installed.

    Returns:
        Any: The `torch` module if available.
    """
    try:
        return importlib.import_module("torch")
    except ImportError:
        return None


class GPUMemoryManager:
    """
    Monitors and manages GPU memory for CUDA-enabled environments.

    Provides methods to log current CUDA memory usage, reset peak memory
    statistics, clear the CUDA memory cache, and detect CUDA out-of-memory
    exceptions.
    """

    def log_usage(self, stage: str) -> None:
        """
        Log current GPU memory usage for a named processing stage.

        Args:
            stage (str): Human-readable label identifying the processing stage
                included in the log message.
        """
        torch = _torch_or_none()
        if torch is None or not torch.cuda.is_available():
            return

        gib = 1024**3
        logger.info(
            "[GPU] %s: allocated=%.2f GiB | peak=%.2f GiB | total=%.2f GiB",
            stage,
            torch.cuda.memory_allocated() / gib,
            torch.cuda.max_memory_allocated() / gib,
            torch.cuda.get_device_properties(0).total_memory / gib,
        )

    def reset_peak_stats(self) -> None:
        """
        Reset PyTorch CUDA peak memory statistics.
        """
        torch = _torch_or_none()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def release(self) -> None:
        """
        Release GPU memory caches and run Python garbage collection.

        Performs garbage collection, clears the CUDA memory cache, collects
        inter-process CUDA memory, and logs completion.
        """
        gc.collect()

        # Clear CUDA caches only when torch and CUDA are available.
        torch = _torch_or_none()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        logger.info("GPU memory cache has been cleared.")

    def is_out_of_memory(self, error: BaseException) -> bool:
        """
        Determine whether an exception is a CUDA out-of-memory error.

        Args:
            error (BaseException): The exception to inspect.

        Returns:
            bool: `True` if the error is a `torch.cuda.OutOfMemoryError` and
                PyTorch CUDA is available otherwise `False`.
        """
        torch = _torch_or_none()
        return torch is not None and isinstance(error, torch.cuda.OutOfMemoryError)


class TrainerResourceCleaner:
    """
    Releases references to trainer resources to free memory.

    Deallocates optimizer, learning rate scheduler, dataloader, and accelerator
    references on a trainer object to free memory.
    """

    def release(self, trainer: Any | None) -> None:
        """
        Deallocate memory held by a trainer instance.

        Nulls out references to optimizers, schedulers, dataloaders, and
        accelerator state so that garbage collection can reclaim the
        associated memory.

        Args:
            trainer (Any | None): The trainer object to clean up.
        """
        if trainer is None:
            return

        try:
            # Detach optimizer and scheduler references from the trainer.
            trainer.optimizer = None
            trainer.lr_scheduler = None

            # Detach references held by the callback handler.
            trainer.callback_handler.optimizer = None
            trainer.callback_handler.lr_scheduler = None
            trainer.callback_handler.train_dataloader = None
            trainer.callback_handler.eval_dataloader = None

            # Free accelerator-backed memory.
            trainer.accelerator.free_memory()
            logger.info("Trainer resources successfully deallocated.")

        except Exception:
            logger.warning("Trainer resources could not be fully released.", exc_info=True)
