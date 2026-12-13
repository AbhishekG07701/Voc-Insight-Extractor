# Imports
import json
import sys

from src.config.finetuning import FineTuningConfig
from src.core.constants import INNER_WIDTH, TEXT_WIDTH

# Banner Layout Constants
TOP_BORDER: str = f"╔{'═' * INNER_WIDTH}╗"  # Top boundary line using Unicode box-drawing characters.
MID_BORDER: str = f"╠{'═' * INNER_WIDTH}╣"  # Middle separator line using Unicode box-drawing characters.
BOTTOM_BORDER: str = f"╚{'═' * INNER_WIDTH}╝"  # Bottom boundary line using Unicode box-drawing characters.


class ConsoleReporter:
    """
    Renders console banners for training runs.

    Provides methods for rendering bordered banners, displaying training
    configuration information, and reporting experiment-mode warnings.
    """

    @staticmethod
    def format_row(text: str = "") -> str:
        """
        Format a single row of text within the banner boundaries.

        Text longer than the configured text width is truncated so
        that every row fits inside the banner frame.

        Args:
            text: Text to place inside the row.

        Returns:
            str: The formatted row including border characters and padding.
        """
        # Truncate long text to fit within TEXT_WIDTH.
        content = text if len(text) <= TEXT_WIDTH else text[: TEXT_WIDTH - 3] + "..."

        # Pad the content to the fixed text width and wrap with border characters.
        return f"║ {content:<{TEXT_WIDTH}} ║"

    def banner(
        self,
        title: str,
        body: list[str] | None = None,
        color: str | None = None,
    ) -> None:
        """
        Render and print a banner to standard output.

        Constructs lines from the top border, title row, optional middle border
        and body rows, and bottom border. Joins them with newlines, applies an
        ANSI color code if provided, and writes the result to stdout.

        Args:
            title (str): The text displayed in the banner's title row.
            body (list[str] | None): Optional list of body lines displayed below the title.
            color (str | None): Optional ANSI color code string applied to the whole banner.
        """
        # Assemble the top border and title row.
        lines = [TOP_BORDER, self.format_row(title)]

        # Add body rows if provided, separated by a middle border.
        if body:
            lines.append(MID_BORDER)
            lines.extend(self.format_row(line) for line in body)

        # Close the banner with the bottom border.
        lines.append(BOTTOM_BORDER)

        # Join all lines into a single output block.
        output = "\n".join(lines)

        # Wrap the output in ANSI escape codes when a color is specified.
        if color:
            output = f"\033[{color}m{output}\033[0m"

        # Write to stdout and flush to ensure immediate display.
        sys.stdout.write(output + "\n")
        sys.stdout.flush()

    def training_header(self, config: FineTuningConfig) -> None:
        """
        Print the fine-tuning training header and experiment warning.

        Displays a banner containing the base model ID. If experiment mode
        is active, displays a yellow banner with serialized training overrides
        and a note about running without the experiment flag.

        Args:
            config (FineTuningConfig): Fine-tuning configuration containing model and experiment settings.
        """
        # Render the main fine-tuning header with the base model identifier.
        self.banner(
            f"FINE-TUNING :: {config.lora.base_model_id}",
            color="1;36",
        )

        # If experiment mode is enabled, show the overrides and a caution note.
        if config.is_experiment:
            overrides = json.dumps(
                config.experiment.training_overrides,
                indent=2,
                default=str,
            ).splitlines()

            self.banner(
                "WARNING: EXPERIMENT MODE ACTIVE",
                body=[
                    *overrides,
                    "",
                    "Run without --experiment for a real training run.",
                ],
                color="1;33",
            )
