"""Per-iteration training metrics, written to a CSV file and to TensorBoard."""

from __future__ import annotations

import csv
import os
from typing import TextIO

from torch.utils import tensorboard


class MetricsLogger:
    """Writes one row of training metrics per iteration to a CSV file and to TensorBoard.

    Eval metrics appear only on eval iterations, so a column can first show up after earlier rows
    were written. When that happens the CSV is rewritten with the wider header, and the earlier
    rows leave the new column empty. TensorBoard needs no such handling: every metric is its own
    scalar series, and a slash in the name (`loss/critic`, `validation/success_rate`) groups
    series into one section of the dashboard.

    Args:
        csv_path: Path of the CSV file, created on the first `log` call.
        tensorboard_directory: Directory for this run's TensorBoard event files. Point
            `tensorboard --logdir` at a parent directory to compare several runs.
    """

    def __init__(self, csv_path: str, tensorboard_directory: str) -> None:
        self._csv_path = csv_path
        self._column_names: list[str] = []
        self._rows: list[dict[str, float]] = []
        self._csv_file: TextIO | None = None
        self._csv_writer: csv.DictWriter[str] | None = None
        self._summary_writer = tensorboard.SummaryWriter(log_dir=tensorboard_directory)

    def log(self, metrics: dict[str, float]) -> None:
        """Appends one row of metrics to the CSV file and to TensorBoard.

        Args:
            metrics: Metric name to value. Must include `"iteration"`, which becomes the CSV's
                iteration column and the TensorBoard step.
        """
        new_column_names = [name for name in metrics if name not in self._column_names]
        self._rows.append(metrics)
        if new_column_names:
            self._column_names.extend(new_column_names)
            self._rewrite_csv()
        else:
            self._append_csv_row(metrics)

        iteration = int(metrics["iteration"])
        for metric_name, metric_value in metrics.items():
            if metric_name == "iteration":
                continue
            self._summary_writer.add_scalar(
                tag=metric_name, scalar_value=metric_value, global_step=iteration
            )
        # Flush every iteration so a TensorBoard viewing a remote run shows it without delay.
        self._summary_writer.flush()

    def resume(self, up_to_iteration: int) -> None:
        """Takes back the rows of an earlier launch, so a resumed run extends its CSV file.

        Rows after up_to_iteration are dropped: a run that stopped after its last checkpoint
        logged iterations that the resumed run plays again. TensorBoard needs nothing, since each
        launch writes its own event directory.

        Args:
            up_to_iteration: The checkpoint's last completed iteration.
        """
        if not os.path.isfile(self._csv_path):
            return
        with open(self._csv_path, newline="", encoding="utf-8") as csv_file:
            csv_reader = csv.DictReader(csv_file)
            column_names = list(csv_reader.fieldnames or [])
            # The iteration column stays an integer; every other cell was written from a float
            earlier_rows = [
                {
                    name: int(float(value)) if name == "iteration" else float(value)
                    for name, value in row.items()
                    if value != ""
                }
                for row in csv_reader
            ]
        self._column_names = column_names
        self._rows = [row for row in earlier_rows if row["iteration"] <= up_to_iteration]
        self._rewrite_csv()

    def log_config(self, config_yaml: str) -> None:
        """Records the run's full configuration on TensorBoard's Text tab.

        Args:
            config_yaml: The experiment configuration, serialized as YAML.
        """
        # Four-space indentation makes TensorBoard's Markdown renderer show the YAML verbatim.
        config_markdown = "\n".join("    " + line for line in config_yaml.splitlines())
        self._summary_writer.add_text(tag="config", text_string=config_markdown)

    def close(self) -> None:
        """Flushes and closes the CSV file and the TensorBoard writer."""
        self._close_csv()
        self._summary_writer.close()

    def _close_csv(self) -> None:
        """Closes the CSV file if it is open."""
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None

    def _rewrite_csv(self) -> None:
        """Rewrites the whole CSV file with the current columns and every row logged so far."""
        self._close_csv()
        os.makedirs(os.path.dirname(self._csv_path) or ".", exist_ok=True)
        self._csv_file = open(self._csv_path, "w", newline="", encoding="utf-8")
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self._column_names)
        self._csv_writer.writeheader()
        self._csv_writer.writerows(self._rows)
        self._csv_file.flush()

    def _append_csv_row(self, row: dict[str, float]) -> None:
        """Appends one row to the open CSV file.

        Args:
            row: Metric name to value, with no column the CSV header lacks.
        """
        self._csv_writer.writerow(row)
        self._csv_file.flush()
