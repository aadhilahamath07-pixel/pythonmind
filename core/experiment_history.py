"""Append per-epoch metrics to an experiment-specific CSV file."""
import csv
from pathlib import Path

FIELDS = (
    "experiment",
    "epoch",
    "train_loss",
    "train_accuracy",
    "validation_loss",
    "validation_accuracy",
)


def append_epoch(experiment, epoch, train_loss, train_accuracy,
                 validation_loss, validation_accuracy):
    """Persist one completed epoch; unavailable metrics are written as blanks."""
    output = Path("reports") / f"{experiment.lower().replace(' ', '_')}_training_history.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output.exists() or output.stat().st_size == 0
    row = {
        "experiment": experiment,
        "epoch": epoch,
        "train_loss": f"{train_loss:.6f}" if train_loss is not None else "",
        "train_accuracy": f"{train_accuracy:.4f}" if train_accuracy is not None else "",
        "validation_loss": f"{validation_loss:.6f}" if validation_loss is not None else "",
        "validation_accuracy": f"{validation_accuracy:.4f}" if validation_accuracy is not None else "",
    }
    with output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
