#!/usr/bin/env python3
"""Plot comparable learning curves from one or more metrics CSV files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for path in args.metrics:
        with path.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        epochs = [int(row["epoch"]) for row in rows]
        label = path.parent.name
        axes[0].plot(epochs, [float(row["train_loss"]) for row in rows], label=f"{label} train")
        axes[0].plot(epochs, [float(row["val_loss"]) for row in rows], linestyle="--", label=f"{label} val")
        axes[1].plot(epochs, [float(row["train_accuracy"]) for row in rows], label=f"{label} train")
        axes[1].plot(epochs, [float(row["val_accuracy"]) for row in rows], linestyle="--", label=f"{label} val")

    axes[0].set(title="Cross-entropy loss", xlabel="Epoch", ylabel="Loss")
    axes[1].set(title="Classification accuracy", xlabel="Epoch", ylabel="Accuracy")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, bbox_inches="tight")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
