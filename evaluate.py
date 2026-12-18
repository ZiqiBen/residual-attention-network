#!/usr/bin/env python3
"""Evaluate a trained checkpoint on the CIFAR-10 test set."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ran.data import make_loaders
from ran.engine import run_epoch, save_json, seed_everything, select_device
from ran.models import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--device")
    args = parser.parse_args()

    device = select_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = dict(checkpoint["config"])
    config["data_dir"] = args.data_dir
    seed_everything(int(config["seed"]))
    _, _, test_loader = make_loaders(config)
    model = build_model(
        config["model"],
        width=int(config.get("width", 32)),
        modules_per_stage=int(config.get("modules_per_stage", 1)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    metrics = run_epoch(model, test_loader, nn.CrossEntropyLoss(), device)
    result = {
        "test_loss": metrics["loss"],
        "test_accuracy": metrics["accuracy"],
        "checkpoint": str(args.checkpoint),
        "best_val_accuracy": checkpoint["best_val_accuracy"],
        "parameter_count": checkpoint["parameter_count"],
    }
    output = args.checkpoint.parent / "test_metrics.json"
    save_json(output, result)
    print(f"test_accuracy={metrics['accuracy']:.4f} test_loss={metrics['loss']:.4f}")
    print(f"saved {output}")


if __name__ == "__main__":
    main()
