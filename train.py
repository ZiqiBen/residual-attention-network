#!/usr/bin/env python3
"""Train a CIFAR residual-attention experiment from a JSON config."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ran.data import make_loaders
from ran.engine import append_metrics, run_epoch, save_json, seed_everything, select_device
from ran.models import build_model, count_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.seed is not None:
        config["seed"] = args.seed
    seed = int(config["seed"])
    seed_everything(seed)
    device = select_device(args.device)

    run_name = f"{config['experiment_name']}_seed{seed}"
    run_dir = ROOT / config.get("output_dir", "runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / "config.json", config)

    train_loader, val_loader, _ = make_loaders(config)
    model = build_model(
        config["model"],
        width=int(config.get("width", 32)),
        modules_per_stage=int(config.get("modules_per_stage", 1)),
    ).to(device)
    parameter_count = count_parameters(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(config["learning_rate"]),
        momentum=float(config.get("momentum", 0.9)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[int(value) for value in config.get("milestones", [])],
        gamma=float(config.get("gamma", 0.1)),
    )

    print(f"run={run_name} device={device} parameters={parameter_count:,}")
    best_accuracy = -1.0
    max_train = config.get("max_train_batches")
    max_eval = config.get("max_eval_batches")
    for epoch in range(1, int(config["epochs"]) + 1):
        started = time.perf_counter()
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            max_batches=int(max_train) if max_train is not None else None,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            max_batches=int(max_eval) if max_eval is not None else None,
        )
        elapsed = time.perf_counter() - started
        row = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "seconds": elapsed,
        }
        append_metrics(run_dir / "metrics.csv", row)
        print(
            f"epoch={epoch:03d} train_acc={train_metrics['accuracy']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} seconds={elapsed:.1f}"
        )
        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy = val_metrics["accuracy"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "best_val_accuracy": best_accuracy,
                    "parameter_count": parameter_count,
                },
                run_dir / "best.pt",
            )
        scheduler.step()

    save_json(
        run_dir / "summary.json",
        {
            "best_val_accuracy": best_accuracy,
            "parameter_count": parameter_count,
            "device": str(device),
        },
    )


if __name__ == "__main__":
    main()
