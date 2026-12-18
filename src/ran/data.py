"""Dataset construction and deterministic label-noise utilities."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


class LabelNoiseDataset(Dataset):
    """Apply deterministic symmetric label noise without changing images."""

    def __init__(
        self,
        dataset: Dataset,
        noise_rate: float,
        num_classes: int,
        seed: int,
    ) -> None:
        if not 0.0 <= noise_rate < 1.0:
            raise ValueError("noise_rate must be in [0, 1)")
        self.dataset = dataset
        rng = np.random.default_rng(seed)
        self.noisy_labels: dict[int, int] = {}
        noisy_count = int(round(noise_rate * len(dataset)))
        for index in rng.choice(len(dataset), size=noisy_count, replace=False):
            _, original = dataset[int(index)]
            offset = int(rng.integers(1, num_classes))
            self.noisy_labels[int(index)] = (int(original) + offset) % num_classes

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        image, label = self.dataset[index]
        return image, self.noisy_labels.get(index, label)


def _cifar_transforms() -> tuple[Callable, Callable]:
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)]
    )
    return train_transform, eval_transform


def _worker_seed(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed + worker_id)


def make_loaders(config: dict) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_transform, eval_transform = _cifar_transforms()
    seed = int(config["seed"])
    generator = torch.Generator().manual_seed(seed)
    dataset_name = config.get("dataset", "cifar10")

    if dataset_name == "fake":
        train_augmented = datasets.FakeData(
            size=int(config.get("fake_train_size", 64)),
            image_size=(3, 32, 32),
            num_classes=10,
            transform=train_transform,
            random_offset=0,
        )
        train_plain = datasets.FakeData(
            size=len(train_augmented),
            image_size=(3, 32, 32),
            num_classes=10,
            transform=eval_transform,
            random_offset=0,
        )
        test_set = datasets.FakeData(
            size=int(config.get("fake_test_size", 32)),
            image_size=(3, 32, 32),
            num_classes=10,
            transform=eval_transform,
            random_offset=10_000,
        )
    elif dataset_name == "cifar10":
        data_dir = config.get("data_dir", "data")
        train_augmented = datasets.CIFAR10(
            data_dir, train=True, download=True, transform=train_transform
        )
        train_plain = datasets.CIFAR10(
            data_dir, train=True, download=True, transform=eval_transform
        )
        test_set = datasets.CIFAR10(
            data_dir, train=False, download=True, transform=eval_transform
        )
    else:
        raise ValueError(f"unsupported dataset {dataset_name!r}")

    indices = torch.randperm(len(train_augmented), generator=generator).tolist()
    val_size = min(int(config.get("val_size", 5000)), len(indices) // 2)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]
    train_set: Dataset = Subset(train_augmented, train_indices)
    val_set: Dataset = Subset(train_plain, val_indices)

    noise_rate = float(config.get("label_noise", 0.0))
    if noise_rate > 0:
        train_set = LabelNoiseDataset(train_set, noise_rate, num_classes=10, seed=seed)

    loader_args = {
        "batch_size": int(config.get("batch_size", 128)),
        "num_workers": int(config.get("num_workers", 4)),
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": _worker_seed,
        "persistent_workers": int(config.get("num_workers", 4)) > 0,
    }
    train_loader = DataLoader(
        train_set, shuffle=True, generator=generator, **loader_args
    )
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    test_loader = DataLoader(test_set, shuffle=False, **loader_args)
    return train_loader, val_loader, test_loader
