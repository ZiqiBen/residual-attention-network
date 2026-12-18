import torch
from torch.utils.data import TensorDataset

from ran.data import LabelNoiseDataset


def test_label_noise_is_deterministic_and_changes_requested_count() -> None:
    images = torch.zeros(20, 3, 4, 4)
    labels = torch.arange(20) % 10
    base = TensorDataset(images, labels)
    first = LabelNoiseDataset(base, noise_rate=0.3, num_classes=10, seed=7)
    second = LabelNoiseDataset(base, noise_rate=0.3, num_classes=10, seed=7)
    assert first.noisy_labels == second.noisy_labels
    assert len(first.noisy_labels) == 6
    for index, new_label in first.noisy_labels.items():
        assert new_label != int(labels[index])
