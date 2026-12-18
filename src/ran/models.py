"""Compact Residual Attention Network models for CIFAR-sized images."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


class PreActBlock(nn.Module):
    """Two-convolution pre-activation residual block."""

    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.projection = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
            if stride != 1 or in_channels != out_channels
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        activated = F.relu(self.bn1(x), inplace=False)
        shortcut = self.projection(activated) if self.projection is not None else x
        out = self.conv1(activated)
        out = self.conv2(F.relu(self.bn2(out), inplace=False))
        return out + shortcut


class MaskBranch(nn.Module):
    """Bottom-up/top-down soft-mask branch with multi-scale skip connections."""

    def __init__(self, channels: int, depth: int) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("mask depth must be at least 1")
        self.down_blocks = nn.ModuleList(
            [PreActBlock(channels, channels) for _ in range(depth)]
        )
        self.skip_blocks = nn.ModuleList(
            [PreActBlock(channels, channels) for _ in range(depth)]
        )
        self.bottleneck = PreActBlock(channels, channels)
        self.up_blocks = nn.ModuleList(
            [PreActBlock(channels, channels) for _ in range(depth)]
        )
        self.head = nn.Sequential(
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        skips: list[torch.Tensor] = []
        for skip_block, down_block in zip(self.skip_blocks, self.down_blocks):
            skips.append(skip_block(out))
            out = F.max_pool2d(out, kernel_size=2, stride=2)
            out = down_block(out)

        out = self.bottleneck(out)
        for skip, up_block in zip(reversed(skips), self.up_blocks):
            out = F.interpolate(
                out, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            out = up_block(out + skip)
        return self.head(out)


class AttentionModule(nn.Module):
    """Attention module with the paper's residual or naive gating rule."""

    def __init__(
        self,
        channels: int,
        mask_depth: int,
        residual_attention: bool = True,
        trunk_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.pre = PreActBlock(channels, channels)
        self.trunk = nn.Sequential(
            *[PreActBlock(channels, channels) for _ in range(trunk_blocks)]
        )
        self.mask = MaskBranch(channels, mask_depth)
        self.post = PreActBlock(channels, channels)
        self.residual_attention = residual_attention
        self.last_mask: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.pre(x)
        trunk = self.trunk(features)
        mask = self.mask(features)
        self.last_mask = mask.detach()
        gated = (1.0 + mask) * trunk if self.residual_attention else mask * trunk
        return self.post(gated)


@dataclass(frozen=True)
class ModelConfig:
    width: int = 32
    modules_per_stage: int = 1
    num_classes: int = 10


def _initialize_module(module: nn.Module) -> None:
    """Apply the same initialization policy to every comparison model."""
    for layer in module.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)


class ResidualAttentionNet(nn.Module):
    """Compute-aware three-stage Residual Attention Network for CIFAR."""

    def __init__(
        self,
        config: ModelConfig,
        residual_attention: bool = True,
    ) -> None:
        super().__init__()
        width = config.width
        self.stem = nn.Conv2d(3, width, kernel_size=3, padding=1, bias=False)
        self.stage1 = self._attention_stage(
            width, config.modules_per_stage, mask_depth=2, residual=residual_attention
        )
        self.transition1 = PreActBlock(width, width * 2, stride=2)
        self.stage2 = self._attention_stage(
            width * 2,
            config.modules_per_stage,
            mask_depth=2,
            residual=residual_attention,
        )
        self.transition2 = PreActBlock(width * 2, width * 4, stride=2)
        self.stage3 = self._attention_stage(
            width * 4,
            config.modules_per_stage,
            mask_depth=1,
            residual=residual_attention,
        )
        self.tail = nn.Sequential(
            PreActBlock(width * 4, width * 4),
            PreActBlock(width * 4, width * 4),
        )
        self.final_bn = nn.BatchNorm2d(width * 4)
        self.classifier = nn.Linear(width * 4, config.num_classes)
        _initialize_module(self)

    @staticmethod
    def _attention_stage(
        channels: int, count: int, mask_depth: int, residual: bool
    ) -> nn.Sequential:
        return nn.Sequential(
            *[
                AttentionModule(
                    channels, mask_depth=mask_depth, residual_attention=residual
                )
                for _ in range(count)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stage1(self.stem(x))
        out = self.stage2(self.transition1(out))
        out = self.stage3(self.transition2(out))
        out = self.tail(out)
        out = F.relu(self.final_bn(out), inplace=False)
        out = F.adaptive_avg_pool2d(out, output_size=1).flatten(1)
        return self.classifier(out)


class ResidualBaseline(nn.Module):
    """Residual classifier trained with the identical experimental pipeline."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        width = config.width
        blocks_per_stage = 3 + 3 * config.modules_per_stage
        self.stem = nn.Conv2d(3, width, kernel_size=3, padding=1, bias=False)
        self.stage1 = self._stage(width, width, blocks_per_stage, stride=1)
        self.stage2 = self._stage(width, width * 2, blocks_per_stage, stride=2)
        self.stage3 = self._stage(width * 2, width * 4, blocks_per_stage, stride=2)
        self.final_bn = nn.BatchNorm2d(width * 4)
        self.classifier = nn.Linear(width * 4, config.num_classes)
        _initialize_module(self)

    @staticmethod
    def _stage(
        in_channels: int, out_channels: int, count: int, stride: int
    ) -> nn.Sequential:
        blocks = [PreActBlock(in_channels, out_channels, stride=stride)]
        blocks.extend(PreActBlock(out_channels, out_channels) for _ in range(count - 1))
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stage1(self.stem(x))
        out = self.stage2(out)
        out = self.stage3(out)
        out = F.relu(self.final_bn(out), inplace=False)
        out = F.adaptive_avg_pool2d(out, output_size=1).flatten(1)
        return self.classifier(out)


def build_model(
    name: str,
    width: int = 32,
    modules_per_stage: int = 1,
    num_classes: int = 10,
) -> nn.Module:
    config = ModelConfig(
        width=width, modules_per_stage=modules_per_stage, num_classes=num_classes
    )
    if name == "attention":
        return ResidualAttentionNet(config, residual_attention=True)
    if name == "naive_attention":
        return ResidualAttentionNet(config, residual_attention=False)
    if name == "baseline":
        return ResidualBaseline(config)
    raise ValueError(f"unknown model {name!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
