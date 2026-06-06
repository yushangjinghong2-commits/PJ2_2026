from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    name: str
    channels: tuple[int, int, int] = (64, 128, 256)
    activation: str = "relu"
    use_batch_norm: bool = True
    dropout: float = 0.3
    num_classes: int = 10


def get_activation(name: str) -> Callable[[], nn.Module]:
    name = name.lower()
    if name == "relu":
        return lambda: nn.ReLU(inplace=True)
    if name == "leaky_relu":
        return lambda: nn.LeakyReLU(negative_slope=0.1, inplace=True)
    if name == "gelu":
        return nn.GELU
    raise ValueError(f"Unsupported activation: {name}")


def conv_block(
    in_channels: int,
    out_channels: int,
    activation: Callable[[], nn.Module],
    use_batch_norm: bool,
) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=not use_batch_norm)
    ]
    if use_batch_norm:
        layers.append(nn.BatchNorm2d(out_channels))
    layers.append(activation())
    return nn.Sequential(*layers)


class CifarCNN(nn.Module):
    """Compact CNN for CIFAR-10.

    The architecture intentionally includes the required task-1 components:
    Conv2d, pooling, activation functions, fully connected layers, plus
    BatchNorm/Dropout as optional optimization modules.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        c1, c2, c3 = config.channels
        activation = get_activation(config.activation)

        self.features = nn.Sequential(
            conv_block(3, c1, activation, config.use_batch_norm),
            conv_block(c1, c1, activation, config.use_batch_norm),
            nn.MaxPool2d(kernel_size=2, stride=2),
            conv_block(c1, c2, activation, config.use_batch_norm),
            conv_block(c2, c2, activation, config.use_batch_norm),
            nn.MaxPool2d(kernel_size=2, stride=2),
            conv_block(c2, c3, activation, config.use_batch_norm),
            conv_block(c3, c3, activation, config.use_batch_norm),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c3 * 4 * 4, 512),
            activation(),
            nn.Dropout(p=config.dropout),
            nn.Linear(512, config.num_classes),
        )
        self.apply(self._init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.01)
            nn.init.zeros_(module.bias)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


MODEL_CONFIGS: dict[str, ModelConfig] = {
    "small": ModelConfig(name="small", channels=(32, 64, 128), activation="relu", dropout=0.3),
    "baseline": ModelConfig(name="baseline", channels=(64, 128, 256), activation="relu", dropout=0.3),
    "wide": ModelConfig(name="wide", channels=(96, 192, 384), activation="relu", dropout=0.4),
    "leaky_relu": ModelConfig(name="leaky_relu", channels=(64, 128, 256), activation="leaky_relu", dropout=0.3),
    "no_batch_norm": ModelConfig(
        name="no_batch_norm",
        channels=(64, 128, 256),
        activation="relu",
        use_batch_norm=False,
        dropout=0.3,
    ),
}
