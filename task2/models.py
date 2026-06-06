from __future__ import annotations

import torch
from torch import nn


def init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Conv2d):
        nn.init.xavier_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.xavier_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def conv_relu(in_channels: int, out_channels: int, use_bn: bool) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=not use_bn)
    ]
    if use_bn:
        layers.append(nn.BatchNorm2d(out_channels))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class VGG_A(nn.Module):
    """VGG-A adapted to CIFAR-10 images of size 32 x 32."""

    def __init__(self, num_classes: int = 10, use_bn: bool = False):
        super().__init__()
        self.features = nn.Sequential(
            conv_relu(3, 64, use_bn),
            nn.MaxPool2d(kernel_size=2, stride=2),
            conv_relu(64, 128, use_bn),
            nn.MaxPool2d(kernel_size=2, stride=2),
            conv_relu(128, 256, use_bn),
            conv_relu(256, 256, use_bn),
            nn.MaxPool2d(kernel_size=2, stride=2),
            conv_relu(256, 512, use_bn),
            conv_relu(512, 512, use_bn),
            nn.MaxPool2d(kernel_size=2, stride=2),
            conv_relu(512, 512, use_bn),
            conv_relu(512, 512, use_bn),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )
        self.apply(init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class VGG_A_BatchNorm(VGG_A):
    def __init__(self, num_classes: int = 10):
        super().__init__(num_classes=num_classes, use_bn=True)


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def build_model(name: str) -> nn.Module:
    if name == "vgg_a":
        return VGG_A(use_bn=False)
    if name == "vgg_a_bn":
        return VGG_A_BatchNorm()
    raise ValueError(f"Unknown model: {name}")
