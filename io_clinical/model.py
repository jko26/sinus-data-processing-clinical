from __future__ import annotations

import torch.nn as nn
from torchvision.models import ResNet34_Weights, resnet34


def build_resnet34_io(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Binary (or k-class) head on ImageNet-pretrained ResNet34."""
    weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
    m = resnet34(weights=weights)
    in_f = m.fc.in_features
    m.fc = nn.Linear(in_f, num_classes)
    return m
