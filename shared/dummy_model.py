"""Book 4 (learn_optimization_mlops) 전 챕터 공용 경량 CNN/ResNet 모델 및 합성 데이터셋."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset


class TinyDefectCNN(nn.Module):
    """최적화·프루닝·증류·양자화·ONNX 실습 공용 경량 CNN (BatchNorm + Dropout 포함)."""

    def __init__(self, in_channels: int = 3, num_classes: int = 4, base_channels: int = 16) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(base_channels * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + x)


class TinyResNetClassifier(nn.Module):
    """Teacher 모델 및 AMP/DDP/프로파일러 벤치마크용 경량 ResNet."""

    def __init__(self, in_channels: int = 3, num_classes: int = 4, channels: int = 32) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=False),
        )
        self.layer1 = _ResidualBlock(channels)
        self.pool = nn.MaxPool2d(2)
        self.layer2 = _ResidualBlock(channels)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(channels, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.pool(x)
        x = self.layer2(x)
        return self.head(x)


def make_opt_dataset(
    n_samples: int = 128,
    image_size: int = 32,
    num_classes: int = 4,
    seed: int = 42,
) -> TensorDataset:
    """클래스별 패턴 신호가 포함된 결정론적 합성 제조 이미지 TensorDataset을 생성합니다."""
    gen = torch.Generator().manual_seed(seed)
    images = torch.randn(n_samples, 3, image_size, image_size, generator=gen) * 0.25
    labels = torch.arange(n_samples, dtype=torch.long) % num_classes
    for i in range(n_samples):
        cls = int(labels[i].item())
        if cls == 0:
            images[i, 0, :, :] += 0.8
        elif cls == 1:
            images[i, 1, image_size // 3 : 2 * image_size // 3, :] += 1.0
        elif cls == 2:
            images[i, 2, :, image_size // 3 : 2 * image_size // 3] += 1.0
        else:
            images[i, :, : image_size // 2, : image_size // 2] += 0.7
    return TensorDataset(images, labels)
