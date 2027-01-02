"""learn_optimization_mlops 전 챕터 공용 경량 CNN/ResNet 모델 및 합성 데이터셋."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset


class TinyDefectCNN(nn.Module):
    """최적화·프루닝·증류·양자화·ONNX 실습 공용 경량 CNN (BatchNorm + Dropout 포함)."""

    def __init__(self, in_channels: int = 3, num_classes: int = 4, base_channels: int = 16) -> None:
        super().__init__()
        # BatchNorm이 직후에 오는 Conv2d는 평균 이동 효과가 BN에 흡수되므로
        # bias=False로 두어 불필요한 파라미터와 연산을 줄입니다.
        # 또한 양자화/autograd 호환을 위해 ReLU는 inplace=False로 설정합니다.
        self.features = nn.Sequential(
            # 블록 1: 입력 (B, 3, H, W) -> (B, 16, H/2, W/2)
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            # 블록 2: (B, 16, H/2, W/2) -> (B, 32, H/4, W/4)
            nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 2),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            # 블록 3: (B, 32, H/4, W/4) -> (B, 64, 1, 1) (Global Average Pooling)
            nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels * 4),
            nn.ReLU(inplace=False),
            # 입력 해상도가 달라져도 분류 헤드 입력 차원을 (B, 64, 1, 1)로 고정합니다.
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        # 분류 헤드: (B, 64, 1, 1) -> Flatten(B, 64) -> Dropout -> 클래스 로짓 (B, num_classes)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(base_channels * 4, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class _ResidualBlock(nn.Module):
    """입력과 출력을 더하는 기본 잔차(Residual) 블록."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        # 스킵 연결(out + x)을 성립시키기 위해 입출력 채널 수와 공간 해상도를 동일하게 유지합니다.
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        # 기울기가 지름길(skip connection)로 흐르게 해 깊은 망의 학습 안정성을 높입니다.
        return self.act(out + x)


class TinyResNetClassifier(nn.Module):
    """Teacher 모델 및 AMP/DDP/프로파일러 벤치마크용 경량 ResNet."""

    def __init__(self, in_channels: int = 3, num_classes: int = 4, channels: int = 32) -> None:
        super().__init__()
        # 초기 특징 추출 계층: 입력 채널(3)을 내부 채널(channels)로 확장합니다.
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=False),
        )
        self.layer1 = _ResidualBlock(channels)
        # 공간 해상도를 절반으로 줄여 연산량과 수용 영역(receptive field)을 조절합니다.
        self.pool = nn.MaxPool2d(2)
        self.layer2 = _ResidualBlock(channels)
        # 전역 평균 풀링 후 선형 분류기로 클래스별 로짓(B, num_classes)을 출력합니다.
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
    # 외부 데이터 다운로드 없이도 오프라인/CPU 환경에서 즉시 재현 가능하도록 전용 Generator 사용
    gen = torch.Generator().manual_seed(seed)
    # 배경 노이즈 텐서 형상: (샘플 수, RGB 3채널, 높이, 너비)
    images = torch.randn(n_samples, 3, image_size, image_size, generator=gen) * 0.25
    # 클래스를 균등하게 배정(0, 1, 2, 3 반복)하여 클래스 불균형 영향을 배제합니다.
    labels = torch.arange(n_samples, dtype=torch.long) % num_classes
    for i in range(n_samples):
        cls = int(labels[i].item())
        if cls == 0:
            # 클래스 0: R 채널 전체 밝기 상승 패턴
            images[i, 0, :, :] += 0.8
        elif cls == 1:
            # 클래스 1: G 채널 중앙 가로 띠(수평 스크래치 유사) 패턴
            images[i, 1, image_size // 3 : 2 * image_size // 3, :] += 1.0
        elif cls == 2:
            # 클래스 2: B 채널 중앙 세로 띠(수직 결함 유사) 패턴
            images[i, 2, :, image_size // 3 : 2 * image_size // 3] += 1.0
        else:
            # 클래스 3: 좌상단 사분면 전체 채널 밝기 상승(얼룩/블롭 유사) 패턴
            images[i, :, : image_size // 2, : image_size // 2] += 0.7
    return TensorDataset(images, labels)
