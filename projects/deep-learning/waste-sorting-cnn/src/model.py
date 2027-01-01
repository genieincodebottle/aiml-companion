"""The CNN. Four convolution blocks find features, two dense layers decide."""
import torch
from torch import nn

from src.settings import CLASSES, IMAGE_SIZE


class WasteCNN(nn.Module):
    """Takes a batch of 3 x 128 x 128 photos and returns six scores per photo."""

    def __init__(self, dropout=0.0):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1, in 3 x 128 x 128, out 16 x 64 x 64
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2, out 32 x 32 x 32
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3, out 64 x 16 x 16
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 4, out 128 x 8 x 8
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                       # 128 x 8 x 8 becomes 8,192 numbers
            nn.Dropout(dropout),
            nn.Linear(128 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, len(CLASSES)),       # one score per class
        )

    def forward(self, images):
        return self.classifier(self.features(images))


def count_weights(model):
    """How many numbers training can change."""
    return sum(weights.numel() for weights in model.parameters())


def print_shapes(model):
    """Send one blank photo through the model and print the shape after each layer."""
    photo = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    print(f"{'layer':<12}{'output shape':<22}{'weights':>10}")
    print(f"{'input':<12}{'x'.join(map(str, photo.shape[1:])):<22}{0:>10,}")
    for layer in [*model.features, *model.classifier]:
        photo = layer(photo)
        shape = "x".join(str(size) for size in photo.shape[1:])
        print(f"{type(layer).__name__:<12}{shape:<22}{count_weights(layer):>10,}")
    print(f"{'total':<12}{'':<22}{count_weights(model):>10,}")
