import torch.nn as nn


class SimpleCNN(nn.Module):
    """Simple 3-block CNN for CIFAR-10 (roughly follows the architecture in Zhang et al.)"""

    def __init__(self, num_classes=10, dropout=0.5):
        super().__init__()
        # tried a 4th conv block (512 channels) but it was slower to train and didn't actually help the random-label memorization -- keeping 3 blocks
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        # after 3 maxpool(2) on 32x32 input: 32 -> 16 -> 8 -> 4, so 256*4*4
        self.classifier = nn.Sequential(
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        return self.classifier(x)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
