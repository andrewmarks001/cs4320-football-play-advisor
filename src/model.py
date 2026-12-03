
import torch
from torch import nn


class FormationCNN(nn.Module):

    def __init__(self, num_offense=5, num_defense=5):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((14, 14))
        )

        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 14 * 14, 128),
            nn.ReLU(),
            nn.Dropout(0.25)
        )

        self.offense_head = nn.Linear(128, num_offense)
        self.defense_head = nn.Linear(128, num_defense)

    def forward(self, x):
        x = self.features(x)
        x = self.shared(x)

        return self.offense_head(x), self.defense_head(x)
