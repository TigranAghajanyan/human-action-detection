"""The action classifier and its class names."""
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "models" / "action_classifier.pth"

# Folder/label names in the dataset, in class order, and the English name shown on video
DATASET_LABELS = ["dzerqery_ver", "harvats", "kzats", "nstats", "parkats", "qaylel"]
CLASS_NAMES = ["hands up", "hit", "crouching", "sitting", "lying", "standing"]


class ActionClassifier(nn.Module):
    def __init__(self, input_size=23, num_classes=6):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.network(x)


def load_classifier(path=DEFAULT_WEIGHTS):
    model = ActionClassifier()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()
