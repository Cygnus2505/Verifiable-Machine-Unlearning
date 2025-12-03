import json
import random
from pathlib import Path
from typing import Iterable, List, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np


DATA_ROOT = Path("verifiable-unlearning/data")
ARTIFACT_DIR = Path("test_model/artifacts")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def mnist_dataset():
    transform = transforms.Compose([transforms.ToTensor()])
    return datasets.MNIST(root=DATA_ROOT, train=True, download=True, transform=transform)


def load_mnist_subset(n_samples: int, seed: int) -> Tuple[Subset, List[int]]:
    """Return a deterministic MNIST subset and the chosen indices."""

    dataset = mnist_dataset()
    rng = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=rng)[:n_samples].tolist()
    subset = Subset(dataset, indices)
    return subset, indices


def load_mnist_by_indices(indices: List[int]) -> Subset:
    dataset = mnist_dataset()
    return Subset(dataset, indices)


class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


def train_model(model: nn.Module, loader: DataLoader, epochs: int, lr: float, device: str) -> None:
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(device)
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = (yb >= 5).float().unsqueeze(1).to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()


def evaluate(model: nn.Module, loader: DataLoader, device: str) -> float:
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).long().squeeze(1)
            y_bin = (yb >= 5).long()
            correct += (preds.cpu() == y_bin).sum().item()
            total += yb.size(0)
    return correct / max(total, 1)


def save_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2)


def load_json(path: Path):
    with path.open() as f:
        return json.load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
