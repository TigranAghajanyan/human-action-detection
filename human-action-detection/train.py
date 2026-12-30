"""Train the classifier on the pose features: python train.py"""
import argparse

import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from model import DATASET_LABELS, ROOT, ActionClassifier


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=ROOT / "data" / "pose_features.csv")
    parser.add_argument("--out", default=ROOT / "models" / "new_classifier.pth")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    data = pd.read_csv(args.data)
    x = torch.tensor(data.drop(columns="action").fillna(0).values, dtype=torch.float32)
    y = torch.tensor(data["action"].map(DATASET_LABELS.index).values)

    # 70% train, 15% validation, 15% test
    rest, test = train_test_split(range(len(y)), test_size=0.15, random_state=args.seed)
    train, val = train_test_split(rest, test_size=0.15 / 0.85, random_state=args.seed)

    model = ActionClassifier()
    loader = DataLoader(TensorDataset(x[train], y[train]), batch_size=32, shuffle=True)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(args.epochs):
        model.train()
        for features, labels in loader:
            optimizer.zero_grad()
            loss_fn(model(features), labels).backward()
            optimizer.step()
        print(f"Epoch {epoch + 1}/{args.epochs}, validation accuracy: {accuracy(model, x[val], y[val]):.2%}")

    print(f"Test accuracy: {accuracy(model, x[test], y[test]):.2%}")
    torch.save(model.state_dict(), args.out)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
