"""Measure the classifier on the saved test split: python evaluate.py"""
import argparse

import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix

from model import CLASS_NAMES, DEFAULT_WEIGHTS, ROOT, load_classifier


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=ROOT / "data" / "test.csv")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    args = parser.parse_args()

    data = pd.read_csv(args.data, header=None).fillna(0)
    x = torch.tensor(data.iloc[:, :-1].values, dtype=torch.float32)
    y = data.iloc[:, -1].astype(int).values
    with torch.no_grad():
        predicted = load_classifier(args.weights)(x).argmax(1).numpy()

    print(f"Accuracy: {(predicted == y).mean():.2%} on {len(y)} samples\n")
    print(classification_report(y, predicted, target_names=CLASS_NAMES, digits=3))
    print("Confusion matrix (rows: true, columns: predicted)")
    print(confusion_matrix(y, predicted))


if __name__ == "__main__":
    main()
