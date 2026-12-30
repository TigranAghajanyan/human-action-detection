"""Build a feature CSV from images sorted into one folder per action.

  python extract_features.py frames/ data/my_features.csv

Folder names must match DATASET_LABELS in model.py.
"""
import argparse
from pathlib import Path

import cv2
import pandas as pd
from ultralytics import YOLO

from features import extract_features
from model import DATASET_LABELS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    pose = YOLO("yolo11n-pose.pt")
    rows = []
    for action in DATASET_LABELS:
        for path in sorted((args.frames / action).glob("*.jpg")):
            image = cv2.imread(str(path))
            if image is None:
                continue
            for person in pose(image, verbose=False)[0].keypoints.xy.cpu().numpy():
                if len(person) == 0:
                    continue
                features, valid = extract_features(person)
                if valid:
                    rows.append({**features, "action": action})
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f"{len(rows)} samples -> {args.output}")


if __name__ == "__main__":
    main()
