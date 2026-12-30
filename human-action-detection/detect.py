"""Detect actions in a video or webcam stream.

  python detect.py video.mp4            # writes output/video_actions.mp4
  python detect.py 0 --show             # webcam, press q to stop
"""
import argparse
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import imageio_ffmpeg
import torch
from ultralytics import YOLO

from features import extract_features
from model import CLASS_NAMES, DEFAULT_WEIGHTS, load_classifier

# COCO keypoint pairs and BGR colors
SKELETON = [
    ([(5, 6), (5, 11), (6, 12), (11, 12)], (255, 255, 0)),    # torso
    ([(5, 7), (7, 9), (6, 8), (8, 10)], (0, 255, 255)),       # arms
    ([(11, 13), (13, 15), (12, 14), (14, 16)], (255, 100, 255)),  # legs
    ([(0, 1), (0, 2), (1, 3), (2, 4)], (0, 255, 0)),          # head
]


def classify(classifier, keypoints):
    """Return (class name, probability), or None if too few keypoints are visible."""
    features, valid = extract_features(keypoints.copy())
    if not valid:
        return None
    x = torch.tensor([list(features.values())], dtype=torch.float32)
    if not torch.isfinite(x).all():
        return None
    with torch.no_grad():
        probabilities = torch.softmax(classifier(x), dim=1)[0]
    k = int(probabilities.argmax())
    return CLASS_NAMES[k], float(probabilities[k])


def draw_person(frame, box, keypoints):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    seen = [x > 0 or y > 0 for x, y in keypoints]
    points = [(int(x), int(y)) for x, y in keypoints]
    for pairs, color in SKELETON:
        for a, b in pairs:
            if seen[a] and seen[b]:
                cv2.line(frame, points[a], points[b], color, 3, cv2.LINE_AA)
    for point, visible in zip(points, seen):
        if visible:
            cv2.circle(frame, point, 5, (0, 255, 255), -1)


def draw_label(frame, text, x, y):
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
    x = max(0, min(x, frame.shape[1] - w - 12))
    y = max(y, h + 16)
    cv2.rectangle(frame, (x, y - h - 16), (x + w + 12, y), (255, 255, 255), -1)
    cv2.putText(frame, text, (x + 6, y - 8), font, scale, (0, 0, 255), thickness, cv2.LINE_AA)


def annotate(frame, pose, classifier, counts):
    result = pose(frame, verbose=False)[0]
    labels = []
    for box, keypoints in zip(result.boxes.xyxy.cpu().numpy(), result.keypoints.xy.cpu().numpy()):
        action = classify(classifier, keypoints)
        if action is None:
            continue
        counts[action[0]] += 1
        draw_person(frame, box, keypoints)
        labels.append((f"{action[0]}, {action[1]:.1%}", int(box[0]), int(box[1])))
    for label in labels:  # drawn last so nothing covers the text
        draw_label(frame, *label)
    return frame


def open_writer(path, width, height, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
         "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-crf", "20",
         "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="video path, or webcam number such as 0")
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--show", action="store_true", help="show a live window")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    args = parser.parse_args()

    webcam = args.source.isdigit()
    name = f"webcam{args.source}" if webcam else Path(args.source).stem
    output = args.output or Path("output") / f"{name}_actions.mp4"

    cap = cv2.VideoCapture(int(args.source) if webcam else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open: {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    pose, classifier = YOLO("yolo11n-pose.pt"), load_classifier(args.weights)

    counts, frames, writer = Counter(), 0, None
    try:
        while args.max_frames is None or frames < args.max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frame = annotate(frame, pose, classifier, counts)
            frames += 1
            if writer is None:
                writer = open_writer(output, frame.shape[1], frame.shape[0], fps)
            writer.stdin.write(frame.tobytes())
            if args.show:
                cv2.imshow("Action detection (q to stop)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer:
            writer.stdin.close()
            if writer.wait() != 0:
                raise SystemExit("ffmpeg failed to write the video")
        if args.show:
            cv2.destroyAllWindows()
    print(f"{frames} frames -> {output}")
    print(dict(counts.most_common()))


if __name__ == "__main__":
    main()
