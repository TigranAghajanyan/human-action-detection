# Human Action Detection in Video

Detects what a person is doing in a video and shows the action with its confidence.
My diploma project in Software Engineering at the National Polytechnic University of Armenia (2025).

**[Watch the demo video](https://youtu.be/7hpRHmKLqCQ)**

![Example frames with detected actions](docs/demo.jpg)

## How it works

1. The pretrained **YOLO11 Pose** model finds 17 body keypoints for each person.
2. `features.py` turns the keypoints into **23 features**: joint angles, body proportions and the direction of each joint from the shoulders.
3. A small **PyTorch** neural network, trained for this project, classifies the features into one of 6 actions: hands up, hit, crouching, sitting, lying or standing.

The network has two hidden layers (64 and 32 neurons). It was trained on 12,592 pose samples extracted from video frames.

## Results

97.0% accuracy on 1,889 held-out samples (`python evaluate.py`):

| Action | Precision | Recall |
|---|---|---|
| hands up | 0.935 | 0.929 |
| hit | 0.935 | 0.945 |
| crouching | 1.000 | 0.977 |
| sitting | 0.993 | 0.991 |
| lying | 0.979 | 1.000 |
| standing | 0.987 | 0.991 |

Most mistakes are between "hands up" and "hit", where the arm positions are similar.

## Usage

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python detect.py my_video.mp4    # result: output/my_video_actions.mp4
python detect.py 0 --show        # webcam, press q to stop
python evaluate.py               # accuracy on the test split
python train.py                  # train a new classifier
```

The YOLO weights are downloaded automatically on the first run.

## Files

| File | Purpose |
|---|---|
| `detect.py` | Runs detection on a video or webcam |
| `features.py` | Calculates the 23 features from keypoints |
| `model.py` | Network definition and class names |
| `train.py`, `evaluate.py` | Training and testing |
| `extract_features.py` | Builds a feature dataset from image folders |
| `data/` | Pose features and the test split (no images) |

## Limitations

- The test samples come from the same recordings as the training samples, and neighboring video frames look alike. Accuracy on new people and places is likely to be lower.
- Each frame is classified separately, so the model sees poses, not movement over time.
- The "standing" class was trained on frames of a person walking.
- Speed was about 9 frames per second on an 8-thread CPU without a GPU.

## Possible next steps

- Test on people and places that are not in the training recordings
- Use a sequence of frames instead of a single frame
