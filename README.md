# Vehicle Detection and Classification System

A Python computer-vision project that processes traffic video, detects vehicle objects, tracks detections across frames, and assigns one of three broad vehicle categories: **Two-Wheeler**, **Three-Wheeler**, or **Four-Wheeler**.

## Current Pipeline

1. Read an input video with OpenCV.
2. Run a COCO-pretrained Faster R-CNN detector from TorchVision.
3. Filter detections to vehicle-related COCO classes and apply a minimum-area filter.
4. Associate detections across frames using a lightweight IoU-based tracker.
5. Assign a vehicle category using image and bounding-box heuristics.
6. Draw bounding boxes and labels and write an annotated MP4 output.

The script also contains a GAFormerNet-style appearance/geometry attention model definition and an optional weights-loading path. **The current checked-in inference path uses the heuristic fallback**; trained GAFormerNet weights are not included, and the model-based tracklet inference section is unfinished.

## Technologies

- Python
- PyTorch and TorchVision
- OpenCV
- NumPy

## Repository Files

- `main.py` — video pipeline, detector setup, and command-line interface
- `tracker.py` — reusable IoU-based vehicle tracking
- `classifier.py` — heuristic vehicle-category classification
- `requirements.txt` — Python package dependencies
- `.gitignore` — excludes local environments, generated videos, caches, and model weights
- `VID-20260212-WA0001.mp4` — sample input video

## Project Structure

```text
Vehicle-Detection-and-Classification/
├── main.py          # Video processing and detector orchestration
├── tracker.py       # IoU-based tracking logic
├── classifier.py   # Heuristic vehicle classification
├── requirements.txt
├── .gitignore
└── VID-20260212-WA0001.mp4
```

The tracking and classification logic live in separate modules so they can be reviewed and maintained independently of the video-processing entry point.

## Setup

Use Python 3 and create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

- Windows: `.venv\\Scripts\\activate`
- macOS/Linux: `source .venv/bin/activate`

Install a compatible PyTorch and TorchVision pair for your operating system and CPU/CUDA setup using the official selector: https://pytorch.org/get-started/locally/

Then install the remaining project dependencies:

```bash
pip install -r requirements.txt
```

## Run Locally

The script now uses the sample video in the repository by default and writes the annotated result to `outputs/annotated.mp4`. The output folder is created automatically.

Run with the sample video:

```bash
python main.py
```

Provide your own input and output paths when needed:

```bash
python main.py --input path/to/traffic.mp4 --output outputs/result.mp4
```

Use quotes around paths that contain spaces. The script checks that the input exists and that OpenCV can create the output video before processing.

## Important Limitations

- Vehicle subcategory labels are produced by a heuristic, not a validated trained classifier in the current default run.
- Detection quality depends on the pretrained detector, video conditions, and configured thresholds.
- The optional GAFormerNet weights path is not a ready-to-use trained model workflow yet.

## Author

**Rajya Lakshmi Kollipara**
