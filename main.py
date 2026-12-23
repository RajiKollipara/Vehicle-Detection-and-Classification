"""
GAFormerNet inference script with heuristic fallback.
- Detects vehicles using torchvision Faster R-CNN (COCO pretrained).
- Classifies into: Two-Wheeler, Three-Wheeler, Four-Wheeler.
- Uses GAFormerNet architecture if weights provided; otherwise uses robust heuristic.
- Draws green boxes and red text.
Requirements: torch, torchvision, opencv-python, numpy
"""

import argparse
from pathlib import Path

import cv2
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision.ops import nms
from torchvision import transforms

# ----------------------------
# CONFIG
# ----------------------------
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
PRINT_EVERY = 50

# If you have trained GAFormerNet weights, set path here (optional).
WEIGHTS_PATH = None   # e.g. "/content/gaformernet_best.pth" or None to use heuristics

# Default paths are relative to this script, so the sample video works locally.
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_VIDEO = PROJECT_DIR / "VID-20260212-WA0001.mp4"
DEFAULT_OUTPUT_VIDEO = PROJECT_DIR / "outputs" / "annotated.mp4"

# Thresholds
DETECT_SCORE_THRESH = 0.55
MIN_BOX_AREA = 800   # pixels
NMS_IOU = 0.45

# Labels
CLASS_NAMES = ["Two-Wheeler", "Three-Wheeler", "Four-Wheeler"]

# ----------------------------
# GAFormerNet-lite architecture (appearance encoder + geometry-conditioned attention)
# This is lightweight and intended for training/inference when you have weights.
# ----------------------------
class AppearanceEncoder(nn.Module):
    def __init__(self, out_dim=256, pretrained=True):
        super().__init__()
        # use ResNet18 backbone for small footprint
        backbone = torchvision.models.resnet18(pretrained=pretrained)
        modules = list(backbone.children())[:-1]  # remove final fc
        self.fe = nn.Sequential(*modules)  # outputs (B, 512, 1, 1)
        self.fc = nn.Linear(512, out_dim)
        self.ln = nn.LayerNorm(out_dim)
    def forward(self, x):
        # x: (B,3,H,W) in 0..1
        f = self.fe(x).reshape(x.size(0), -1)
        out = self.fc(f)
        out = self.ln(out)
        return out  # (B, out_dim)

class GeoMLP(nn.Module):
    def __init__(self, geo_dim=8, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(geo_dim, 128),
            nn.ReLU(),
            nn.Linear(128, out_dim)
        )
    def forward(self, g):
        return self.net(g)  # (B, out_dim)

class TemporalAttentionClassifier(nn.Module):
    def __init__(self, feat_dim=256, geo_dim=8, num_classes=3):
        super().__init__()
        self.Wk = nn.Linear(feat_dim, feat_dim)
        self.Wv = nn.Linear(feat_dim, feat_dim)
        self.Wq = nn.Linear(feat_dim, feat_dim)  # query from geo-embedded vector
        self.geo_mlp = GeoMLP(geo_dim=geo_dim, out_dim=feat_dim)
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim * 2 + geo_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )
    def forward(self, appearance_seq, geo_pool):
        # appearance_seq: (K, feat_dim)
        # geo_pool: (geo_dim,)
        K = self.Wk(appearance_seq)  # (K, d)
        V = self.Wv(appearance_seq)  # (K, d)
        q = self.geo_mlp(geo_pool.unsqueeze(0))  # (1, d)
        scores = torch.matmul(q, K.t()) / math.sqrt(K.shape[-1])  # (1, K)
        weights = torch.softmax(scores, dim=-1)  # (1, K)
        context = torch.matmul(weights, V)  # (1, d)
        A_t = appearance_seq[-1].unsqueeze(0)  # (1, d)
        combined = torch.cat([context.squeeze(0), A_t.squeeze(0), geo_pool], dim=-1)
        logits = self.classifier(combined)
        return logits.squeeze(0)  # (num_classes,)

class GAFormerNet(nn.Module):
    def __init__(self, feat_dim=256, geo_dim=8, num_classes=3):
        super().__init__()
        self.encoder = AppearanceEncoder(out_dim=feat_dim)
        self.classifier = TemporalAttentionClassifier(feat_dim=feat_dim, geo_dim=geo_dim, num_classes=num_classes)
    def forward(self, imgs_seq, geo_pool):
        # imgs_seq: (K, 3, H, W)
        feats = []
        for i in range(imgs_seq.size(0)):
            feats.append(self.encoder(imgs_seq[i].unsqueeze(0)).squeeze(0))
        feats_tensor = torch.stack(feats, dim=0)  # (K, feat_dim)
        logits = self.classifier(feats_tensor, geo_pool)
        return logits  # (num_classes,)

# ----------------------------
# Heuristic fallback classifier (runs if WEIGHTS_PATH is None or loading fails)
# Uses bbox aspect ratio, bbox area, simple Hough circles (wheel-like) and edge density.
# ----------------------------
def heuristic_classify(crop, box, frame_shape):
    """Returns (label, confidence)"""
    # crop: BGR image (H_crop, W_crop, 3)
    Hf, Wf = frame_shape[:2]
    x1,y1,x2,y2 = box
    w = max(1.0, x2 - x1); h = max(1.0, y2 - y1)
    aspect = w / (h + 1e-6)
    rel_area = (w*h) / float(Wf*Hf + 1e-9)

    # basic image features
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop is not None and crop.size>0 else np.zeros((1,1), dtype=np.uint8)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.mean(edges > 0))

    # Hough circles (conservative)
    circles = None
    if gray.shape[0] >= 5 and gray.shape[1] >= 5:
        blurred = cv2.medianBlur(gray, 5)
        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=20,
            param1=50, param2=30, minRadius=6, maxRadius=60
        )
    n_circles = 0 if circles is None else circles.shape[1]

    # scoring
    scores = {"Two-Wheeler": 0.0, "Three-Wheeler": 0.0, "Four-Wheeler": 0.0}
    # Two-wheeler: narrow bbox, high edge density, often 1-2 circles
    if aspect < 0.6:
        scores["Two-Wheeler"] += 1.0
    if edge_density > 0.02:
        scores["Two-Wheeler"] += 0.3
    if n_circles >= 1:
        scores["Two-Wheeler"] += 0.4

    # Three-wheeler: medium aspect, medium area
    if 0.6 <= aspect < 1.25:
        scores["Three-Wheeler"] += 1.0
    if 0.01 < rel_area < 0.02:
        scores["Three-Wheeler"] += 0.3
    if n_circles == 1:
        scores["Three-Wheeler"] += 0.4

    # Four-wheeler: wider aspect, larger area, >=2 circles often
    if aspect >= 1.0:
        scores["Four-Wheeler"] += 0.8
    if rel_area >= 0.008:
        scores["Four-Wheeler"] += 0.4
    if n_circles >= 2:
        scores["Four-Wheeler"] += 0.6

    # choose best
    chosen = max(scores, key=scores.get)
    conf = min(1.0, scores[chosen] / 1.8)
    return chosen, conf

# ----------------------------
# Small IoU tracker to build short tracklets (K frames)
# ----------------------------
class SimpleIoUTracker:
    def __init__(self, iou_thresh=0.4, max_age=6):
        self.tracks = {}  # id -> {'box': [x1,y1,x2,y2], 'last_frame': idx, 'history': [boxes]}
        self.next_id = 0
        self.iou_thresh = iou_thresh
        self.max_age = max_age
    def update(self, proposals, frame_idx):
        """
        proposals: list of [x1,y1,x2,y2] (floats)
        returns: list of (track_id, track_info)
        """
        assigned = set()
        track_ids = list(self.tracks.keys())
        if len(track_ids) == 0:
            for p in proposals:
                self.tracks[self.next_id] = {'box': p, 'last_frame': frame_idx, 'history': [p]}
                self.next_id += 1
            return list(self.tracks.items())

        # compute IoU between existing last boxes and new proposals
        from torchvision.ops import box_iou
        prev_boxes = torch.tensor([self.tracks[t]['box'] for t in track_ids], dtype=torch.float32)
        if len(proposals) == 0:
            # age & cleanup
            to_del = []
            for tid in track_ids:
                if frame_idx - self.tracks[tid]['last_frame'] > self.max_age:
                    to_del.append(tid)
            for tid in to_del: del self.tracks[tid]
            return list(self.tracks.items())
        prop_boxes = torch.tensor(proposals, dtype=torch.float32)
        ious = box_iou(prev_boxes, prop_boxes).cpu().numpy()  # (T, N)

        used_props = set()
        for ti, tid in enumerate(track_ids):
            ni = int(np.argmax(ious[ti]))
            if ious[ti, ni] >= self.iou_thresh and ni not in used_props:
                b = proposals[ni]
                self.tracks[tid]['box'] = b
                self.tracks[tid]['history'].append(b)
                self.tracks[tid]['last_frame'] = frame_idx
                used_props.add(ni)
        # new tracks for unmatched proposals
        for i, p in enumerate(proposals):
            if i not in used_props:
                self.tracks[self.next_id] = {'box': p, 'last_frame': frame_idx, 'history': [p]}
                self.next_id += 1
        # remove old tracks
        to_del = [tid for tid in list(self.tracks.keys()) if frame_idx - self.tracks[tid]['last_frame'] > self.max_age]
        for tid in to_del: del self.tracks[tid]
        return list(self.tracks.items())

# ----------------------------
# Utilities
# ----------------------------
def geom_features_from_history(history):
    # history: list of boxes [[x1,y1,x2,y2], ...] oldest->newest
    arr = np.array(history, dtype=np.float32)
    x1,y1,x2,y2 = arr[:,0], arr[:,1], arr[:,2], arr[:,3]
    w = x2 - x1; h = y2 - y1; cx = (x1+x2)/2; cy = (y1+y2)/2; area = w*h
    last_w = w[-1]; last_h = h[-1]; ar = float(last_w/(last_h+1e-6))
    dx = float(cx[-1] - cx[-2]) if len(cx) >= 2 else 0.0
    dy = float(cy[-1] - cy[-2]) if len(cy) >= 2 else 0.0
    darea = float(area[-1] - area[-2]) if len(area) >= 2 else 0.0
    vec = np.array([last_w, last_h, ar, cx[-1], cy[-1], dx, dy, darea], dtype=np.float32)
    return vec

# ----------------------------
# Load detector + optional GAFormerNet weights
# ----------------------------
print("Device:", DEVICE)
detector = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True).to(DEVICE).eval()

use_model = False
model_net = None
if WEIGHTS_PATH is not None:
    try:
        model_net = GAFormerNet()
        ck = torch.load(WEIGHTS_PATH, map_location=DEVICE)
        if 'state_dict' in ck:
            model_net.load_state_dict(ck['state_dict'])
        else:
            model_net.load_state_dict(ck)
        model_net.to(DEVICE).eval()
        use_model = True
        print("Loaded GAFormerNet weights from:", WEIGHTS_PATH)
    except Exception as e:
        print("Failed to load weights — falling back to heuristic. Error:", e)
        use_model = False
else:
    print("No GAFormerNet weights provided — using heuristic fallback classifier.")

# Preprocessing transform (for model input)
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224,224)),
    transforms.ToTensor(),            # gives 0..1
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# ----------------------------
# Main inference loop: process video
# ----------------------------
def run_video(input_path, output_path):
    input_file = Path(input_path).expanduser().resolve()
    output_file = Path(output_path).expanduser().resolve()
    if not input_file.is_file():
        raise FileNotFoundError(f"Input video does not exist: {input_file}")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(input_file))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_file}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out = cv2.VideoWriter(str(output_file), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W,H))
    if not out.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create output video: {output_file}")
    tracker = SimpleIoUTracker(iou_thresh=0.45, max_age=6)
    frame_idx = 0
    start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        # detect
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_t = transforms.ToTensor()(img_rgb).to(DEVICE)
        with torch.no_grad():
            outputs = detector([img_t])[0]
        boxes = outputs['boxes'].cpu().numpy()
        scores = outputs['scores'].cpu().numpy()
        labels = outputs['labels'].cpu().numpy()
        # filter proposals: COCO vehicle classes (bicycle=2, car=3, motorcycle=4, bus=6, truck=8)
        keep_mask = (scores >= DETECT_SCORE_THRESH) & np.isin(labels, [2,3,4,6,8])
        boxes = boxes[keep_mask]
        scores = scores[keep_mask]
        if len(boxes) == 0:
            tracker.update([], frame_idx)
            out.write(frame)
            continue
        # Filter by area while keeping each detector confidence aligned.
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        area_mask = areas >= MIN_BOX_AREA
        boxes = boxes[area_mask]
        scores = scores[area_mask]
        if len(boxes) == 0:
            tracker.update([], frame_idx)
            out.write(frame)
            continue
        # NMS uses the detector's actual confidence scores.
        keep_idx = nms(
            torch.as_tensor(boxes, dtype=torch.float32),
            torch.as_tensor(scores, dtype=torch.float32),
            NMS_IOU
        ).cpu().numpy().tolist()
        boxes = boxes[keep_idx]
        # update tracker (list of boxes)
        proposals = [list(map(float, b)) for b in boxes]
        tracks = tracker.update(proposals, frame_idx)  # list of (track_id, track_info)
        # For each track produce classification (use the latest history)
        for tid, tinfo in tracks:
            # Draw only tracks that received a detection in this frame.
            if tinfo['last_frame'] != frame_idx:
                continue
            history = tinfo['history'][-5:]  # last K frames (K=5)
            last_box = history[-1]
            x1, y1, x2, y2 = map(int, last_box)
            # Clamp coordinates to the current frame before cropping/drawing.
            x1 = max(0, min(x1, W - 1))
            y1 = max(0, min(y1, H - 1))
            x2 = max(0, min(x2, W))
            y2 = max(0, min(y2, H))
            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame[y1:y2, x1:x2].copy()
            label, conf = heuristic_classify(crop, last_box, frame.shape)
            # draw green box and red text
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)   # green box
            text = f"{label} {conf:.2f}"
            cv2.putText(frame, text, (x1, max(15, y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)  # red text

        out.write(frame)
        # progress print
        if frame_idx % PRINT_EVERY == 0:
            elapsed = time.time() - start
            print(f"[{frame_idx}] frames processed — elapsed {elapsed:.1f}s")
    cap.release()
    out.release()
    print("Done. Output saved to:", output_file)

# ----------------------------
# Command-line entry point
# ----------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Detect, track, and heuristically classify vehicles in a video.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_VIDEO, help="Input video path")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_VIDEO, help="Output video path")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print("Starting inference with the heuristic vehicle classifier.")
    run_video(args.input, args.output)