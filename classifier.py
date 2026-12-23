"""Heuristic vehicle-category classification helpers."""

import cv2
import numpy as np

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
