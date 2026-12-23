"""Lightweight IoU-based object tracker."""

import numpy as np
import torch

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
