"""The 7 body keypoints we use, in MediaPipe Pose's numbering.

MediaPipe returns 33 landmarks with x, y in [0, 1] (image fractions, y pointing DOWN)
and a visibility score. For sitting at a desk, the upper body is all we need.
"""
from __future__ import annotations

import numpy as np

MP_INDEX = {"nose": 0, "left_ear": 7, "right_ear": 8, "left_shoulder": 11,
            "right_shoulder": 12, "left_hip": 23, "right_hip": 24}
NAMES = list(MP_INDEX)
IDX = {n: i for i, n in enumerate(NAMES)}


def from_mediapipe(landmarks) -> np.ndarray:
    """MediaPipe landmark list -> (7, 3) array of x, y, visibility."""
    return np.array([[landmarks[i].x, landmarks[i].y, getattr(landmarks[i], "visibility", 1.0)]
                     for i in MP_INDEX.values()], dtype=float)
