"""Turn keypoints into posture features that don't depend on where you sit.

Everything is measured in units of SHOULDER WIDTH, so moving closer to or further
from the camera (which scales the whole body in the image) doesn't change the features.

Front-facing webcam, so what does slouching look like?
  * neck_height:  the head sinks toward the shoulders (nose-to-shoulder-line distance shrinks)
  * ear_height:   same idea using the ears (more stable than the nose when you look down)
  * head_size:    the head comes forward, so it looks bigger relative to the shoulders
  * shoulder_tilt: one shoulder lower than the other (leaning sideways)
  * head_offset:  head shifted sideways relative to the shoulder midpoint
  * torso_height: the trunk folds, so shoulders drop toward the hips (when hips are visible)
"""
from __future__ import annotations

import numpy as np

from .keypoints import IDX

FEATURES = ["neck_height", "ear_height", "head_size", "shoulder_tilt", "head_offset", "torso_height"]


def features(kp: np.ndarray, min_visibility=0.5):
    """(7, 3) keypoints -> feature vector (6,), or None if the shoulders aren't visible."""
    p = kp[:, :2]
    vis = kp[:, 2]
    ls, rs = p[IDX["left_shoulder"]], p[IDX["right_shoulder"]]
    if vis[IDX["left_shoulder"]] < min_visibility or vis[IDX["right_shoulder"]] < min_visibility:
        return None
    width = np.linalg.norm(ls - rs)
    if width < 1e-3:
        return None
    mid = (ls + rs) / 2
    ears = (p[IDX["left_ear"]] + p[IDX["right_ear"]]) / 2
    nose = p[IDX["nose"]]
    hips = (p[IDX["left_hip"]] + p[IDX["right_hip"]]) / 2
    hips_visible = min(vis[IDX["left_hip"]], vis[IDX["right_hip"]]) >= min_visibility
    return np.array([
        (mid[1] - nose[1]) / width,                          # y points down: bigger = head higher
        (mid[1] - ears[1]) / width,
        np.linalg.norm(p[IDX["left_ear"]] - p[IDX["right_ear"]]) / width,
        (ls[1] - rs[1]) / width,
        (nose[0] - mid[0]) / width,
        (hips[1] - mid[1]) / width if hips_visible else np.nan,
    ])


class Baseline:
    """Personal calibration: average features over a few seconds of sitting up straight.
    People differ (long necks, broad shoulders), so we judge CHANGES from YOUR upright
    posture rather than absolute numbers."""

    def __init__(self):
        self.samples = []

    def add(self, f):
        if f is not None:
            self.samples.append(f)

    @property
    def ready(self):
        return len(self.samples) >= 10

    def mean(self):
        return np.nanmean(np.array(self.samples), axis=0)

    def relative(self, f):
        d = f - self.mean()
        return np.nan_to_num(d, nan=0.0)        # missing hips -> "no change" for that feature


def model_input(rel):
    """Classifier input from calibrated features.

    A linear model can't learn "too far left OR too far right is bad" from a signed
    number: that needs a V-shaped boundary. Adding the absolute value of the sideways
    features turns it into something a straight line can separate.
    """
    rel = np.atleast_2d(rel)
    return np.hstack([rel, np.abs(rel[:, 3:5])])
