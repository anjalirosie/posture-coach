"""Synthetic sitting person seen by a laptop webcam (front view), with ground truth.

Each simulated person gets their own body proportions and seat position, which is why
personal calibration matters. Posture is controlled by three numbers:
  slouch in [0, 1]: head sinks and comes forward, shoulders drop and round
  lean in [-1, 1]:  sideways lean (one shoulder lower, head shifted)
  turn in [-1, 1]:  head turned to look at something (NOT bad posture: a distractor)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .keypoints import IDX

LABELS = ["good", "slouch", "lean"]


@dataclass
class Person:
    shoulder: float      # shoulder width (image fraction)
    neck: float          # nose height above shoulders, in shoulder widths
    head: float          # ear-to-ear distance, in shoulder widths
    torso: float         # shoulders-to-hips height, in shoulder widths
    cx: float            # where they sit horizontally
    cy: float            # shoulder height in the image

    @staticmethod
    def random(rng):
        return Person(shoulder=rng.uniform(0.28, 0.45), neck=rng.uniform(0.55, 0.85),
                      head=rng.uniform(0.32, 0.45), torso=rng.uniform(1.0, 1.35),
                      cx=rng.uniform(0.4, 0.6), cy=rng.uniform(0.62, 0.75))


def keypoints(person: Person, slouch=0.0, lean=0.0, turn=0.0, rng=None, noise=0.006, hip_visible=True):
    """(7, 3) keypoints [x, y, visibility] for a given posture."""
    s = person.shoulder * (1 - 0.08 * slouch)         # rounded shoulders look narrower
    cx, cy = person.cx, person.cy + 0.07 * slouch * person.shoulder / 0.35   # shoulders drop
    tilt = 0.18 * lean
    ls = np.array([cx + s / 2, cy + tilt * s / 2])     # person's left = image right (mirror)
    rs = np.array([cx - s / 2, cy - tilt * s / 2])
    mid = (ls + rs) / 2
    neck = person.neck * (1 - 0.45 * slouch)            # head sinks
    head = person.head * (1 + 0.22 * slouch)            # and comes forward (looks bigger)
    head_x = mid[0] + 0.25 * lean * s + 0.12 * turn * s
    nose = np.array([head_x + 0.18 * turn * s, mid[1] - neck * s])
    ear_y = nose[1] + 0.08 * s
    ear_w = head * s * (1 - 0.35 * abs(turn))           # turning the head narrows the ear span
    le, re = np.array([head_x + ear_w / 2, ear_y]), np.array([head_x - ear_w / 2, ear_y])
    hip_y = cy + person.torso * person.shoulder * (1 - 0.2 * slouch) + 0.0
    lh, rh = np.array([cx + 0.35 * s, hip_y]), np.array([cx - 0.35 * s, hip_y])
    pts = np.array([nose, le, re, ls, rs, lh, rh])
    vis = np.ones(7)
    if not hip_visible:                                 # laptop cams often cut off at the desk
        vis[IDX["left_hip"]] = vis[IDX["right_hip"]] = 0.1
    if rng is not None:
        pts = pts + rng.normal(0, noise, pts.shape)
    return np.column_stack([pts, vis])


def label_of(slouch, lean):
    if slouch >= 0.45:
        return 1
    if abs(lean) >= 0.45:
        return 2
    return 0


def random_sample(rng, person=None):
    """One labelled frame with a random posture (including head turns as distractors)."""
    person = person or Person.random(rng)
    kind = rng.choice(3, p=[0.5, 0.3, 0.2])
    if kind == 0:
        slouch, lean = rng.uniform(0, 0.3), rng.uniform(-0.3, 0.3)
    elif kind == 1:
        slouch, lean = rng.uniform(0.5, 1.0), rng.uniform(-0.3, 0.3)
    else:
        slouch, lean = rng.uniform(0, 0.3), rng.choice([-1, 1]) * rng.uniform(0.5, 1.0)
    turn = rng.uniform(-1, 1) if rng.random() < 0.3 else 0.0
    kp = keypoints(person, slouch, lean, turn, rng, hip_visible=rng.random() < 0.6)
    return kp, label_of(slouch, lean)


def study_session(rng, minutes=30, fps=2, person=None):
    """A study session as a time series: long stretches of one posture, gradual
    drifting into a slouch, quick glances away, and brief 'reaching' moments.
    Returns (person, keypoints (T, 7, 3), labels (T,))."""
    person = person or Person.random(rng)
    T = int(minutes * 60 * fps)
    slouch, lean, turn = np.zeros(T), np.zeros(T), np.zeros(T)
    t = 0
    while t < T:
        dur = int(rng.uniform(1, 5) * 60 * fps)          # 1-5 minute phases
        kind = rng.choice(["good", "slouch", "lean"], p=[0.5, 0.35, 0.15])
        seg = slice(t, min(T, t + dur))
        n = seg.stop - seg.start
        if kind == "slouch":                              # sink gradually over ~40 s
            ramp = np.clip(np.arange(n) / (40 * fps), 0, 1)
            slouch[seg] = ramp * rng.uniform(0.6, 1.0)
        elif kind == "lean":
            lean[seg] = rng.choice([-1, 1]) * rng.uniform(0.55, 0.9)
        else:
            slouch[seg] = rng.uniform(0, 0.25)
        t += dur
    for _ in range(int(minutes * 1.5)):                   # short glances away (2-6 s)
        a = int(rng.integers(T)); turn[a:a + int(rng.uniform(2, 6) * fps)] = rng.choice([-1, 1]) * rng.uniform(0.5, 1)
    for _ in range(int(minutes * 0.5)):                   # brief lean-in to read (3-8 s)
        a = int(rng.integers(T)); slouch[a:a + int(rng.uniform(3, 8) * fps)] = 0.7
    kps = np.array([keypoints(person, slouch[i], lean[i], turn[i], rng, hip_visible=False) for i in range(T)])
    labels = np.array([label_of(slouch[i], lean[i]) for i in range(T)])
    return person, kps, labels, slouch
