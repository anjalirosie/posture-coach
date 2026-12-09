"""Build datasets of simulated people, with or without personal calibration."""
from __future__ import annotations

import numpy as np

from .features import Baseline, features, model_input
from .simulate import Person, keypoints, random_sample


def calibrate(person, rng, n=20):
    b = Baseline()
    for _ in range(n):   # "sit up straight for 10 seconds" (with natural wobble)
        b.add(features(keypoints(person, rng.uniform(0, 0.1), rng.uniform(-0.1, 0.1), 0, rng,
                                 hip_visible=rng.random() < 0.6)))
    return b


def make_dataset(n_people, frames_per_person, seed, calibrated=True):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n_people):
        person = Person.random(rng)
        base = calibrate(person, rng)
        for _ in range(frames_per_person):
            kp, label = random_sample(rng, person)
            f = features(kp)
            if f is None:
                continue
            X.append(base.relative(f) if calibrated else np.nan_to_num(f, nan=0.0))
            y.append(label)
    return model_input(np.array(X)), np.array(y)
