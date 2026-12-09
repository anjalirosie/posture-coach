"""Train the posture classifier and score it. Prints the README tables and saves
models/posture_classifier.json (used by the live webcam app).

Run:  python evaluate.py
"""
from __future__ import annotations

import numpy as np

from posture.classifier import SoftmaxRegression
from posture.evaluation import score
from posture.features import FEATURES
from posture.training import make_dataset


def per_frame():
    print("## Per-frame accuracy on 100 NEW simulated people (good / slouch / lean)")
    results = {}
    for name, cal in [("no calibration", False), ("personal calibration", True)]:
        Xtr, ytr = make_dataset(200, 40, seed=1, calibrated=cal)
        Xte, yte = make_dataset(100, 40, seed=2, calibrated=cal)
        m = SoftmaxRegression(Xtr.shape[1])
        m.fit(Xtr, ytr)
        results[name] = (m, np.mean(m.predict(Xte) == yte))
        print(f"  logistic regression, {name:22s} {results[name][1]:.1%}")
    # Hand-written rule on calibrated features, for comparison.
    Xte, yte = make_dataset(100, 40, seed=2, calibrated=True)
    rule = np.where(Xte[:, 0] < -0.15, 1, np.where(np.abs(Xte[:, 3]) > 0.08, 2, 0))
    print(f"  hand-tuned threshold rule, calibrated       {np.mean(rule == yte):.1%}")
    return results["personal calibration"][0]


def sessions(model):
    print("\n## Nudges over 20 simulated 30-minute study sessions (10 hours)")
    configs = {
        "nudge on every bad frame": dict(alpha=1.0, on=0.5, off=0.5, hold_s=0),
        "coach: smoothed, 30 s hold": {},
        "coach: smoothed, 15 s hold": dict(hold_s=15),
    }
    print(f"  {'policy':30s} {'slouch episodes caught':>23s} {'false nudges/hour':>18s} {'median delay':>13s}")
    for name, kw in configs.items():
        r = score(model, kw)
        print(f"  {name:30s} {r['episodes_caught']:23.0%} {r['false_nudges_per_hour']:18.1f} "
              f"{r['median_delay_s']:11.0f} s")


if __name__ == "__main__":
    model = per_frame()
    names = FEATURES + ["|shoulder_tilt|", "|head_offset|"]
    print("\n  weights (standardised features) for 'slouch':",
          ", ".join(f"{n} {w:+.2f}" for n, w in zip(names, model.W[:, 1])))
    model.save("models/posture_classifier.json")
    sessions(model)
