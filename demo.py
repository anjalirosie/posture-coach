"""Render media/session.gif: a simulated 20-minute study session sped up, showing the
keypoints the camera sees, the smoothed bad-posture score, and when nudges fire.

Run:  python demo.py     (needs models/posture_classifier.json, see evaluate.py)
"""
from __future__ import annotations

import io

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from posture.classifier import SoftmaxRegression
from posture.coach import Coach
from posture.features import features, model_input
from posture.simulate import LABELS, study_session
from posture.training import calibrate

BONES = [(3, 4), (0, 1), (0, 2), (1, 2), (3, 5), (4, 6), (5, 6)]


def main(minutes=20, fps=2, seed=7, every_s=10):
    rng = np.random.default_rng(seed)
    person, kps, labels, _ = study_session(rng, minutes, fps)
    model = SoftmaxRegression.load("models/posture_classifier.json")
    base = calibrate(person, rng)
    coach = Coach(fps=fps)
    ema, nudges, preds = [], [], []
    for t, kp in enumerate(kps):
        proba = model.predict_proba(model_input(base.relative(features(kp))))[0]
        msg = coach.step(proba)
        ema.append(coach.ema); preds.append(int(np.argmax(proba)))
        if msg:
            nudges.append((t, msg))
    tmin = np.arange(len(kps)) / fps / 60
    frames = []
    step = int(every_s * fps)
    for t in range(0, len(kps), step):
        fig = plt.figure(figsize=(9, 4.2))
        ax = fig.add_axes([0.02, 0.05, 0.36, 0.85])
        kp = kps[t].copy()
        kp[5:, 2] = 1.0                                    # draw hips for context
        recent = [m for n, m in nudges if 0 <= t - n < 6 * fps * 3]
        colour = "tab:red" if recent else ("tab:green" if preds[t] == 0 else "tab:orange")
        for a, b in BONES:
            ax.plot(kp[[a, b], 0], kp[[a, b], 1], c=colour, lw=4)
        ax.scatter(kp[:, 0], kp[:, 1], c=colour, s=40, zorder=3)
        ax.add_patch(plt.Circle(kp[0, :2], 0.6 * np.linalg.norm(kp[1, :2] - kp[2, :2]), fill=False, color=colour, lw=2))
        ax.set_xlim(0.1, 0.9); ax.set_ylim(1.3, 0.1); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"camera sees: {LABELS[preds[t]]}", color=colour)
        if recent:
            ax.text(0.5, 1.25, "NUDGE: " + recent[-1], ha="center", fontsize=8, color="tab:red", wrap=True)
        a2 = fig.add_axes([0.45, 0.18, 0.52, 0.68])
        a2.fill_between(tmin, 0, (labels > 0).astype(float), color="0.88", step="post", label="truly bad posture")
        a2.plot(tmin[:t + 1], ema[:t + 1], c="tab:blue", label="smoothed bad-posture score")
        a2.axhline(coach.on, c="tab:blue", ls=":", lw=1)
        for n, _ in nudges:
            if n <= t:
                a2.axvline(tmin[n], c="tab:red", lw=2)
        a2.plot([], [], c="tab:red", lw=2, label="nudge")
        a2.set_xlim(0, minutes); a2.set_ylim(0, 1.05); a2.set_xlabel("minutes"); a2.legend(fontsize=7, loc="upper right", framealpha=0.95)
        a2.set_title(f"t = {tmin[t]:.1f} min", fontsize=10)
        buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=70); plt.close(fig)
        buf.seek(0); frames.append(imageio.imread(buf))
    imageio.mimsave("media/session.gif", frames + [frames[-1]] * 10, duration=0.12, loop=0)
    print(f"wrote media/session.gif ({len(nudges)} nudges in {minutes} min)")


if __name__ == "__main__":
    main()
