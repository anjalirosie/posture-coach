"""Score the coach on simulated study sessions."""
from __future__ import annotations

import numpy as np

from .coach import Coach
from .features import features, model_input
from .simulate import study_session
from .training import calibrate


def bad_episodes(labels, fps, min_s=60):
    """Runs of bad posture lasting at least min_s seconds: the ones worth a nudge."""
    eps, start = [], None
    for i, l in enumerate(list(labels) + [0]):
        if l and start is None:
            start = i
        elif not l and start is not None:
            if i - start >= min_s * fps:
                eps.append((start, i))
            start = None
    return eps


def run_session(model, coach_kwargs, seed, minutes=30, fps=2):
    rng = np.random.default_rng(seed)
    person, kps, labels, _ = study_session(rng, minutes, fps)
    base = calibrate(person, rng)
    coach = Coach(fps=fps, **coach_kwargs)
    nudges = []
    for t, kp in enumerate(kps):
        f = features(kp)
        proba = model.predict_proba(model_input(base.relative(f)))[0] if f is not None else np.array([1, 0, 0])
        if coach.step(proba):
            nudges.append(t)
    return labels, nudges


def score(model, coach_kwargs, sessions=20, fps=2):
    caught = total = false = 0
    delays = []
    hours = 0.0
    for s in range(sessions):
        labels, nudges = run_session(model, coach_kwargs, seed=1000 + s, fps=fps)
        hours += len(labels) / fps / 3600
        eps = bad_episodes(labels, fps)
        total += len(eps)
        for a, b in eps:
            hit = [n for n in nudges if a <= n < b]
            if hit:
                caught += 1
                delays.append((hit[0] - a) / fps)
        for n in nudges:
            # A nudge is false if, at that moment, you weren't in a sustained (>= 20 s) bad stretch.
            window = labels[max(0, n - int(20 * fps)):n + 1]
            if not window.all():
                false += 1
    return {"episodes_caught": caught / max(total, 1), "false_nudges_per_hour": false / hours,
            "median_delay_s": float(np.median(delays)) if delays else float("nan"), "episodes": total}
