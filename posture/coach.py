"""Decide WHEN to nudge. A per-frame classifier flickers: glancing at your phone or
leaning in to read one line shouldn't trigger anything. The coach:
  1. smooths P(bad posture) with an exponential moving average (EMA),
  2. uses hysteresis: 'bad' starts above 0.7 and only ends below 0.4,
  3. nudges only after `hold_s` seconds of continuous bad posture,
  4. then waits `cooldown_s` before nudging again (nobody likes nagging).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .simulate import LABELS


@dataclass
class Coach:
    fps: float = 2.0
    alpha: float = 0.15          # EMA weight of the newest frame
    on: float = 0.7
    off: float = 0.4
    hold_s: float = 30.0
    cooldown_s: float = 120.0

    def __post_init__(self):
        self.ema = 0.0
        self.bad = False
        self.bad_frames = 0
        self.since_nudge = np.inf
        self.t = 0

    def step(self, proba):
        """proba: classifier probabilities for [good, slouch, lean]. Returns a message or None."""
        self.t += 1
        self.since_nudge += 1
        p_bad = 1.0 - proba[0]
        self.ema = self.alpha * p_bad + (1 - self.alpha) * self.ema
        if not self.bad and self.ema > self.on:
            self.bad = True
        elif self.bad and self.ema < self.off:
            self.bad, self.bad_frames = False, 0
        self.bad_frames = self.bad_frames + 1 if self.bad else 0
        if self.bad_frames >= self.hold_s * self.fps and self.since_nudge >= self.cooldown_s * self.fps:
            self.since_nudge = 0
            kind = LABELS[int(np.argmax(proba[1:])) + 1]
            return "Sit up tall: your head has dropped forward." if kind == "slouch" \
                else "You're leaning to one side. Re-centre on your chair."
        return None
