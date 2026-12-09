import numpy as np
import pytest

from posture.classifier import SoftmaxRegression
from posture.coach import Coach
from posture.evaluation import bad_episodes
from posture.features import Baseline, features, model_input
from posture.keypoints import from_mediapipe
from posture.simulate import Person, keypoints
from posture.training import make_dataset

PERSON = Person(shoulder=0.35, neck=0.7, head=0.4, torso=1.2, cx=0.5, cy=0.7)


def test_features_are_scale_invariant():
    near = features(keypoints(PERSON))
    far = features(keypoints(Person(0.2, 0.7, 0.4, 1.2, 0.5, 0.7)))
    assert near == pytest.approx(far, abs=1e-9)


def test_slouching_lowers_head_and_enlarges_it():
    up, down = features(keypoints(PERSON)), features(keypoints(PERSON, slouch=1.0))
    assert down[0] < up[0] and down[1] < up[1]    # head lower relative to shoulders
    assert down[2] > up[2]                          # head looks bigger (closer)


def test_leaning_tilts_shoulders_in_both_directions():
    assert features(keypoints(PERSON, lean=1.0))[3] > 0.1
    assert features(keypoints(PERSON, lean=-1.0))[3] < -0.1


def test_hidden_shoulders_give_no_features():
    kp = keypoints(PERSON)
    kp[3, 2] = 0.1
    assert features(kp) is None


def test_baseline_relative_is_zero_for_calibration_posture():
    b = Baseline()
    for _ in range(10):
        b.add(features(keypoints(PERSON)))
    assert b.ready
    assert np.abs(b.relative(features(keypoints(PERSON)))).max() < 1e-9


def test_model_input_adds_absolute_values():
    x = model_input(np.array([0, 0, 0, -0.3, 0.2, 0]))
    assert x.shape == (1, 8) and x[0, 6] == pytest.approx(0.3)


def test_softmax_regression_learns_and_round_trips(tmp_path):
    X, y = make_dataset(60, 30, seed=3)
    m = SoftmaxRegression(X.shape[1])
    losses = m.fit(X, y)
    assert losses[-1] < losses[0] * 0.5
    assert np.mean(m.predict(X) == y) > 0.9
    p = tmp_path / "m.json"
    m.save(p)
    assert np.allclose(SoftmaxRegression.load(p).predict_proba(X), m.predict_proba(X))


def test_calibration_beats_absolute_features():
    def acc(cal):
        Xtr, ytr = make_dataset(100, 30, seed=4, calibrated=cal)
        Xte, yte = make_dataset(50, 30, seed=5, calibrated=cal)
        m = SoftmaxRegression(Xtr.shape[1]); m.fit(Xtr, ytr)
        return np.mean(m.predict(Xte) == yte)
    assert acc(True) > acc(False) + 0.03


def test_coach_ignores_short_glitches_but_nudges_sustained_slouch():
    good, bad = np.array([0.9, 0.05, 0.05]), np.array([0.05, 0.9, 0.05])
    c = Coach(fps=2, hold_s=30)
    msgs = [c.step(bad if 20 <= t < 30 else good) for t in range(200)]   # 5 s glitch
    assert not any(msgs)
    msgs = [c.step(bad) for _ in range(200)]                              # 100 s slouch
    assert sum(m is not None for m in msgs) == 1
    assert "Sit up" in next(m for m in msgs if m)


def test_coach_cooldown_limits_nagging():
    c = Coach(fps=2, hold_s=10, cooldown_s=120)
    msgs = [c.step(np.array([0.0, 1.0, 0.0])) for _ in range(2 * 60 * 5)]  # 5 minutes of slouch
    assert sum(m is not None for m in msgs) == 3                            # at ~0.3, 2.3, 4.3 min


def test_bad_episodes():
    labels = np.array([0] * 10 + [1] * 130 + [0] * 5 + [1] * 50)
    assert bad_episodes(labels, fps=2, min_s=60) == [(10, 140)]


class _LM:
    def __init__(self, x, y, v=0.9):
        self.x, self.y, self.visibility = x, y, v


def test_from_mediapipe_picks_the_right_landmarks():
    lms = [_LM(i / 100, i / 50) for i in range(33)]
    kp = from_mediapipe(lms)
    assert kp.shape == (7, 3)
    assert kp[3, 0] == pytest.approx(0.11) and kp[6, 0] == pytest.approx(0.24)
