"""Multinomial logistic regression (softmax regression), written from scratch in numpy.

Why so simple? There are only 6 features, the classes are nearly linearly separable
after calibration, and a linear model is tiny, fast, and easy to explain: each weight
says how much a feature pushes toward 'slouch' or 'lean'.
"""
from __future__ import annotations

import json

import numpy as np

from .simulate import LABELS


class SoftmaxRegression:
    def __init__(self, n_features, n_classes=len(LABELS), l2=1e-3):
        self.W = np.zeros((n_features, n_classes))
        self.b = np.zeros(n_classes)
        self.l2 = l2
        self.mu = np.zeros(n_features)
        self.sigma = np.ones(n_features)

    def _scores(self, X):
        return ((X - self.mu) / self.sigma) @ self.W + self.b

    def predict_proba(self, X):
        z = self._scores(np.atleast_2d(X))
        z -= z.max(axis=1, keepdims=True)                 # numerical stability
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def fit(self, X, y, lr=0.5, epochs=400):
        """Full-batch gradient descent on cross-entropy + L2.
        Gradient of cross-entropy w.r.t. scores is simply (probabilities - one_hot)."""
        self.mu, self.sigma = X.mean(0), X.std(0) + 1e-8  # standardise features
        Xs = (X - self.mu) / self.sigma
        Y = np.eye(self.W.shape[1])[y]
        losses = []
        for _ in range(epochs):
            P = self.predict_proba(X)
            losses.append(-np.mean(np.sum(Y * np.log(P + 1e-12), axis=1)))
            G = (P - Y) / len(X)
            self.W -= lr * (Xs.T @ G + self.l2 * self.W)
            self.b -= lr * G.sum(0)
        return losses

    def save(self, path):
        json.dump({k: getattr(self, k).tolist() for k in ("W", "b", "mu", "sigma")} | {"l2": self.l2},
                  open(path, "w"), indent=1)

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        m = cls(len(d["mu"]), len(d["b"]), d["l2"])
        for k in ("W", "b", "mu", "sigma"):
            setattr(m, k, np.array(d[k]))
        return m
