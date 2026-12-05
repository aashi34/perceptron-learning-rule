"""
perceptron.py
=============
A single-layer perceptron written from scratch (NumPy only).

NOTHING here calls a ready-made sklearn model. The three ideas you must be able
to point at in your viva are each implemented in ONE small place:

    1. Weighted sum        ->  Perceptron.weighted_sum()    z = w1*x1 + w2*x2 + b
    2. Step activation     ->  Perceptron.step()            y_hat = 1 if z >= 0 else 0
    3. Learning rule       ->  Perceptron.update()          w <- w + eta*(y - y_hat)*x
                                                            b <- b + eta*(y - y_hat)
"""
from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# A small record that describes EVERYTHING that happened for one training sample.
# The animation reads this record, so what you see on screen is exactly what the
# algorithm computed (no separate "fake" drawing logic).
# ---------------------------------------------------------------------------
@dataclass
class StepResult:
    x: np.ndarray        # the input sample (x1, x2)
    y_true: int          # actual label y (0 or 1)
    z: float             # weighted sum  z = w.x + b
    y_hat: int           # prediction (0 or 1)
    error: int           # y - y_hat   (0, +1 or -1)
    w_old: np.ndarray    # weights BEFORE the update
    b_old: float         # bias BEFORE the update
    w_new: np.ndarray    # weights AFTER the update
    b_new: float         # bias AFTER the update
    updated: bool        # True if the prediction was wrong (weights changed)


class Perceptron:
    """Single-layer perceptron with a step activation function."""

    def __init__(self, weights, bias, learning_rate=0.1):
        self.w = np.array(weights, dtype=float)   # w1, w2, ...
        self.b = float(bias)                      # bias
        self.lr = float(learning_rate)            # eta (learning rate)

    # -- 1. weighted sum -----------------------------------------------------
    def weighted_sum(self, x):
        """z = w1*x1 + w2*x2 + b"""
        return float(np.dot(self.w, x) + self.b)

    # -- 2. step activation function ----------------------------------------
    @staticmethod
    def step(z):
        """y_hat = 1 if z >= 0, otherwise 0"""
        return 1 if z >= 0 else 0

    def predict_one(self, x):
        return self.step(self.weighted_sum(x))

    def predict(self, X):
        """Predict a whole array of samples at once."""
        return (X @ self.w + self.b >= 0).astype(int)

    # -- 3. THE PERCEPTRON LEARNING RULE -------------------------------------
    def update(self, x, y_true):
        """Process ONE training sample and apply the learning rule.

            error  = y - y_hat
            w_new  = w_old + eta * error * x
            b_new  = b_old + eta * error

        If the prediction is correct, error = 0 so nothing changes.
        """
        z = self.weighted_sum(x)                 # step 1: weighted sum
        y_hat = self.step(z)                     # step 2: prediction
        error = int(y_true) - y_hat              # step 3: error = y - y_hat

        w_old, b_old = self.w.copy(), self.b
        self.w = self.w + self.lr * error * x    # step 4: update weights
        self.b = self.b + self.lr * error        # step 5: update bias

        return StepResult(x=x, y_true=int(y_true), z=z, y_hat=y_hat, error=error,
                          w_old=w_old, b_old=b_old,
                          w_new=self.w.copy(), b_new=self.b,
                          updated=(error != 0))

    # -- full training loop (used by the console mode and the XOR demo) ------
    def fit(self, X, y, max_epochs=100):
        """Repeat epochs until an epoch has zero errors (convergence).

        Returns (history, converged). history is a list of dicts, one per epoch.
        """
        history = []
        for epoch in range(1, max_epochs + 1):
            errors = 0
            for xi, yi in zip(X, y):
                if self.update(xi, yi).updated:
                    errors += 1
            history.append({"epoch": epoch, "errors": errors,
                            "w": self.w.copy(), "b": self.b})
            if errors == 0:
                return history, True
        return history, False


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
def make_linearly_separable_dataset(n_per_class=12, seed=3):
    """Two blobs that a straight line CAN separate (with a safe gap).

    Class 0 (blue) sits in the lower-left, class 1 (red) in the upper-right.
    Points too close to the ideal line are rejected, so the perceptron is
    guaranteed to converge in a reasonable number of epochs.
    """
    rng = np.random.default_rng(seed)
    direction = np.array([1.0, 0.75]) / np.hypot(1.0, 0.75)   # ideal normal vector
    X, y = [], []
    for label, centre in ((0, (-1.6, -1.2)), (1, (1.6, 1.2))):
        count = 0
        while count < n_per_class:
            p = rng.normal(centre, 0.75)
            side = np.dot(direction, p)
            if (label == 1 and side > 0.4) or (label == 0 and side < -0.4):
                X.append(p)
                y.append(label)
                count += 1
    X, y = np.array(X), np.array(y)
    order = rng.permutation(len(y))        # mix the classes so training order is random
    return X[order], y[order]


def make_xor_dataset(n_per_corner=5, seed=0):
    """XOR-style data: opposite corners share a class, so NO straight line works."""
    rng = np.random.default_rng(seed)
    centres = {(-1.5, -1.5): 0, (1.5, 1.5): 0, (-1.5, 1.5): 1, (1.5, -1.5): 1}
    X, y = [], []
    for centre, label in centres.items():
        for _ in range(n_per_corner):
            X.append(rng.normal(centre, 0.35))
            y.append(label)
    X, y = np.array(X), np.array(y)
    order = rng.permutation(len(y))
    return X[order], y[order]


def bad_initial_weights(X, y, rng, low=0.25, high=0.5):
    """Pick random starting weights that classify only part of the data correctly.

    This guarantees the first boundary is visibly wrong (several misclassified
    points), which makes the learning easy to see.
    """
    while True:
        w = rng.uniform(-1.5, 1.5, size=2)
        b = rng.uniform(-1.0, 1.0)
        accuracy = np.mean(((X @ w + b) >= 0).astype(int) == y)
        if low <= accuracy <= high:
            return w, b
