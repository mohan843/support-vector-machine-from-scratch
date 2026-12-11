"""Linear support vector machine trained with hinge-loss subgradient descent."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Sequence


def dot(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("vectors must have equal dimensions")
    return sum(a * b for a, b in zip(left, right))


class LinearSVM:
    def __init__(self, learning_rate: float = 0.01, regularization: float = 0.01, epochs: int = 1000) -> None:
        if learning_rate <= 0 or regularization < 0 or epochs < 1:
            raise ValueError("learning_rate must be positive, regularization non-negative, and epochs positive")
        self.learning_rate, self.regularization, self.epochs = learning_rate, regularization, epochs

    def fit(self, features: Sequence[Sequence[float]], labels: Sequence[int]) -> "LinearSVM":
        if len(features) != len(labels) or not features:
            raise ValueError("features and labels must have the same non-zero length")
        if any(label not in {-1, 1} for label in labels):
            raise ValueError("labels must be -1 or 1")
        dimensions = len(features[0])
        if dimensions == 0 or any(len(row) != dimensions for row in features):
            raise ValueError("features must have equal non-zero dimensions")
        self.weights_ = [0.0] * dimensions
        self.bias_ = 0.0
        for _ in range(self.epochs):
            for row, label in zip(features, labels):
                margin = label * (dot(self.weights_, row) + self.bias_)
                if margin >= 1:
                    gradient_weights = [2 * self.regularization * weight for weight in self.weights_]
                    gradient_bias = 0.0
                else:
                    gradient_weights = [2 * self.regularization * weight - label * value for weight, value in zip(self.weights_, row)]
                    gradient_bias = -label
                self.weights_ = [weight - self.learning_rate * gradient for weight, gradient in zip(self.weights_, gradient_weights)]
                self.bias_ -= self.learning_rate * gradient_bias
        return self

    def decision_function(self, features: Sequence[Sequence[float]]) -> list[float]:
        if not hasattr(self, "weights_"):
            raise ValueError("fit must be called before prediction")
        return [dot(self.weights_, row) + self.bias_ for row in features]

    def predict(self, features: Sequence[Sequence[float]]) -> list[int]:
        return [1 if score >= 0 else -1 for score in self.decision_function(features)]


def load_csv(path: str | Path) -> tuple[list[list[float]], list[int]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"x1", "x2", "label"}.issubset(rows[0]):
        raise ValueError("CSV must contain x1, x2, and label columns")
    return [[float(row["x1"]), float(row["x2"])] for row in rows], [int(row["label"]) for row in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path); parser.add_argument("--epochs", type=int, default=500)
    args = parser.parse_args()
    features, labels = load_csv(args.input)
    model = LinearSVM(epochs=args.epochs).fit(features, labels)
    predictions = model.predict(features)
    accuracy = sum(actual == predicted for actual, predicted in zip(labels, predictions)) / len(labels)
    print(f"Training accuracy: {accuracy:.1%}")
    print(f"Weights: {[round(value, 4) for value in model.weights_]}, bias: {model.bias_:.4f}")
    return 0


if __name__ == "__main__": raise SystemExit(main())
