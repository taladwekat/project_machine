import numpy as np


class NumpyKNN:
    """Uniform vote, Euclidean distance; training order breaks distance ties."""
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=int)
        if not 1 <= self.k <= len(self.X):
            raise ValueError("k outside training size")
        return self

    def positive_score(self, X):
        scores = []
        for row in X:
            distances = np.sum((self.X - row) ** 2, axis=1)
            idx = np.argsort(distances, kind="stable")[:self.k]
            scores.append(self.y[idx].mean())
        return np.array(scores)
