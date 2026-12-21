"""A gradient-boosted tree model (XGBoost) that predicts with numpy only."""
import numpy as np


class CompactBoost:
    """All trees in shared arrays; node numbers are global across trees.

    Leaves point to themselves, so each row takes exactly `depth` steps with no special
    cases. XGBoost sends a row left when value < threshold (both float32); the leaf values
    already include the learning rate. probability = sigmoid(base_margin + sum of leaves).
    """

    def __init__(self, left, right, feature, threshold, value, roots, depth, base_margin):
        self.left = np.asarray(left, dtype=np.int32)
        self.right = np.asarray(right, dtype=np.int32)
        self.feature = np.asarray(feature, dtype=np.int64)
        self.threshold = np.asarray(threshold, dtype=np.float32)
        self.value = np.asarray(value, dtype=np.float64)
        self.roots = np.asarray(roots, dtype=np.int32)
        self.depth = int(depth)
        self.base_margin = float(base_margin)

    @classmethod
    def from_dict(cls, data: dict) -> "CompactBoost":
        return cls(**data)

    def predict_margin(self, x, chunk: int = 4096) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        out = np.empty(len(x), dtype=np.float64)
        for start in range(0, len(x), chunk):
            block = x[start:start + chunk]
            rows = np.arange(len(block))[None, :]
            nodes = np.repeat(self.roots[:, None], len(block), axis=1)       # (trees, rows)
            for _ in range(self.depth):
                go_left = block[rows, self.feature[nodes]] < self.threshold[nodes]
                nodes = np.where(go_left, self.left[nodes], self.right[nodes])
            out[start:start + len(block)] = self.value[nodes].sum(axis=0) + self.base_margin
        return out

    def predict_proba1(self, x, chunk: int = 4096) -> np.ndarray:
        """P(class 1 = diabetes) for each row of x."""
        return 1.0 / (1.0 + np.exp(-self.predict_margin(x, chunk)))
