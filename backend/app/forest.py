"""A Random Forest that predicts with numpy only.

scikit-learn (and the scipy it needs) adds over 150 MB to an install. The forest is exported
once at training time (ml/train_model.py) into plain arrays, and this class walks them.
It gives the same probabilities as scikit-learn's predict_proba.
"""
import numpy as np


class CompactForest:
    """All trees stored in shared arrays; node numbers are global across trees.

    Leaves point to themselves, so every row can take exactly `depth` steps with no
    special cases.
    """

    def __init__(self, left, right, feature, threshold, proba, roots, depth):
        self.left = np.asarray(left, dtype=np.int32)
        self.right = np.asarray(right, dtype=np.int32)
        self.feature = np.asarray(feature, dtype=np.int64)
        self.threshold = np.asarray(threshold, dtype=np.float64)
        self.proba = np.asarray(proba, dtype=np.float64)    # P(class 1) at each leaf
        self.roots = np.asarray(roots, dtype=np.int32)
        self.depth = int(depth)

    @classmethod
    def from_dict(cls, data: dict) -> "CompactForest":
        return cls(**data)

    def predict_proba1(self, x, chunk: int = 1024) -> np.ndarray:
        """P(class 1) for each row of x, averaged over all trees."""
        x = np.asarray(x, dtype=np.float32)   # scikit-learn also compares in float32
        out = np.empty(len(x), dtype=np.float64)
        for start in range(0, len(x), chunk):
            block = x[start:start + chunk]
            columns = np.arange(len(block))[None, :]
            nodes = np.repeat(self.roots[:, None], len(block), axis=1)   # (trees, rows)
            for _ in range(self.depth):
                values = block[columns, self.feature[nodes]]
                go_left = values <= self.threshold[nodes]
                nodes = np.where(go_left, self.left[nodes], self.right[nodes])
            out[start:start + len(block)] = self.proba[nodes].mean(axis=0)
        return out
