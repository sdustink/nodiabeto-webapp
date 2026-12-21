import unittest

import numpy as np

from app.arrays import pack, unpack
from app.boost import CompactBoost


def tiny_model():
    # tree 0: node 0 splits on feature 0 at 0.5 -> leaf 1 (-1.0) / leaf 2 (+1.0)
    # tree 1: a single leaf (+0.5). Leaves point to themselves.
    return CompactBoost(
        left=[1, 1, 2, 3], right=[2, 1, 2, 3], feature=[0, 0, 0, 0],
        threshold=[0.5, 0, 0, 0], value=[0, -1.0, 1.0, 0.5],
        roots=[0, 3], depth=1, base_margin=0.2)


class BoostTests(unittest.TestCase):
    def test_margin_sums_leaves_and_base(self):
        margin = tiny_model().predict_margin([[0.0], [1.0]])
        self.assertTrue(np.allclose(margin, [-1.0 + 0.5 + 0.2, 1.0 + 0.5 + 0.2]))

    def test_split_is_strictly_less_than_like_xgboost(self):
        margin = tiny_model().predict_margin([[0.5]])        # equal to the threshold goes right
        self.assertAlmostEqual(float(margin[0]), 1.0 + 0.5 + 0.2)

    def test_probability_is_sigmoid_of_margin(self):
        p = tiny_model().predict_proba1([[0.0]])[0]
        self.assertAlmostEqual(p, 1 / (1 + np.exp(-(-0.3))))

    def test_chunking_gives_the_same_answer(self):
        x = np.random.default_rng(1).random((50, 1))
        self.assertTrue(np.allclose(tiny_model().predict_proba1(x, chunk=7), tiny_model().predict_proba1(x)))

    def test_array_packing_roundtrip(self):
        a = np.arange(12, dtype=np.float32).reshape(3, 4)
        self.assertTrue(np.array_equal(unpack(pack(a)), a))


if __name__ == "__main__":
    unittest.main()
