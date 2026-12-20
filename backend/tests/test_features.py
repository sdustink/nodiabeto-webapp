import unittest

import numpy as np

from app.features import RAW_INPUTS, build_model_matrix, derive_columns

VIF_SET = RAW_INPUTS + ["poor_health", "poor_and_limited", "bp_and_chol", "low_education", "inactive_obese"]


def one(**changes):
    base = dict(GenHlth=2, HighBP=0, BMI=24.0, HighChol=0, DiffWalk=0, Age=5,
                HeartDiseaseorAttack=0, PhysHlth=0, Education=6, PhysActivity=1)
    base.update(changes)
    return derive_columns([[base[name] for name in RAW_INPUTS]])


class EngineeredFeatureTests(unittest.TestCase):
    def test_poor_health_is_genhlth_4_or_5(self):
        for gen, expected in [(1, 0), (3, 0), (4, 1), (5, 1)]:
            with self.subTest(gen=gen):
                self.assertEqual(one(GenHlth=gen)["poor_health"][0], expected)

    def test_poor_and_limited_needs_both(self):
        for gen, walk, expected in [(4, 1, 1), (4, 0, 0), (2, 1, 0), (5, 1, 1)]:
            with self.subTest(gen=gen, walk=walk):
                self.assertEqual(one(GenHlth=gen, DiffWalk=walk)["poor_and_limited"][0], expected)

    def test_bp_and_chol_needs_both(self):
        for bp, chol, expected in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 1)]:
            with self.subTest(bp=bp, chol=chol):
                self.assertEqual(one(HighBP=bp, HighChol=chol)["bp_and_chol"][0], expected)

    def test_low_education_is_high_school_or_less(self):
        for edu, expected in [(1, 1), (4, 1), (5, 0), (6, 0)]:
            with self.subTest(edu=edu):
                self.assertEqual(one(Education=edu)["low_education"][0], expected)

    def test_inactive_obese_needs_no_activity_and_bmi_30(self):
        for activity, bmi, expected in [(0, 30, 1), (0, 29.9, 0), (1, 35, 0), (0, 45, 1)]:
            with self.subTest(activity=activity, bmi=bmi):
                self.assertEqual(one(PhysActivity=activity, BMI=bmi)["inactive_obese"][0], expected)


class MatchesTheNotebookTests(unittest.TestCase):
    def test_same_columns_as_the_notebooks_feature_builder(self):
        """Compares with the notebook's own FeatureBuilder code (needs scikit-learn + pandas)."""
        try:
            import pandas as pd
            from tests.reference_diabetes_features import build_features
        except ImportError:
            self.skipTest("scikit-learn / pandas not installed")
        rng = np.random.default_rng(0)
        n = 2000
        raw = pd.DataFrame({
            "GenHlth": rng.integers(1, 6, n), "HighBP": rng.integers(0, 2, n),
            "BMI": rng.uniform(13, 60, n).round(1), "HighChol": rng.integers(0, 2, n),
            "DiffWalk": rng.integers(0, 2, n), "Age": rng.integers(1, 14, n),
            "HeartDiseaseorAttack": rng.integers(0, 2, n), "PhysHlth": rng.integers(0, 31, n),
            "Education": rng.integers(1, 7, n), "PhysActivity": rng.integers(0, 2, n),
        })
        expected = build_features(raw, VIF_SET)
        mine = derive_columns(raw[RAW_INPUTS].to_numpy())
        for name in VIF_SET:
            with self.subTest(column=name):
                self.assertTrue(np.array_equal(mine[name], expected[name].to_numpy()))


class MatrixTests(unittest.TestCase):
    def test_scaling_formula_and_order(self):
        spec = {"columns": ["BMI", "GenHlth", "HighBP"],
                "center": np.array([29.0, 0.0, 0.0]), "scale": np.array([8.0, 1.0, 1.0]),
                "mul": np.array([1.0, 0.25, 1.0]), "add": np.array([0.0, -0.25, 0.0])}
        x = build_model_matrix([[5, 1, 37.0, 0, 0, 5, 0, 0, 6, 1]], spec)   # GenHlth=5, HighBP=1, BMI=37
        self.assertEqual(x.dtype, np.float32)
        self.assertTrue(np.allclose(x, [[1.0, 1.0, 1.0]]))                  # (37-29)/8, 5*.25-.25, 1


if __name__ == "__main__":
    unittest.main()
