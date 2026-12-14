import unittest
from pathlib import Path

import numpy as np

from app.features import MODEL_FEATURES, RAW_INPUTS, build_model_matrix


def row(age=5, bmi=30, gen=3, bp=0, chol=0, stroke=0, heart=0):
    vector = build_model_matrix([age, bmi, gen, bp, chol, stroke, heart])[0]
    return dict(zip(MODEL_FEATURES, vector))


class FeatureTests(unittest.TestCase):
    def test_age_bmi_interaction_is_age_code_times_bmi(self):
        self.assertEqual(row(age=5, bmi=30)["age_bmi_interaction"], 150)

    def test_poor_health_is_genhlth_4_or_5(self):
        for gen, expected in [(1, 0), (2, 0), (3, 0), (4, 1), (5, 1)]:
            with self.subTest(gen=gen):
                self.assertEqual(row(gen=gen)["poor_health"], expected)

    def test_cardio_burden_counts_four_conditions(self):
        self.assertEqual(row()["cardio_burden"], 0)
        self.assertEqual(row(bp=1, chol=1, stroke=1, heart=1)["cardio_burden"], 4)
        self.assertEqual(row(bp=1, stroke=1)["cardio_burden"], 2)

    def test_bp_and_chol_needs_both(self):
        for bp, chol, expected in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 1)]:
            with self.subTest(bp=bp, chol=chol):
                self.assertEqual(row(bp=bp, chol=chol)["bp_and_chol"], expected)

    def test_passthrough_columns_and_count(self):
        values = row(age=7, bmi=26.5, gen=2, bp=1)
        self.assertEqual((values["Age"], values["BMI"], values["GenHlth"], values["HighBP"]), (7, 26.5, 2, 1))
        self.assertEqual(len(MODEL_FEATURES), 8)

    def test_matches_the_eda_csv_if_present(self):
        """The serving code must reproduce the engineered columns of the EDA notebook."""
        csv = Path(__file__).resolve().parent.parent / "ml" / "data" / "test.csv"
        if not csv.exists():
            self.skipTest("ml/data/test.csv not present")
        import pandas as pd
        df = pd.read_csv(csv)
        built = build_model_matrix(df[RAW_INPUTS].to_numpy())
        self.assertTrue(np.allclose(built, df[MODEL_FEATURES].to_numpy()))


if __name__ == "__main__":
    unittest.main()
