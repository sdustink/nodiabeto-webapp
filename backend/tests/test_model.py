import unittest

import numpy as np

from app import config
from app.ml_service import RiskModel, adjust_to_prevalence, get_model

HEALTHY = dict(GenHlth=2, HighBP=0, BMI=22.0, HighChol=0, DiffWalk=0, Age=2,
               HeartDiseaseorAttack=0, PhysHlth=0, Education=6, PhysActivity=1)
SICK = dict(GenHlth=4, HighBP=1, BMI=34.0, HighChol=1, DiffWalk=1, Age=10,
            HeartDiseaseorAttack=1, PhysHlth=20, Education=3, PhysActivity=0)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = get_model()

    def test_young_healthy_is_low_and_older_sick_is_very_high(self):
        self.assertEqual(self.model.predict(HEALTHY)["riskLevel"], "Low")
        self.assertEqual(self.model.predict(SICK)["riskLevel"], "Very high")

    def test_more_risk_factors_raise_the_score(self):
        base = self.model.predict(HEALTHY)["riskScore"]
        worse = self.model.predict({**HEALTHY, "HighBP": 1, "HighChol": 1})["riskScore"]
        self.assertGreater(worse, base)

    def test_factor_impacts_add_up_to_score_minus_baseline(self):
        result = self.model.predict(SICK)
        total = sum(f["impact"] for f in result["allFactors"])
        self.assertAlmostEqual(total, result["riskScore"] - result["baselineScore"], delta=0.6)

    def test_result_has_everything_the_frontend_reads(self):
        result = self.model.predict(SICK)
        for key in ["riskLevel", "riskScore", "confidence", "meaning", "riskLevels",
                    "recommendations", "factorsRaising", "factorsLowering", "allFactors",
                    "answersReadable"]:
            self.assertIn(key, result)
        self.assertIs(type(result["riskScore"]), float)
        self.assertIs(type(result["confidence"]), float)
        self.assertEqual(len(result["answersReadable"]), 10)
        self.assertEqual(len(result["allFactors"]), 10)
        for factor in result["allFactors"]:
            self.assertEqual(set(factor), {"label", "valueText", "impact", "modifiable"})
            self.assertIs(type(factor["impact"]), float)
        for rec in result["recommendations"]:
            self.assertEqual(set(rec), {"title", "reason"})
        self.assertTrue(3 <= len(result["recommendations"]) <= 5)

    def test_raising_and_lowering_lists_have_the_right_sign(self):
        result = self.model.predict(SICK)
        self.assertTrue(all(f["impact"] > 0 for f in result["factorsRaising"]))
        self.assertTrue(all(f["impact"] < 0 for f in result["factorsLowering"]))
        self.assertLessEqual(len(result["factorsRaising"]), 3)
        self.assertLessEqual(len(result["factorsLowering"]), 3)

    def test_blood_sugar_test_is_advised_first_above_low(self):
        titles = [r["title"] for r in self.model.predict(SICK)["recommendations"]]
        self.assertTrue(titles[0].startswith("Get a blood sugar test"))

    def test_activity_advice_follows_the_answer(self):
        inactive = [r["title"] for r in self.model.predict({**HEALTHY, "PhysActivity": 0})["recommendations"]]
        active = [r["title"] for r in self.model.predict(HEALTHY)["recommendations"]]
        self.assertIn("Get moving a little more each week.", inactive)
        self.assertNotIn("Get moving a little more each week.", active)

    def test_real_world_risk_is_lower_than_the_model_score(self):
        result = self.model.predict(SICK)
        self.assertLess(result["realWorldRisk"], result["riskScore"])

    def test_adjust_to_prevalence_matches_the_notebook_example(self):
        self.assertAlmostEqual(float(adjust_to_prevalence(0.5)), config.REAL_PREVALENCE, places=4)
        self.assertAlmostEqual(float(adjust_to_prevalence(0.8965)), 0.584, places=3)   # notebook section 15 prints 0.896 (rounded) -> 0.584

    def test_level_boundaries(self):
        cases = [(0, "Low"), (38.9, "Low"), (39.0, "Moderate"), (50.9, "Moderate"),
                 (51.0, "High"), (63.9, "High"), (64.0, "Very high"), (100, "Very high")]
        for score, level in cases:
            with self.subTest(score=score):
                self.assertEqual(RiskModel.level_for(score), level)

    def test_risk_levels_config_is_sorted_whole_numbers_from_zero(self):
        mins = [b["minScore"] for b in config.RISK_LEVELS]
        self.assertEqual(mins[0], 0)
        self.assertEqual(mins, sorted(mins))
        self.assertTrue(all(isinstance(m, int) for m in mins))   # the frontend prints minScore - 1

    def test_background_and_inputs_shapes(self):
        self.assertEqual(self.model.background.shape[1], 10)


class RuntimeDependencyTests(unittest.TestCase):
    def test_serving_needs_no_sklearn_xgboost_scipy_or_pandas(self):
        """Keeps the deployed app small: prediction must work with numpy alone."""
        import subprocess, sys
        code = (
            "import sys\n"
            "for name in ('sklearn', 'xgboost', 'scipy', 'pandas'):\n"
            "    sys.modules[name] = None   # any import of them now fails\n"
            "from app.ml_service import get_model\n"
            "r = get_model().predict(dict(GenHlth=3, HighBP=1, BMI=28.0, HighChol=0, DiffWalk=0, Age=5,\n"
            "    HeartDiseaseorAttack=0, PhysHlth=2, Education=5, PhysActivity=1))\n"
            "assert 0 <= r['riskScore'] <= 100\n"
        )
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=config.BASE_DIR)
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
