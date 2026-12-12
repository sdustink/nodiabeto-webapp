import unittest

from app import config
from app.ml_service import RiskModel, get_model

HEALTHY = dict(Age=2, BMI=22.0, GenHlth=2, HighBP=0, HighChol=0, Stroke=0, HeartDiseaseorAttack=0)
SICK = dict(Age=10, BMI=34.0, GenHlth=4, HighBP=1, HighChol=1, Stroke=0, HeartDiseaseorAttack=1)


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
        self.assertAlmostEqual(total, result["riskScore"] - result["baselineScore"], delta=0.5)

    def test_result_has_everything_the_frontend_reads(self):
        result = self.model.predict(SICK)
        for key in ["riskLevel", "riskScore", "confidence", "meaning", "riskLevels",
                    "recommendations", "factorsRaising", "factorsLowering", "allFactors",
                    "answersReadable"]:
            self.assertIn(key, result)
        self.assertIs(type(result["riskScore"]), float)
        self.assertIs(type(result["confidence"]), float)
        self.assertEqual(len(result["answersReadable"]), 7)
        self.assertEqual(len(result["allFactors"]), 7)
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

    def test_blood_sugar_test_is_advised_first_for_high_levels(self):
        titles = [r["title"] for r in self.model.predict(SICK)["recommendations"]]
        self.assertTrue(titles[0].startswith("Get a blood sugar test"))

    def test_level_boundaries(self):
        cases = [(0, "Low"), (29.9, "Low"), (30.0, "Moderate"), (49.9, "Moderate"),
                 (50.0, "High"), (69.9, "High"), (70.0, "Very high"), (100, "Very high")]
        for score, level in cases:
            with self.subTest(score=score):
                self.assertEqual(RiskModel.level_for(score), level)

    def test_risk_levels_config_is_sorted_and_starts_at_zero(self):
        mins = [b["minScore"] for b in config.RISK_LEVELS]
        self.assertEqual(mins[0], 0)
        self.assertEqual(mins, sorted(mins))


if __name__ == "__main__":
    unittest.main()


class RuntimeDependencyTests(unittest.TestCase):
    def test_serving_needs_no_sklearn_scipy_or_pandas(self):
        """Keeps the deployed app small: prediction must work with numpy alone."""
        import subprocess, sys
        code = (
            "import sys\n"
            "for name in ('sklearn', 'scipy', 'pandas'):\n"
            "    sys.modules[name] = None   # any import of them now fails\n"
            "from app.ml_service import get_model\n"
            "r = get_model().predict(dict(Age=5, BMI=28.0, GenHlth=3, HighBP=1, HighChol=0, Stroke=0, HeartDiseaseorAttack=0))\n"
            "assert 0 <= r['riskScore'] <= 100\n"
        )
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                              cwd=config.BASE_DIR)
        self.assertEqual(done.returncode, 0, done.stderr)
