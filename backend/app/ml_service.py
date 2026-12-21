"""Loads model.pkl and turns questionnaire answers into a full result."""
import math
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config, content
from .arrays import unpack, unpack_tree
from .boost import CompactBoost
from .features import RAW_INPUTS, build_model_matrix


def adjust_to_prevalence(p, real=config.REAL_PREVALENCE, train=config.TRAIN_PREVALENCE):
    """Convert a probability from the 50/50-trained model to the real-world base rate
    (same formula as the notebook's diabetes_features.adjust_to_prevalence)."""
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    odds = p / (1 - p) * (real / (1 - real)) / (train / (1 - train))
    return odds / (1 + odds)


class RiskModel:
    def __init__(self, path: Path):
        with open(path, "rb") as handle:
            bundle = pickle.load(handle)  # only load model files you made yourself

        if list(bundle["raw_inputs"]) != RAW_INPUTS:
            raise RuntimeError(
                "model.pkl expects different questions than app/features.py. "
                "Run `python ml/export_model.py` again."
            )
        self.boost = CompactBoost.from_dict(unpack_tree(bundle["boost"]))
        spec = bundle["spec"]
        self.spec = {
            "columns": list(spec["columns"]),
            **{k: unpack(spec[k]).astype(float) for k in ("center", "scale", "mul", "add")},
        }
        self.background = unpack(bundle["background"]).astype(float)  # (B, 10) raw answers
        self.metrics = bundle.get("metrics", {})

        n = len(RAW_INPUTS)
        ids = np.arange(2 ** n)
        # masks[m, i] is True when answer i is "switched on" in combination m
        self._masks = ((ids[:, None] >> np.arange(n)) & 1).astype(bool)
        popcount = self._masks.sum(axis=1)
        # Shapley weight of a combination with k answers on, for n players: k!(n-k-1)!/n!
        self._weights = np.array([math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                                  for k in range(n)])
        self._ids, self._popcount = ids, popcount

    # Prediction

    def _score(self, raw_rows) -> np.ndarray:
        """Probability of diabetes (class 1) for each raw row."""
        return self.boost.predict_proba1(build_model_matrix(raw_rows, self.spec))

    # Explanation

    def explain(self, raw_vector) -> tuple:
        """Exact Shapley values of the 10 answers, in score points.

        Each answer is compared with a typical respondent without diabetes (the reference
        sample saved in model.pkl): positive means it pushes the score up, negative means
        it pulls it down. The values add up to (this score - the reference average score).
        Returns (impacts in RAW_INPUTS order, reference average score in points).
        """
        x = np.asarray(raw_vector, dtype=float)
        n_masks, n = self._masks.shape
        n_bg = len(self.background)

        # For every combination, take the answers marked on from the person and the rest
        # from each reference row, then average the model's scores.
        mixed = np.where(self._masks[:, None, :], x[None, None, :], self.background[None, :, :])
        values = self._score(mixed.reshape(-1, n)).reshape(n_masks, n_bg).mean(axis=1)

        impacts = []
        for i in range(n):
            without = self._ids[~self._masks[:, i]]
            gain = values[without | (1 << i)] - values[without]
            impacts.append(float((self._weights[self._popcount[without]] * gain).sum()) * 100)
        return impacts, float(values[0] * 100)

    # Full result

    def predict(self, inputs: dict) -> dict:
        """inputs: the 10 validated answers. Returns the result shown on the dashboard."""
        raw = [float(inputs[name]) for name in RAW_INPUTS]
        probability = float(self._score([raw])[0])

        risk_score = round(probability * 100, 1)
        confidence = round(max(probability, 1 - probability) * 100, 1)
        level = self.level_for(risk_score)

        impacts, baseline = self.explain(raw)
        factors = []
        for name, impact in zip(RAW_INPUTS, impacts):
            label, modifiable = content.FACTOR_INFO[name]
            factors.append({
                "label": label,
                "valueText": content.readable_value(name, inputs[name]),
                "impact": round(float(impact), 1),
                "modifiable": modifiable,
            })

        raising = sorted((f for f in factors if f["impact"] >= 0.1), key=lambda f: -f["impact"])[:3]
        lowering = sorted((f for f in factors if f["impact"] <= -0.1), key=lambda f: f["impact"])[:3]

        return {
            "riskLevel": level,
            "riskScore": risk_score,
            "confidence": confidence,
            "baselineScore": round(baseline, 1),
            "realWorldRisk": round(float(adjust_to_prevalence(probability)) * 100, 1),
            "meaning": content.MEANINGS[level],
            "riskLevels": config.RISK_LEVELS,
            "recommendations": content.build_recommendations(inputs, level),
            "factorsRaising": raising,
            "factorsLowering": lowering,
            "allFactors": sorted(factors, key=lambda f: -abs(f["impact"])),
            "answersReadable": [
                {"label": content.FACTOR_INFO[name][0], "valueText": content.readable_value(name, inputs[name])}
                for name in RAW_INPUTS
            ],
        }

    @staticmethod
    def level_for(risk_score: float) -> str:
        name = config.RISK_LEVELS[0]["name"]
        for band in config.RISK_LEVELS:
            if risk_score >= band["minScore"]:
                name = band["name"]
        return name


@lru_cache(maxsize=1)
def get_model() -> RiskModel:
    return RiskModel(config.MODEL_PATH)
