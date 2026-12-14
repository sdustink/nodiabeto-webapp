"""Loads model.pkl and turns questionnaire answers into a full result."""
import itertools
import math
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config, content
from .features import MODEL_FEATURES, RAW_INPUTS, build_model_matrix
from .forest import CompactForest


class RiskModel:
    def __init__(self, path: Path):
        with open(path, "rb") as handle:
            bundle = pickle.load(handle)  # only load model files you trained yourself

        if list(bundle["features"]) != MODEL_FEATURES:
            raise RuntimeError(
                "model.pkl was trained on different features than app/features.py. "
                "Run `python ml/train_model.py` again."
            )
        self.forest = CompactForest.from_dict(bundle["forest"])
        self.background = np.asarray(bundle["background"], dtype=float)  # (B, 7) raw answers
        self.metrics = bundle.get("metrics", {})

        n = len(RAW_INPUTS)
        # All 2^n on/off combinations of the raw answers, used for the explanation.
        self._masks = np.array(list(itertools.product([False, True], repeat=n)))   # (128, 7)
        self._mask_index = {tuple(m): i for i, m in enumerate(self._masks)}
        self._shapley_weights = [
            math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n) for k in range(n)
        ]

    # Prediction

    def _score(self, raw_rows) -> np.ndarray:
        """Probability of class 1 (diabetes or prediabetes) for each raw row."""
        return self.forest.predict_proba1(build_model_matrix(raw_rows))

    # Explanation

    def explain(self, raw_vector) -> tuple:
        """Exact Shapley values of the 7 answers, in score points.

        Each answer is compared with a typical respondent without diabetes (the reference
        sample saved in model.pkl): positive means it pushes the score up, negative means
        it pulls it down. The values add up to (this score - the reference average score).
        Returns (impacts list in RAW_INPUTS order, reference average score in points).
        """
        x = np.asarray(raw_vector, dtype=float)
        n_masks, n = self._masks.shape
        n_bg = len(self.background)

        # For every combination, take the answers marked True from the person and the
        # rest from each reference row, then average the model's scores.
        mixed = np.where(self._masks[:, None, :], x[None, None, :], self.background[None, :, :])
        values = self._score(mixed.reshape(-1, n)).reshape(n_masks, n_bg).mean(axis=1)

        impacts = []
        for i in range(n):
            total = 0.0
            for mask_id, mask in enumerate(self._masks):
                if mask[i]:
                    continue
                with_i = mask.copy()
                with_i[i] = True
                size = int(mask.sum())
                total += self._shapley_weights[size] * (
                    values[self._mask_index[tuple(with_i)]] - values[mask_id]
                )
            impacts.append(total * 100)
        return impacts, float(values[0] * 100)

    # Full result

    def predict(self, inputs: dict) -> dict:
        """inputs: the 7 validated answers. Returns the result shown on the dashboard."""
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
