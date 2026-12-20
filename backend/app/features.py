"""Turns the 10 questionnaire answers into the columns the model was trained on.

This repeats, with numpy only, what the notebook's pipeline does inside the saved
model: FeatureBuilder (5 engineered features) and the scalers. Using the saved
pipeline directly would need scikit-learn + xgboost + scipy, over 200 MB.
tests/test_features.py checks this file against the notebook's own module.
"""
import numpy as np

# The 10 answers, in the order of "input_columns" in the notebook's model_metadata.json.
RAW_INPUTS = ["GenHlth", "HighBP", "BMI", "HighChol", "DiffWalk",
              "Age", "HeartDiseaseorAttack", "PhysHlth", "Education", "PhysActivity"]


def derive_columns(raw) -> dict:
    """All 15 model columns by name. raw: array (n, 10) in RAW_INPUTS order."""
    raw = np.atleast_2d(np.asarray(raw, dtype=float))
    cols = {name: raw[:, i] for i, name in enumerate(RAW_INPUTS)}
    poor_health = (cols["GenHlth"] >= 4).astype(float)                       # GenHlth is 4 or 5
    cols["poor_health"] = poor_health
    cols["poor_and_limited"] = poor_health * cols["DiffWalk"]                # poor health and DiffWalk
    cols["bp_and_chol"] = cols["HighBP"] * cols["HighChol"]                  # both = 1
    cols["low_education"] = (cols["Education"] <= 4).astype(float)           # high school or less
    cols["inactive_obese"] = (1 - cols["PhysActivity"]) * (cols["BMI"] >= 30)  # no activity and BMI >= 30
    return cols


def build_model_matrix(raw, spec: dict) -> np.ndarray:
    """Model input matrix (float32, shape (n, 15)).

    spec comes from model.pkl: "columns" (names, in the order the model expects) and the
    per-column scaling ((x - center) / scale) * mul + add. The scaling is the same as
    sklearn's RobustScaler (BMI), MinMaxScaler (GenHlth, Age, PhysHlth, Education) and
    passthrough (0/1 flags), written as one formula so no scikit-learn is needed.
    """
    cols = derive_columns(raw)
    x = np.column_stack([cols[name] for name in spec["columns"]])
    x = ((x - spec["center"]) / spec["scale"]) * spec["mul"] + spec["add"]
    return x.astype(np.float32)
