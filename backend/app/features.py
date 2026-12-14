"""Feature engineering shared by training and serving.

The same function builds the model input in both places, so the training
data and the live predictions can never drift apart.

Form inputs (7 raw answers):
    Age (code 1-13), BMI, GenHlth (1-5), HighBP, HighChol, Stroke, HeartDiseaseorAttack

Model inputs (8 features, in this exact order):
    age_bmi_interaction, poor_health, cardio_burden, bp_and_chol,
    GenHlth, HighBP, BMI, Age
"""
import numpy as np

# Order of the raw answers used everywhere an array of raw inputs is passed around.
RAW_INPUTS = ["Age", "BMI", "GenHlth", "HighBP", "HighChol", "Stroke", "HeartDiseaseorAttack"]

# Order of the columns the model was trained on. Do not reorder without retraining.
MODEL_FEATURES = [
    "age_bmi_interaction",
    "poor_health",
    "cardio_burden",
    "bp_and_chol",
    "GenHlth",
    "HighBP",
    "BMI",
    "Age",
]


def build_model_matrix(raw):
    """Turn raw answers into the model matrix.

    raw: array-like of shape (n, 7) with columns in RAW_INPUTS order
         (a single row of shape (7,) is accepted too).
    returns: float array of shape (n, 8) with columns in MODEL_FEATURES order.
    """
    raw = np.atleast_2d(np.asarray(raw, dtype=float))
    age, bmi, gen_hlth, high_bp, high_chol, stroke, heart = (raw[:, i] for i in range(7))

    age_bmi_interaction = age * bmi                                  # Age code times BMI
    poor_health = (gen_hlth >= 4).astype(float)                      # GenHlth of 4 or 5
    cardio_burden = high_bp + high_chol + stroke + heart             # 0 to 4
    bp_and_chol = ((high_bp == 1) & (high_chol == 1)).astype(float)  # both = 1, else 0

    return np.column_stack([
        age_bmi_interaction,
        poor_health,
        cardio_burden,
        bp_and_chol,
        gen_hlth,
        high_bp,
        bmi,
        age,
    ])
