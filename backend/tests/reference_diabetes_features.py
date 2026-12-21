# Copy of diabetes_features.py written by the notebook (classification_v3, section 3). Used only as a reference in tests.
"""Feature engineering for the BRFSS 2015 diabetes model (training and deployment).
Import this module in the app that loads the saved model: joblib needs FeatureBuilder."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# how each ORIGINAL survey column is scaled; every column not listed is a 0/1 flag
ORIGINAL_KINDS = {'BMI': 'continuous', 'GenHlth': 'bounded', 'MentHlth': 'bounded', 'PhysHlth': 'bounded',
                  'Age': 'bounded', 'Education': 'bounded'}


def bmi_class(bmi):
    """WHO classes: 0 underweight, 1 normal, 2 overweight, 3 obese I, 4 obese II, 5 obese III."""
    return np.select([bmi < 18.5, bmi < 25, bmi < 30, bmi < 35, bmi < 40], [0, 1, 2, 3, 4], 5)


def ada_risk_score(d):
    """Points of the American Diabetes Association risk test that this survey can answer:
    age (40-49: 1, 50-59: 2, 60+: 3), BMI (25-30: 1, 30-40: 2, 40+: 3), high blood pressure, inactivity."""
    age = np.select([d['Age'] <= 4, d['Age'] <= 6, d['Age'] <= 8], [0, 1, 2], 3)
    bmi = np.select([d['BMI'] < 25, d['BMI'] < 30, d['BMI'] < 40], [0, 1, 2], 3)
    return age + bmi + d['HighBP'] + (1 - d['PhysActivity'])


# name: (kind, original columns it uses, formula, description)
# kind: binary = 0/1 flag, bounded = fixed-range score, continuous = open-ended with outliers,
#       te = category combination that the pipeline target-encodes (cross-fitted)
CATALOG = {
    # from the EDA
    'cardio_burden': ('bounded', ['HighBP', 'HighChol', 'Stroke', 'HeartDiseaseorAttack'],
                      lambda d: d['HighBP'] + d['HighChol'] + d['Stroke'] + d['HeartDiseaseorAttack'], 'HighBP + HighChol + Stroke + heart disease (0-4)'),
    'lifestyle_score': ('bounded', ['PhysActivity', 'Fruits', 'Veggies', 'Smoker', 'HvyAlcoholConsump'],
                        lambda d: d['PhysActivity'] + d['Fruits'] + d['Veggies'] + (1 - d['Smoker']) + (1 - d['HvyAlcoholConsump']),
                        'active + fruit + veg + non-smoker + not a heavy drinker (0-5)'),
    'bad_days_total': ('bounded', ['MentHlth', 'PhysHlth'], lambda d: d['MentHlth'] + d['PhysHlth'], 'mental + physical bad days (0-60)'),
    'care_barrier': ('bounded', ['AnyHealthcare', 'NoDocbcCost'], lambda d: (1 - d['AnyHealthcare']) + d['NoDocbcCost'], 'no coverage + skipped doctor for cost (0-2)'),
    'age_bmi_interaction': ('continuous', ['Age', 'BMI'], lambda d: d['Age'] * d['BMI'], 'Age code x BMI'),
    'obese': ('binary', ['BMI'], lambda d: (d['BMI'] >= 30).astype(int), 'BMI >= 30'),
    'senior': ('binary', ['Age'], lambda d: (d['Age'] >= 9).astype(int), 'age 60+'),
    'poor_health': ('binary', ['GenHlth'], lambda d: (d['GenHlth'] >= 4).astype(int), 'self-rated health fair or poor'),
    'poor_and_limited': ('binary', ['GenHlth', 'DiffWalk'], lambda d: (d['GenHlth'] >= 4).astype(int) * d['DiffWalk'], 'poor health and difficulty walking'),
    'bp_and_chol': ('binary', ['HighBP', 'HighChol'], lambda d: d['HighBP'] * d['HighChol'], 'high blood pressure and high cholesterol'),
    # new in v3: risk counts and clinical scores
    'cardio_count': ('bounded', ['HighBP', 'HighChol', 'HeartDiseaseorAttack'],
                     lambda d: d['HighBP'] + d['HighChol'] + d['HeartDiseaseorAttack'], 'HighBP + HighChol + heart disease (0-3)'),
    'metabolic_risk': ('bounded', ['HighBP', 'HighChol', 'BMI'], lambda d: d['HighBP'] + d['HighChol'] + (d['BMI'] >= 30), 'HighBP + HighChol + obese (0-3)'),
    'risk_count': ('bounded', ['HighBP', 'HighChol', 'HeartDiseaseorAttack', 'DiffWalk', 'BMI', 'GenHlth', 'Age', 'PhysActivity'],
                   lambda d: (d['HighBP'] + d['HighChol'] + d['HeartDiseaseorAttack'] + d['DiffWalk'] + (d['BMI'] >= 30)
                              + (d['GenHlth'] >= 4) + (d['Age'] >= 9) + (1 - d['PhysActivity'])), 'number of 8 risk flags present (0-8)'),
    'ada_risk_score': ('bounded', ['Age', 'BMI', 'HighBP', 'PhysActivity'], ada_risk_score, 'ADA diabetes risk-test points (0-11)'),
    'physical_limitation': ('bounded', ['DiffWalk', 'PhysHlth', 'PhysActivity'],
                            lambda d: d['DiffWalk'] + (d['PhysHlth'] >= 14) + (1 - d['PhysActivity']), 'difficulty walking + 14+ bad days + inactive (0-3)'),
    # new in v3: shape transforms
    'bmi_class': ('bounded', ['BMI'], lambda d: bmi_class(d['BMI']), 'WHO BMI class (0-5)'),
    'log_bmi': ('continuous', ['BMI'], lambda d: np.log(d['BMI']), 'log of BMI (tames the long tail)'),
    'log_physhlth': ('bounded', ['PhysHlth'], lambda d: np.log1p(d['PhysHlth']), 'log(1 + physical bad days)'),
    'physhlth_14plus': ('binary', ['PhysHlth'], lambda d: (d['PhysHlth'] >= 14).astype(int), '14+ physical bad days (frequent distress)'),
    'low_education': ('binary', ['Education'], lambda d: (d['Education'] <= 4).astype(int), 'high school or less'),
    # new in v3: interactions
    'genhlth_age': ('bounded', ['GenHlth', 'Age'], lambda d: d['GenHlth'] * d['Age'], 'GenHlth x Age code'),
    'genhlth_bmi': ('continuous', ['GenHlth', 'BMI'], lambda d: d['GenHlth'] * d['BMI'], 'GenHlth x BMI'),
    'bp_age': ('bounded', ['HighBP', 'Age'], lambda d: d['HighBP'] * d['Age'], 'HighBP x Age code'),
    'chol_age': ('bounded', ['HighChol', 'Age'], lambda d: d['HighChol'] * d['Age'], 'HighChol x Age code'),
    'bp_bmi': ('continuous', ['HighBP', 'BMI'], lambda d: d['HighBP'] * d['BMI'], 'HighBP x BMI'),
    'inactive_obese': ('binary', ['PhysActivity', 'BMI'], lambda d: (1 - d['PhysActivity']) * (d['BMI'] >= 30), 'inactive and obese'),
    'edu_genhlth': ('bounded', ['Education', 'GenHlth'], lambda d: (7 - d['Education']) * d['GenHlth'], 'low education x poor health'),
    # new in v3: category combinations, target-encoded (cross-fitted) inside the pipeline
    'te_genhlth_age': ('te', ['GenHlth', 'Age'], lambda d: d['GenHlth'] * 100 + d['Age'], 'diabetes rate of the GenHlth x Age cell'),
    'te_bmiclass_age': ('te', ['BMI', 'Age'], lambda d: bmi_class(d['BMI']) * 100 + d['Age'], 'diabetes rate of the BMI class x Age cell'),
    'te_bmi_genhlth': ('te', ['BMI', 'GenHlth'], lambda d: d['BMI'].clip(15, 60) * 10 + d['GenHlth'], 'diabetes rate of the BMI x GenHlth cell'),
    'te_condition_profile': ('te', ['HighBP', 'HighChol', 'HeartDiseaseorAttack', 'DiffWalk', 'PhysActivity'],
                             lambda d: d['HighBP'] * 16 + d['HighChol'] * 8 + d['HeartDiseaseorAttack'] * 4 + d['DiffWalk'] * 2 + d['PhysActivity'],
                             'diabetes rate of the 5-condition yes/no profile'),
}
ENGINEERED_FEATURES = list(CATALOG)


def kind_of(feature):
    if feature in CATALOG:
        return CATALOG[feature][0]
    return ORIGINAL_KINDS.get(feature, 'binary')


def required_inputs(features):
    """Original survey columns needed to compute these features."""
    needed = []
    for f in features:
        for c in (CATALOG[f][1] if f in CATALOG else [f]):
            if c not in needed:
                needed.append(c)
    return needed


def build_features(X, features):
    X = X.astype(float)
    out = pd.DataFrame(index=X.index)
    for f in features:
        if f in CATALOG:
            values = np.asarray(CATALOG[f][2](X))
            out[f] = values.astype(np.int64) if CATALOG[f][0] == 'te' else values.astype(float)
        else:
            out[f] = X[f]
    return out


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Raw survey answers in, the chosen original + engineered features out."""

    def __init__(self, features=None):
        self.features = features

    def fit(self, X, y=None):
        missing = set(required_inputs(self.features)) - set(X.columns)
        if missing:
            raise ValueError(f'missing input columns: {sorted(missing)}')
        return self

    def transform(self, X):
        return build_features(X, list(self.features))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.features, dtype=object)


def adjust_to_prevalence(p, real_prevalence=0.1393, train_prevalence=0.5):
    """Convert a probability from the 50/50-trained model to the real-world base rate.
    0.1393 = share of diagnosed diabetes in the full BRFSS 2015 file (35,346 of 253,680 rows)."""
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    odds = p / (1 - p) * (real_prevalence / (1 - real_prevalence)) / (train_prevalence / (1 - train_prevalence))
    return odds / (1 + odds)
