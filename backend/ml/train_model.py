"""Train the diabetes risk model and save it as model/model.pkl.

Usage (from the backend folder):
    python ml/train_model.py
    python ml/train_model.py --train path/to/train.csv --test path/to/test.csv

Without arguments it looks in ml/data/ and then in ../eda/ (the repo's EDA folder).

Input: train.csv and test.csv produced by the EDA notebook (section 9, Data export).
Only the 7 raw columns and Diabetes_binary are read; the 4 engineered features
are recomputed with app/features.py, the same code the API uses.

Output:
    model/model.pkl           pickle of plain numpy arrays, read by the API (no scikit-learn needed)
    model/model_metrics.json  test-set metrics for the report
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.features import MODEL_FEATURES, RAW_INPUTS, build_model_matrix  # noqa: E402
from app.forest import CompactForest  # noqa: E402

TARGET = "Diabetes_binary"
BACKGROUND_SIZE = 64   # reference rows used later to explain single predictions
SEED = 42


def find_csv(name: str) -> str:
    """ml/data/<name> first, then the EDA folder next to this backend (../eda/<name>)."""
    for folder in (ROOT / "ml" / "data", ROOT.parent / "eda"):
        if (folder / name).exists():
            return str(folder / name)
    return str(ROOT / "ml" / "data" / name)


def export_forest(forest) -> dict:
    """Copy a fitted scikit-learn forest into plain numpy arrays (see app/forest.py)."""
    assert list(forest.classes_) == [0, 1]
    lefts, rights, features, thresholds, probas, roots = [], [], [], [], [], []
    offset = 0
    for estimator in forest.estimators_:
        tree = estimator.tree_
        count = tree.node_count
        index = np.arange(count)
        leaf = tree.children_left == -1
        left = np.where(leaf, index, tree.children_left) + offset    # leaves point to themselves
        right = np.where(leaf, index, tree.children_right) + offset
        counts = tree.value[:, 0, :]
        lefts.append(left)
        rights.append(right)
        features.append(np.where(leaf, 0, tree.feature))
        thresholds.append(tree.threshold)
        probas.append(counts[:, 1] / counts.sum(axis=1))
        roots.append(offset)
        offset += count
    return {
        "left": np.concatenate(lefts).astype(np.int32),
        "right": np.concatenate(rights).astype(np.int32),
        "feature": np.concatenate(features).astype(np.int8),
        "threshold": np.concatenate(thresholds).astype(np.float64),
        "proba": np.concatenate(probas).astype(np.float32),
        "roots": np.array(roots, dtype=np.int32),
        "depth": max(e.tree_.max_depth for e in forest.estimators_),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default=find_csv("train.csv"))
    parser.add_argument("--test", default=find_csv("test.csv"))
    parser.add_argument("--out", default=str(ROOT / "model"))
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    needed = RAW_INPUTS + [TARGET]
    for name, frame in (("train", train), ("test", test)):
        missing = [c for c in needed if c not in frame.columns]
        if missing:
            sys.exit(f"{name} file is missing columns: {missing}")

    x_train = build_model_matrix(train[RAW_INPUTS].to_numpy())
    y_train = train[TARGET].to_numpy()
    x_test = build_model_matrix(test[RAW_INPUTS].to_numpy())
    y_test = test[TARGET].to_numpy()

    # Settings picked with 3-fold CV on the training split only (test stays untouched):
    # a larger min_samples_leaf gave a higher CV AUC (about 0.818 vs 0.808) and smoother
    # probabilities than the notebook's baseline (max_depth=12, no leaf limit).
    model = RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_leaf=25,
        n_jobs=-1, random_state=SEED,
    )
    model.fit(x_train, y_train)

    proba = model.predict_proba(x_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    metrics = {
        "model": "RandomForestClassifier",
        "features": MODEL_FEATURES,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "auc_roc": round(float(roc_auc_score(y_test, proba)), 4),
        "train_accuracy": round(float(accuracy_score(y_train, model.predict(x_train))), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "feature_importance": {
            name: round(float(v), 4) for name, v in zip(MODEL_FEATURES, model.feature_importances_)
        },
    }

    # Reference sample for per-prediction explanations (stored as a plain array).
    # It holds respondents WITHOUT diabetes, so every explanation reads as
    # "how you differ from a typical person without diabetes".
    no_diabetes = train[train[TARGET] == 0]
    background = no_diabetes[RAW_INPUTS].sample(BACKGROUND_SIZE, random_state=SEED).to_numpy(dtype=float)

    # The API does not need scikit-learn: it only reads these arrays.
    forest_arrays = export_forest(model)
    gap = float(np.abs(CompactForest.from_dict(forest_arrays).predict_proba1(x_test) - proba).max())
    if gap > 1e-6:
        sys.exit(f"Exported forest differs from scikit-learn by {gap}. Not saving.")
    print(f"Exported forest matches scikit-learn (max difference {gap:.1e})")

    bundle = {
        "forest": forest_arrays,
        "features": MODEL_FEATURES,
        "raw_inputs": RAW_INPUTS,
        "background": background,
        "metrics": metrics,
        "trained_with": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},  # for the record only
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "model.pkl", "wb") as handle:
        pickle.dump(bundle, handle)
    with open(out_dir / "model_metrics.json", "w") as handle:
        json.dump(metrics, handle, indent=2)

    print(json.dumps({k: v for k, v in metrics.items() if k != "feature_importance"}, indent=2))
    print("Saved", out_dir / "model.pkl")


if __name__ == "__main__":
    main()
