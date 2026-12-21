"""Turn the notebook's saved model into model/model.pkl for the web app.

The notebook (classification_v3) saves diabetes_model.joblib: a scikit-learn pipeline that
needs scikit-learn, xgboost and scipy (over 200 MB) to run. This script copies what the web
app needs into plain arrays, so the server only needs numpy, and checks that the copy gives
the same probabilities as the original pipeline.

Run it on your own computer (not on the server):

    pip install -r requirements-train.txt
    python ml/export_model.py --model path/to/diabetes_model.joblib

Put diabetes_features.py (also saved by the notebook) in the same folder as the .joblib,
because joblib needs it to open the model. model_metadata.json from the same folder is read
for the scores. Training data defaults to ../eda/train.csv and ../eda/test.csv.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.arrays import pack, pack_tree  # noqa: E402
from app.boost import CompactBoost  # noqa: E402
from app.features import RAW_INPUTS, build_model_matrix, derive_columns  # noqa: E402

TARGET = "Diabetes_binary"
BACKGROUND_SIZE = 32   # reference rows used to explain single predictions


# ---- reading the fitted pieces -------------------------------------------------------------

def trees_from_xgboost_json(doc: dict) -> dict:
    """Read the trees out of an XGBoost JSON model (booster.save_raw(raw_format="json"))."""
    learner = doc["learner"]
    if learner["objective"]["name"] != "binary:logistic":
        raise ValueError(f"expected binary:logistic, got {learner['objective']['name']}")
    model = learner["gradient_booster"]["model"]
    if any(model.get("tree_info", [])):
        raise ValueError("model has more than one output group")

    lefts, rights, features, thresholds, values, roots = [], [], [], [], [], []
    offset, depth = 0, 0
    for tree in model["trees"]:
        left = np.asarray(tree["left_children"], dtype=np.int64)
        right = np.asarray(tree["right_children"], dtype=np.int64)
        feature = np.asarray(tree["split_indices"], dtype=np.int64)
        cond = np.asarray(tree["split_conditions"], dtype=np.float64)
        weights = np.asarray(tree["base_weights"], dtype=np.float64)
        if any(int(t) != 0 for t in tree.get("split_type", [])):
            raise ValueError("categorical splits are not supported")

        index = np.arange(len(left))
        leaf = left == -1
        # for a leaf, split_conditions holds its value (learning rate already applied)
        if not np.allclose(cond[leaf], weights[leaf], atol=1e-6):
            raise ValueError("leaf values disagree between split_conditions and base_weights")
        lefts.append(np.where(leaf, index, left) + offset)       # leaves point to themselves
        rights.append(np.where(leaf, index, right) + offset)
        features.append(np.where(leaf, 0, feature))
        thresholds.append(np.where(leaf, 0.0, cond))
        values.append(np.where(leaf, cond, 0.0))
        roots.append(offset)
        offset += len(left)

        # depth of this tree, walking from the root
        stack = [(0, 0)]
        while stack:
            node, d = stack.pop()
            depth = max(depth, d)
            if not leaf[node]:
                stack += [(int(left[node]), d + 1), (int(right[node]), d + 1)]

    return {
        "left": np.concatenate(lefts).astype(np.int32),
        "right": np.concatenate(rights).astype(np.int32),
        "feature": np.concatenate(features).astype(np.int16),
        "threshold": np.concatenate(thresholds).astype(np.float32),
        "value": np.concatenate(values).astype(np.float32),
        "roots": np.asarray(roots, dtype=np.int32),
        "depth": depth,
    }


def scaling_from_prep(prep) -> dict:
    """Per-column scaling of the fitted ColumnTransformer, as ((x - center) / scale) * mul + add."""
    from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, RobustScaler

    columns, center, scale, mul, add = [], [], [], [], []
    for name, transformer, cols in prep.transformers_:
        if name == "remainder" or transformer == "drop":
            continue
        for j, col in enumerate(cols):
            columns.append(col)
            c, s, m, a = 0.0, 1.0, 1.0, 0.0
            if isinstance(transformer, RobustScaler):
                c, s = transformer.center_[j], transformer.scale_[j]
            elif isinstance(transformer, MinMaxScaler):
                m, a = transformer.scale_[j], transformer.min_[j]
            elif isinstance(transformer, FunctionTransformer) and transformer.func is None:
                pass                      # a fitted "passthrough" shows up as an identity FunctionTransformer
            elif not (isinstance(transformer, str) and transformer == "passthrough"):
                raise ValueError(f"unsupported step '{name}': {type(transformer).__name__}")
            center.append(c), scale.append(s), mul.append(m), add.append(a)

    if list(prep.get_feature_names_out()) != columns:
        raise ValueError("column order of the preprocessor does not match")
    return {"columns": columns, "center": np.array(center), "scale": np.array(scale),
            "mul": np.array(mul), "add": np.array(add)}


# ---- the export ----------------------------------------------------------------------------

def export(pipe, metadata: dict, train_df, test_df, out_dir: Path, tolerance: float = 1e-4) -> dict:
    """Convert a fitted pipeline (features -> prep -> XGBoost) and verify the copy."""
    from sklearn.metrics import accuracy_score, roc_auc_score

    xgb = pipe.named_steps["model"]
    if not hasattr(xgb, "get_booster"):
        raise SystemExit("The final model in this file is not XGBoost; this script only handles XGBoost.")

    wanted = metadata.get("input_columns", RAW_INPUTS)
    if list(wanted) != RAW_INPUTS:
        raise SystemExit(f"The model asks these questions: {list(wanted)}\n"
                         f"app/features.py expects:           {RAW_INPUTS}")

    spec = scaling_from_prep(pipe.named_steps["prep"])
    known = derive_columns(np.zeros((1, len(RAW_INPUTS))))
    missing = [c for c in spec["columns"] if c not in known]
    if missing:
        raise SystemExit(f"app/features.py cannot build these model columns: {missing}")

    doc = json.loads(bytes(xgb.get_booster().save_raw(raw_format="json")))
    arrays = trees_from_xgboost_json(doc)

    x_raw = test_df[RAW_INPUTS]
    y_test = test_df[TARGET].to_numpy()

    # 1) my numpy features + scaling must equal the pipeline's own
    mine = build_model_matrix(x_raw.to_numpy(), spec)
    theirs = np.asarray(pipe[:-1].transform(x_raw), dtype=np.float64)
    gap = float(np.abs(mine - theirs).max())
    if gap > 1e-6:
        raise SystemExit(f"Features differ from the pipeline's by {gap}. Not saving.")
    print(f"features + scaling match the pipeline (max difference {gap:.1e})")

    # 2) the base margin is whatever XGBoost adds before the trees; read it off the model
    trees_only = CompactBoost(**arrays, base_margin=0.0).predict_margin(mine)
    offset = np.asarray(xgb.predict(theirs, output_margin=True), dtype=np.float64) - trees_only
    base_margin = float(np.median(offset))
    if np.abs(offset - base_margin).max() > 1e-3:
        raise SystemExit("Margins do not line up with a constant base score. Not saving.")

    # 3) final probabilities must match the original pipeline
    boost = CompactBoost(**arrays, base_margin=base_margin)
    p_mine = boost.predict_proba1(mine)
    p_pipe = pipe.predict_proba(x_raw)[:, 1]
    gap = float(np.abs(p_mine - p_pipe).max())
    if gap > tolerance:
        raise SystemExit(f"Probabilities differ from the pipeline's by {gap}. Not saving.")
    print(f"probabilities match the pipeline (max difference {gap:.1e}) on {len(x_raw)} test rows")

    # Reference rows for the explanations: people WITHOUT diabetes, picked evenly across the
    # range of model scores (one row from each equal-sized slice). That keeps the reference
    # average equal to the real average of all such people, which a random pick does not.
    pool = train_df[train_df[TARGET] == 0][RAW_INPUTS].to_numpy(dtype=float)
    pool_scores = boost.predict_proba1(build_model_matrix(pool, spec))
    order = np.argsort(pool_scores, kind="stable")
    picks = order[((np.arange(BACKGROUND_SIZE) + 0.5) / BACKGROUND_SIZE * len(order)).astype(int)]
    background = pool[picks]

    metrics = {
        "model": metadata.get("model", "XGBoost"),
        "stage": metadata.get("stage"),
        "inputs": RAW_INPUTS,
        "model_columns": spec["columns"],
        "n_trees": len(arrays["roots"]),
        "reference_mean_score": round(float(pool_scores.mean()) * 100, 1),
        "test_rows": int(len(test_df)),
        "test_accuracy": round(float(accuracy_score(y_test, p_mine >= 0.5)), 4),
        "test_auc_roc": round(float(roc_auc_score(y_test, p_mine)), 4),
        "thresholds": metadata.get("thresholds"),
        "uncertain_range": metadata.get("uncertain_range"),
        "cv_accuracy": metadata.get("cv_accuracy"),
        "notebook_test": metadata.get("test"),
        "confident_subset": metadata.get("confident_subset"),
        "sklearn_version_of_original": metadata.get("sklearn_version"),
    }
    bundle = {
        "boost": {**pack_tree(arrays), "base_margin": base_margin},
        "spec": {"columns": spec["columns"], **{k: pack(spec[k]) for k in ("center", "scale", "mul", "add")}},
        "raw_inputs": RAW_INPUTS,
        "background": pack(background),
        "metrics": metrics,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "model.pkl", "wb") as handle:
        pickle.dump(bundle, handle)
    with open(out_dir / "model_metrics.json", "w") as handle:
        json.dump(metrics, handle, indent=2)
    print("Saved", out_dir / "model.pkl")
    return metrics


def find_csv(name: str) -> str:
    for folder in (ROOT / "ml" / "data", ROOT.parent / "eda"):
        if (folder / name).exists():
            return str(folder / name)
    return str(ROOT / "ml" / "data" / name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="diabetes_model.joblib from the notebook")
    parser.add_argument("--metadata", help="model_metadata.json (default: next to the model)")
    parser.add_argument("--train", default=find_csv("train.csv"))
    parser.add_argument("--test", default=find_csv("test.csv"))
    parser.add_argument("--out", default=str(ROOT / "model"))
    args = parser.parse_args()

    import joblib
    import pandas as pd

    model_path = Path(args.model).resolve()
    sys.path.insert(0, str(model_path.parent))          # joblib needs diabetes_features.py
    pipe = joblib.load(model_path)

    meta_path = Path(args.metadata) if args.metadata else model_path.with_name("model_metadata.json")
    metadata = json.load(open(meta_path)) if meta_path.exists() else {}
    if not metadata:
        print(f"note: {meta_path} not found, scores will be missing from model_metrics.json")

    export(pipe, metadata, pd.read_csv(args.train), pd.read_csv(args.test), Path(args.out))


if __name__ == "__main__":
    main()
