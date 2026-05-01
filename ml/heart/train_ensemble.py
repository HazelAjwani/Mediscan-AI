"""
Module 2 – Heart Disease Ensemble Training
Owner  : Atharva Duse

Architecture (paper Section III-C):
  Soft-voting ensemble of three base learners:
    1. Random Forest     – 200 trees, max_features='sqrt'
    2. XGBoost           – gradient boosting, 200 estimators
    3. MLP Classifier    – 3 hidden layers (64 → 32 → output), ReLU, L2 reg

  Hyperparameter selection via GridSearchCV with
  StratifiedKFold(5) and AUC-ROC as the optimisation criterion.

  Soft voting: average the class-probability vectors of all three models.

Inputs  : data/processed/heart/  (produced by Module 1)
Outputs : saved_models/heart_rf.pkl
          saved_models/heart_xgb.pkl
          saved_models/heart_mlp.pkl
          saved_models/heart_ensemble.pkl
          data/processed/heart/eval_metrics.json
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from preprocessing.clinical_preprocessor import load_processed_data

# ──────────────────────────────────────────────────────────────────────────────
# Paths & constants
# ──────────────────────────────────────────────────────────────────────────────
MODELS_DIR = ROOT / "saved_models"
PROCESSED_DIR = ROOT / "data" / "processed" / "heart"
MODELS_DIR.mkdir(exist_ok=True)

RANDOM_SEED = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def _load_class_weights() -> dict:
    cw = json.loads((PROCESSED_DIR / "class_weights.json").read_text())
    return {int(k): float(v) for k, v in cw.items()}


def _to_numpy(X) -> np.ndarray:
    """Accept both pandas DataFrames and numpy arrays."""
    return X.values if hasattr(X, "values") else np.asarray(X)


# ──────────────────────────────────────────────────────────────────────────────
# Base learner training
# ──────────────────────────────────────────────────────────────────────────────
def train_random_forest(X_train, y_train, class_weights: dict) -> RandomForestClassifier:
    print("\n[RF]  Training Random Forest with 5-fold GridSearchCV ...")
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
    }
    base = RandomForestClassifier(
        max_features="sqrt",
        class_weight=class_weights,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    gs = GridSearchCV(base, param_grid, cv=CV, scoring="roc_auc", n_jobs=-1, verbose=0)
    # Convert to numpy so CV folds and predict calls share the same array type
    gs.fit(_to_numpy(X_train), np.asarray(y_train))
    print(f"      Best params : {gs.best_params_}")
    print(f"      CV AUC-ROC  : {gs.best_score_:.4f}")
    return gs.best_estimator_


def train_xgboost(X_train, y_train) -> XGBClassifier:
    print("\n[XGB] Training XGBoost with 5-fold GridSearchCV ...")
    # XGBoost's scale_pos_weight = count(negative) / count(positive)
    y_arr = np.asarray(y_train)
    pos_weight = float((y_arr == 0).sum()) / float((y_arr == 1).sum())

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.05, 0.1],
    }
    base = XGBClassifier(
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        random_state=RANDOM_SEED,
        verbosity=0,
    )
    gs = GridSearchCV(base, param_grid, cv=CV, scoring="roc_auc", n_jobs=-1, verbose=0)
    gs.fit(_to_numpy(X_train), np.asarray(y_train))
    print(f"      Best params : {gs.best_params_}")
    print(f"      CV AUC-ROC  : {gs.best_score_:.4f}")
    return gs.best_estimator_


def train_mlp(X_train, y_train) -> MLPClassifier:
    """
    sklearn MLPClassifier – mirrors the three-layer MLP in the paper.
    hidden_layer_sizes=(64, 32) gives input→64→32→output (3 weight layers).
    L2 regularisation (alpha) is used in place of the dropout described in
    the paper; both serve the same anti-overfitting purpose.
    early_stopping=True reserves 10% of training data as an internal val set.
    """
    print("\n[MLP] Training MLP Classifier with 5-fold GridSearchCV ...")
    param_grid = {
        "hidden_layer_sizes": [(64, 32), (128, 64, 32)],
        "alpha": [0.0001, 0.001, 0.01],
        "learning_rate_init": [0.001, 0.005],
    }
    base = MLPClassifier(
        activation="relu",
        solver="adam",
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=RANDOM_SEED,
    )
    gs = GridSearchCV(base, param_grid, cv=CV, scoring="roc_auc", n_jobs=-1, verbose=0)
    gs.fit(_to_numpy(X_train), np.asarray(y_train))
    print(f"      Best params : {gs.best_params_}")
    print(f"      CV AUC-ROC  : {gs.best_score_:.4f}")
    return gs.best_estimator_


# ──────────────────────────────────────────────────────────────────────────────
# Soft-voting ensemble
# ──────────────────────────────────────────────────────────────────────────────
class SoftVotingEnsemble:
    """
    Averages class-probability vectors from all three base learners.
    Mirrors the soft-voting scheme described in paper Section III-C:
      'Soft voting averages the class probability estimates of all three
       classifiers, which empirically outperforms any single learner.'
    """

    def __init__(self, rf: RandomForestClassifier, xgb: XGBClassifier, mlp: MLPClassifier):
        self.rf = rf
        self.xgb = xgb
        self.mlp = mlp
        self.estimators_ = [rf, xgb, mlp]
        self.estimator_names_ = ["RandomForest", "XGBoost", "MLP"]

    def predict_proba(self, X) -> np.ndarray:
        X_np = _to_numpy(X)
        probas = [est.predict_proba(X_np) for est in self.estimators_]
        return np.mean(probas, axis=0)

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────────────────────────
def evaluate(name: str, model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(_to_numpy(X_test))[:, 1]
    return {
        "name": name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "auc_roc": float(roc_auc_score(y_test, y_proba)),
    }


def print_results_table(results: list[dict]) -> None:
    print("\n" + "=" * 76)
    print("  Model Evaluation – Test Set (61 patients, 80/20 stratified split)")
    print("=" * 76)
    hdr = f"  {'Model':<24} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'AUC-ROC':>9}"
    print(hdr)
    print("  " + "-" * 72)
    for r in results:
        marker = " ◀  ← ensemble" if "Ensemble" in r["name"] else ""
        row = (
            f"  {r['name']:<24} {r['accuracy']:>9.4f} {r['precision']:>10.4f} "
            f"{r['recall']:>8.4f} {r['f1']:>8.4f} {r['auc_roc']:>9.4f}{marker}"
        )
        print(row)
    print("=" * 76)
    ensemble_auc = next(r["auc_roc"] for r in results if "Ensemble" in r["name"])
    print(f"\n  Paper target → Accuracy: 0.872  |  AUC-ROC: 0.91")
    print(f"  Achieved     → Accuracy: {next(r['accuracy'] for r in results if 'Ensemble' in r['name']):.4f}"
          f"  |  AUC-ROC: {ensemble_auc:.4f}")


# ──────────────────────────────────────────────────────────────────────────────
# Persistence
# ──────────────────────────────────────────────────────────────────────────────
def save_models(
    rf: RandomForestClassifier,
    xgb: XGBClassifier,
    mlp: MLPClassifier,
    ensemble: SoftVotingEnsemble,
    results: list[dict],
) -> None:
    joblib.dump(rf, MODELS_DIR / "heart_rf.pkl")
    joblib.dump(xgb, MODELS_DIR / "heart_xgb.pkl")
    joblib.dump(mlp, MODELS_DIR / "heart_mlp.pkl")
    joblib.dump(ensemble, MODELS_DIR / "heart_ensemble.pkl")

    metrics_path = PROCESSED_DIR / "eval_metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2))

    print(f"\n[save] Models written to  : {MODELS_DIR}/")
    print(f"[save] heart_rf.pkl  |  heart_xgb.pkl  |  heart_mlp.pkl  |  heart_ensemble.pkl")
    print(f"[save] Metrics written to : {metrics_path}")


def load_ensemble() -> SoftVotingEnsemble:
    """
    Reconstruct the SoftVotingEnsemble from the three individually-saved models.
    This avoids pickle module-path issues that arise when heart_ensemble.pkl is
    loaded from a different module (the wrapper class would not resolve correctly).
    """
    rf, xgb, mlp = load_individual_models()
    return SoftVotingEnsemble(rf, xgb, mlp)


def load_individual_models() -> tuple:
    """Load individual models. Used by SHAP (needs the RF specifically)."""
    rf = joblib.load(MODELS_DIR / "heart_rf.pkl")
    xgb = joblib.load(MODELS_DIR / "heart_xgb.pkl")
    mlp = joblib.load(MODELS_DIR / "heart_mlp.pkl")
    return rf, xgb, mlp


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    print("=" * 60)
    print("MediScan AI – Module 2: Heart Disease Ensemble Training")
    print("=" * 60)

    X_train, X_test, y_train, y_test = load_processed_data()
    class_weights = _load_class_weights()

    print(f"\nData  : X_train={X_train.shape}  X_test={X_test.shape}")
    print(f"Labels: train positive={int(y_train.sum())}  test positive={int(y_test.sum())}")

    rf = train_random_forest(X_train, y_train, class_weights)
    xgb = train_xgboost(X_train, y_train)
    mlp = train_mlp(X_train, y_train)

    ensemble = SoftVotingEnsemble(rf, xgb, mlp)

    X_test_np = _to_numpy(X_test)
    results = [
        evaluate("Random Forest",        rf,       X_test_np, y_test),
        evaluate("XGBoost",              xgb,      X_test_np, y_test),
        evaluate("MLP",                  mlp,      X_test_np, y_test),
        evaluate("Soft-Voting Ensemble", ensemble, X_test_np, y_test),
    ]

    print_results_table(results)
    save_models(rf, xgb, mlp, ensemble, results)

    # Detailed classification report for the ensemble
    y_pred_ens = ensemble.predict(X_test_np)
    print("\nClassification Report (Soft-Voting Ensemble):")
    print(classification_report(y_test, y_pred_ens, target_names=["No Disease", "Disease"]))

    print("[done] Module 2 – Heart Disease training complete.\n")


if __name__ == "__main__":
    # IMPORTANT: always invoke as a module so joblib pickles the correct class path:
    #   python3 -m ml.heart.train_ensemble        (correct)
    #   python3 ml/heart/train_ensemble.py         (works but breaks load_ensemble)
    main()
