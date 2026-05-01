"""
Module 3 – LIME Explainability
Owner  : Hazel Ajwani

LIME fits a locally faithful linear surrogate model in the neighbourhood of
the input point, providing an independent second opinion on feature attribution.

Paper reference (Section III-D):
  'LIME augments this by fitting a locally faithful linear surrogate model
   within a neighbourhood of the input point, providing an independent second
   opinion on feature attribution that is particularly informative for edge
   cases where ensemble members disagree.'
"""

import base64
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import lime
import lime.lime_tabular

from ml.heart.train_ensemble import load_ensemble, _to_numpy
from preprocessing.clinical_preprocessor import load_processed_data

PROCESSED_DIR = ROOT / "data" / "processed" / "heart"

POSITIVE_COLOR = "#D32F2F"   # red  — increases disease probability
NEGATIVE_COLOR = "#1565C0"   # blue — decreases disease probability


# ──────────────────────────────────────────────────────────────────────────────
# Utility
# ──────────────────────────────────────────────────────────────────────────────
def _fig_to_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    buf.close()
    plt.close(fig)
    return b64


# ──────────────────────────────────────────────────────────────────────────────
# Explainer factory
# ──────────────────────────────────────────────────────────────────────────────
def build_lime_explainer(X_train: np.ndarray, feature_names: list):
    """
    Create a LimeTabularExplainer trained on the feature distribution of
    the training set.  The explainer needs to know the distribution in order
    to perturb inputs sensibly when generating the local neighbourhood.
    """
    return lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        class_names=["No Disease", "Disease"],
        mode="classification",
        discretize_continuous=True,
        random_state=42,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Per-patient LIME explanation
# ──────────────────────────────────────────────────────────────────────────────
def explain_patient(
    lime_explainer,
    ensemble,
    patient_vector: np.ndarray,
    feature_names: list,
    num_features: int = 10,
    num_samples: int = 500,
) -> dict:
    """
    Generate LIME explanation for a single patient.

    Parameters
    ----------
    lime_explainer : LimeTabularExplainer (from build_lime_explainer)
    ensemble       : SoftVotingEnsemble (from train_ensemble)
    patient_vector : 1-D numpy array, shape (n_features,)
    num_features   : how many features to show in the explanation
    num_samples    : neighbourhood size for local surrogate fitting

    Returns
    -------
    dict
        plot_b64  : base64 PNG bar chart
        data      : list of {'feature', 'weight', 'direction'} sorted by |weight|
        intercept : float — local linear model intercept for Disease class
        score     : float — LIME local model's prediction for Disease class
    """
    patient_1d = np.atleast_1d(patient_vector).flatten()

    exp = lime_explainer.explain_instance(
        data_row=patient_1d,
        predict_fn=ensemble.predict_proba,
        num_features=num_features,
        num_samples=num_samples,
        labels=(1,),              # explain the Disease class (label index 1)
    )

    # Feature weights for the Disease class
    fw_list = exp.as_list(label=1)            # [(feature_condition_str, weight), ...]
    features = [fw[0] for fw in fw_list]
    weights  = [fw[1] for fw in fw_list]

    # Sort by |weight| ascending (so largest bar is at top in horizontal chart)
    pairs = sorted(zip(features, weights), key=lambda x: abs(x[1]))
    feats_s, weights_s = zip(*pairs) if pairs else ([], [])

    colors = [POSITIVE_COLOR if w > 0 else NEGATIVE_COLOR for w in weights_s]

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(
        range(len(feats_s)), list(weights_s),
        color=colors, edgecolor="white", height=0.65,
    )
    ax.set_yticks(range(len(feats_s)))
    ax.set_yticklabels(list(feats_s), fontsize=9)
    ax.axvline(0, color="black", linewidth=0.8)

    # Annotate bar values
    for bar, val in zip(bars, weights_s):
        ax.text(
            val + (0.002 if val >= 0 else -0.002),
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}",
            va="center", ha="left" if val >= 0 else "right",
            fontsize=8,
        )

    ax.set_xlabel(
        "LIME Feature Weight  (signed contribution to Disease prediction)",
        fontsize=10,
    )
    ax.set_title(
        "LIME Local Surrogate Explanation\n"
        "Red = increases disease probability  ▶  Blue = decreases",
        fontweight="bold", fontsize=12,
    )

    # Legend patches
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=POSITIVE_COLOR, label="Increases Disease risk"),
        Patch(facecolor=NEGATIVE_COLOR, label="Decreases Disease risk"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=9)
    plt.tight_layout()

    # intercept and local_pred are dicts keyed by label index in newer LIME versions
    raw_intercept = exp.intercept
    if isinstance(raw_intercept, dict):
        intercept = float(raw_intercept.get(1, raw_intercept.get(0, 0.0)))
    elif hasattr(raw_intercept, "__len__") and len(raw_intercept) > 1:
        intercept = float(raw_intercept[1])
    else:
        intercept = float(raw_intercept)

    raw_local = getattr(exp, "local_pred", None)
    if raw_local is None:
        local_pred = None
    elif isinstance(raw_local, dict):
        local_pred = float(raw_local.get(1, raw_local.get(0, 0.0)))
    else:
        local_pred = float(raw_local[0] if len(raw_local) == 1 else raw_local[1])

    return {
        "plot_b64": _fig_to_base64(fig),
        "data": [
            {
                "feature": f,
                "weight": round(float(w), 5),
                "direction": "positive" if w > 0 else "negative",
            }
            for f, w in zip(features, weights)
        ],
        "intercept": round(intercept, 5),
        "local_prediction": round(local_pred, 5) if local_pred is not None else None,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Entry point — demo / smoke test
# ──────────────────────────────────────────────────────────────────────────────
def run_demo() -> None:
    print("=" * 60)
    print("MediScan AI – Module 3: LIME Explainability Demo")
    print("=" * 60)

    ensemble = load_ensemble()
    X_train, X_test, _, y_test = load_processed_data()
    feature_names: list = json.loads((PROCESSED_DIR / "feature_names.json").read_text())

    X_train_np = _to_numpy(X_train)
    X_test_np  = _to_numpy(X_test)

    lime_explainer = build_lime_explainer(X_train_np, feature_names)

    # Pick a disease patient
    disease_indices = [i for i, v in enumerate(y_test.values) if v == 1]
    idx = disease_indices[0] if disease_indices else 0

    print(f"\n[patient] LIME explanation for test patient #{idx}  "
          f"(true label={y_test.iloc[idx]}) ...")
    result = explain_patient(lime_explainer, ensemble, X_test_np[idx], feature_names)

    print("  Top 5 LIME features:")
    sorted_data = sorted(result["data"], key=lambda x: abs(x["weight"]), reverse=True)
    for item in sorted_data[:5]:
        arrow = "▲" if item["direction"] == "positive" else "▼"
        print(f"    {arrow} {item['feature']:25s}  weight={item['weight']:+.4f}")

    out = PROCESSED_DIR / "lime_patient_explanation.png"
    out.write_bytes(base64.b64decode(result["plot_b64"]))
    print(f"  Plot saved → {out}")

    print("\n[done] LIME demo complete.\n")


if __name__ == "__main__":
    run_demo()
