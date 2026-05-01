"""
Module 3 – SHAP Explainability
Owner  : Hazel Ajwani

Produces two types of explanations for every cardiac prediction:
  1. Global bar chart  — mean |SHAP value| aggregated over the test set
                         (shows which features matter most across all patients)
  2. Per-patient waterfall — signed SHAP values for a single patient
                         (shows exactly why this patient received their score)

Both are returned as base64-encoded PNG strings (embeddable directly in
HTML <img> tags) AND as structured data lists (for Chart.js rendering).

Paper reference (Section III-D):
  'For every structured-data prediction, the system computes TreeExplainer
   SHAP values using the Random Forest base learner, producing both a global
   feature-importance bar chart and a per-patient waterfall plot.'
"""

import base64
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe for Flask server
import matplotlib.pyplot as plt
import numpy as np
import shap

from ml.heart.train_ensemble import load_individual_models, _to_numpy
from preprocessing.clinical_preprocessor import load_processed_data

PROCESSED_DIR = ROOT / "data" / "processed" / "heart"

# Colour palette: red = pushes toward disease, blue = pushes away
POSITIVE_COLOR = "#D32F2F"
NEGATIVE_COLOR = "#1565C0"


# ──────────────────────────────────────────────────────────────────────────────
# Utility
# ──────────────────────────────────────────────────────────────────────────────
def _fig_to_base64(fig: plt.Figure) -> str:
    """Encode a matplotlib figure as a base64 PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    buf.close()
    plt.close(fig)
    return b64


def _get_shap_values_class1(explainer, X: np.ndarray) -> np.ndarray:
    """
    Extract SHAP values for class 1 (disease) robustly across SHAP versions.
    TreeExplainer returns either a list [shap_0, shap_1] or a 3-D array
    depending on SHAP version and model type.
    """
    raw = explainer.shap_values(X)
    if isinstance(raw, list):
        return raw[1]                      # [class_0, class_1] → take class_1
    if raw.ndim == 3:
        return raw[:, :, 1]               # (n, features, classes) → class_1
    return raw                             # already (n, features) binary


# ──────────────────────────────────────────────────────────────────────────────
# Explainer factory
# ──────────────────────────────────────────────────────────────────────────────
def build_shap_explainer(rf):
    """Return a shap.TreeExplainer fitted on the Random Forest."""
    return shap.TreeExplainer(rf)


# ──────────────────────────────────────────────────────────────────────────────
# Global feature importance
# ──────────────────────────────────────────────────────────────────────────────
def global_feature_importance(
    rf,
    X_test: np.ndarray,
    feature_names: list,
    top_n: int = 15,
) -> dict:
    """
    Aggregate mean |SHAP| across all test patients → global importance bar chart.

    Returns
    -------
    dict
        plot_b64  : base64 PNG of the horizontal bar chart
        data      : list of {'feature', 'importance'} sorted descending
    """
    explainer = build_shap_explainer(rf)
    sv = _get_shap_values_class1(explainer, X_test)   # (n_patients, n_features)

    mean_abs = np.abs(sv).mean(axis=0)                 # (n_features,)
    grand_mean = float(mean_abs.mean())

    # Sort descending by importance, take top N
    idx = np.argsort(mean_abs)[::-1][:top_n]
    top_feats = [feature_names[i] for i in idx]
    top_vals  = mean_abs[idx].tolist()

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 6))

    colors = [POSITIVE_COLOR if v > grand_mean else NEGATIVE_COLOR for v in top_vals]
    ax.barh(
        range(len(top_feats)), top_vals[::-1],
        color=colors[::-1], edgecolor="white", height=0.65,
    )
    ax.set_yticks(range(len(top_feats)))
    ax.set_yticklabels(top_feats[::-1], fontsize=10)
    ax.set_xlabel("Mean |SHAP value|  (impact on model output)", fontsize=11)
    ax.set_title(
        "Global Feature Importance — SHAP (TreeExplainer)\n"
        f"Aggregated over {len(X_test)} test patients",
        fontweight="bold", fontsize=12,
    )
    ax.axvline(grand_mean, color="grey", linestyle="--", linewidth=1.2,
               label=f"Mean importance ({grand_mean:.3f})")
    ax.legend(fontsize=9)
    plt.tight_layout()

    return {
        "plot_b64": _fig_to_base64(fig),
        "data": [{"feature": f, "importance": round(v, 5)}
                 for f, v in zip(top_feats, top_vals)],
    }


# ──────────────────────────────────────────────────────────────────────────────
# Per-patient waterfall
# ──────────────────────────────────────────────────────────────────────────────
def patient_waterfall(
    rf,
    patient_vector: np.ndarray,
    feature_names: list,
    top_k: int = 12,
) -> dict:
    """
    Generate a SHAP waterfall plot for a single patient prediction.

    Parameters
    ----------
    patient_vector : np.ndarray, shape (n_features,) or (1, n_features)

    Returns
    -------
    dict
        plot_b64         : base64 PNG waterfall chart
        shap_values      : list of {'feature', 'raw_value', 'shap_value'}
        base_value       : float — average model output (expected value)
        prediction_value : float — this patient's model output
        top_contributors : list of top-3 feature names (for the risk alert banner)
    """
    explainer = build_shap_explainer(rf)
    patient_2d = np.atleast_2d(patient_vector)
    sv = _get_shap_values_class1(explainer, patient_2d)[0]   # (n_features,)

    # Expected value for class 1
    ev = explainer.expected_value
    base_val = float(ev[1] if isinstance(ev, (list, np.ndarray)) else ev)
    pred_val = float(base_val + sv.sum())

    # Rank by |SHAP|
    order = np.argsort(np.abs(sv))[::-1]
    top_idx = order[:top_k]

    sv_top   = sv[top_idx]
    fn_top   = [feature_names[i] for i in top_idx]
    fv_top   = [float(patient_2d[0][i]) for i in top_idx]

    # ── Waterfall chart ───────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = [POSITIVE_COLOR if v > 0 else NEGATIVE_COLOR for v in sv_top]
    y_labels = [f"{fn}  =  {fv:.2f}" for fn, fv in zip(fn_top[::-1], fv_top[::-1])]

    ax.barh(
        range(len(fn_top)), sv_top[::-1],
        color=colors[::-1], edgecolor="white", height=0.65,
    )
    ax.set_yticks(range(len(fn_top)))
    ax.set_yticklabels(y_labels, fontsize=9)
    ax.axvline(0, color="black", linewidth=0.8)

    # Annotate values on bars
    for i, val in enumerate(sv_top[::-1]):
        ax.text(
            val + (0.003 if val >= 0 else -0.003),
            i, f"{val:+.3f}",
            va="center", ha="left" if val >= 0 else "right",
            fontsize=8, color="black",
        )

    ax.set_xlabel(
        f"SHAP Value  |  Base: {base_val:.3f}  →  Prediction: {pred_val:.3f}",
        fontsize=10,
    )
    ax.set_title(
        "Per-Patient SHAP Explanation\n"
        "Red = pushes toward Disease ▶  Blue = pushes toward No Disease",
        fontweight="bold", fontsize=12,
    )
    plt.tight_layout()

    top_contributors = [feature_names[i] for i in order[:3]]

    return {
        "plot_b64": _fig_to_base64(fig),
        "shap_values": [
            {
                "feature": feature_names[i],
                "raw_value": float(patient_2d[0][i]),
                "shap_value": round(float(sv[i]), 5),
            }
            for i in range(len(feature_names))
        ],
        "base_value": round(base_val, 4),
        "prediction_value": round(pred_val, 4),
        "top_contributors": top_contributors,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Entry point — demo / smoke test
# ──────────────────────────────────────────────────────────────────────────────
def run_demo() -> None:
    print("=" * 60)
    print("MediScan AI – Module 3: SHAP Explainability Demo")
    print("=" * 60)

    rf, _, _ = load_individual_models()
    _, X_test, _, y_test = load_processed_data()
    feature_names: list = json.loads((PROCESSED_DIR / "feature_names.json").read_text())
    X_test_np = _to_numpy(X_test)

    # ── Global ────────────────────────────────────────────────────────────────
    print("\n[global] Computing SHAP global feature importances ...")
    g = global_feature_importance(rf, X_test_np, feature_names)
    print("  Top 5 features:")
    for item in g["data"][:5]:
        print(f"    {item['feature']:20s}  importance={item['importance']:.4f}")

    out_g = PROCESSED_DIR / "shap_global_importance.png"
    out_g.write_bytes(base64.b64decode(g["plot_b64"]))
    print(f"  Plot saved → {out_g}")

    # ── Per-patient (high-risk) ───────────────────────────────────────────────
    # Find the first patient with true label = 1 (disease)
    disease_indices = [i for i, v in enumerate(y_test.values) if v == 1]
    idx = disease_indices[0] if disease_indices else 0

    print(f"\n[patient] Waterfall for test patient #{idx}  (true label={y_test.iloc[idx]}) ...")
    w = patient_waterfall(rf, X_test_np[idx], feature_names)
    print(f"  Base value     : {w['base_value']:.4f}")
    print(f"  Prediction     : {w['prediction_value']:.4f}")
    print(f"  Top contributors: {w['top_contributors']}")

    out_w = PROCESSED_DIR / "shap_patient_waterfall.png"
    out_w.write_bytes(base64.b64decode(w["plot_b64"]))
    print(f"  Plot saved → {out_w}")

    print("\n[done] SHAP demo complete.\n")


if __name__ == "__main__":
    run_demo()
