"""Patient results and visit history routes (shared across roles)."""

import json
from flask import Blueprint, render_template, abort, jsonify
from flask_login import current_user, login_required
from backend.database.models import Patient, Prediction, Visit
from backend.utils.clinical_recommender import (
    generate_cardiac_recommendations,
    generate_pneumonia_recommendations,
)

patients_bp = Blueprint("patients", __name__)


@patients_bp.route("/results/<int:patient_id>/visit/<int:visit_id>")
@login_required
def visit_results(patient_id: int, visit_id: int):
    from backend.app import get_models
    models  = get_models()
    patient = Patient.query.get_or_404(patient_id)
    visit   = Visit.query.get_or_404(visit_id)

    if visit.patient_id != patient.id:
        abort(404)

    _check_view_access(patient)

    heart_pred  = visit.heart_prediction
    pneumo_pred = visit.pneumonia_prediction
    heart_exp   = heart_pred.explanation  if heart_pred  else None
    pneumo_exp  = pneumo_pred.explanation if pneumo_pred else None

    global_shap = models.get("global_shap", {})

    shap_chart_data = _build_chart_data(
        heart_exp.shap_values if heart_exp else [],
        key="shap_value"
    )
    lime_chart_data = _build_chart_data(
        heart_exp.lime_values if heart_exp else [],
        key="weight"
    )

    # ── Clinical recommendations ──────────────────────────────────────────────
    cardiac_rec  = None
    pneumo_rec   = None

    if heart_pred:
        ci = visit.clinical_input
        cardiac_rec = generate_cardiac_recommendations(
            risk_tier        = heart_pred.risk_tier,
            risk_score       = heart_pred.risk_score,
            triggered_rules  = heart_pred.triggered_rules,
            top_shap         = heart_exp.shap_values[:6] if heart_exp else [],
            clinical_features= ci.to_dict() if ci else {},
            patient_history  = patient.history,
        )

    if pneumo_pred:
        ci = visit.clinical_input
        pneumo_rec = generate_pneumonia_recommendations(
            risk_tier       = pneumo_pred.risk_tier,
            risk_score      = pneumo_pred.risk_score,
            predicted_class = pneumo_pred.predicted_class,
            triggered_rules = pneumo_pred.triggered_rules,
            vitals          = {},
        )

    return render_template(
        "visit_results.html",
        patient=patient,
        visit=visit,
        heart_pred=heart_pred,
        heart_exp=heart_exp,
        pneumo_pred=pneumo_pred,
        pneumo_exp=pneumo_exp,
        global_shap_b64=global_shap.get("plot_b64"),
        shap_chart_data=shap_chart_data,
        lime_chart_data=lime_chart_data,
        risk_trend=json.dumps(patient.risk_trend),
        cardiac_rec=cardiac_rec,
        pneumo_rec=pneumo_rec,
    )


@patients_bp.route("/api/stats")
@login_required
def api_stats():
    total   = Patient.query.count()
    high    = Prediction.query.filter_by(risk_tier="HIGH").count()
    monitor = Prediction.query.filter_by(risk_tier="MONITOR").count()
    low     = Prediction.query.filter_by(risk_tier="LOW").count()
    return jsonify(total=total, high=high, monitor=monitor, low=low)


# ── helpers ───────────────────────────────────────────────────────────────────

def _build_chart_data(values: list, key: str) -> list:
    if not values:
        return []
    top = sorted(values, key=lambda x: abs(x.get(key, 0)), reverse=True)[:10]
    return [
        {
            "label": d.get("feature", ""),
            "value": round(d.get(key, 0), 4),
            "color": "#D32F2F" if d.get(key, 0) > 0 else "#1565C0",
        }
        for d in top
    ]


def _check_view_access(patient: Patient):
    from flask import abort
    role = current_user.role
    if role == "lab_staff":
        return
    if role == "doctor":
        if (patient.assigned_doctor
                and patient.assigned_doctor.user_id == current_user.id):
            return
        abort(403)
    if role == "patient":
        if patient.user_id == current_user.id:
            return
        abort(403)
    abort(403)
