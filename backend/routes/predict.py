"""
Prediction route — Visit-based prediction pipeline.

POST /predict/<patient_id>
  1. Validate clinical form fields
  2. Create a new Visit record (visit_number = latest + 1)
  3. Save ClinicalInput
  4. Preprocess → ensemble → SHAP + LIME → risk score
  5. Save Prediction + Explanation
  6. Fire Notification if tier is HIGH or MONITOR
  7. Handle optional X-ray → ResNet-18 + Grad-CAM
  8. Redirect to results page for this visit
"""

import base64
import json
import uuid
from pathlib import Path

from flask import (Blueprint, current_app, flash, redirect,
                   render_template, request, url_for)
from flask_login import current_user, login_required

from backend.database.db import db
from backend.database.models import (
    ClinicalInput, Explanation, Notification,
    Patient, Prediction, Visit,
)

predict_bp = Blueprint("predict", __name__)
ROOT = Path(__file__).resolve().parent.parent.parent


# ── GET new-visit form ────────────────────────────────────────────────────────

@predict_bp.route("/patient/<int:patient_id>/new-visit")
@login_required
def new_visit_form(patient_id: int):
    patient = Patient.query.get_or_404(patient_id)
    _require_access(patient)
    return render_template("new_visit.html", patient=patient)


# ── POST /predict/<patient_id> ────────────────────────────────────────────────

@predict_bp.route("/patient/<int:patient_id>/predict", methods=["POST"])
@login_required
def predict(patient_id: int):
    from backend.app import get_models
    from backend.utils.risk_scorer import compute_heart_risk, compute_pneumonia_risk
    from explainability.lime_explainer import explain_patient
    from explainability.shap_explainer import patient_waterfall
    from preprocessing.clinical_preprocessor import preprocess_single_patient

    patient = Patient.query.get_or_404(patient_id)
    _require_access(patient)

    models = get_models()

    # ── 1. Parse form ─────────────────────────────────────────────────────────
    f = request.form
    try:
        raw = {
            "age":      float(f["age"]),
            "sex":      float(f["sex"]),
            "cp":       float(f["cp"]),
            "trestbps": float(f["trestbps"]),
            "chol":     float(f["chol"]),
            "fbs":      float(f["fbs"]),
            "restecg":  float(f["restecg"]),
            "thalach":  float(f["thalach"]),
            "exang":    float(f["exang"]),
            "oldpeak":  float(f["oldpeak"]),
            "slope":    float(f["slope"]),
            "ca":       float(f.get("ca", 0)),
            "thal":     float(f.get("thal", 3)),
        }
    except (KeyError, ValueError) as e:
        flash(f"Invalid form data: {e}", "error")
        return redirect(url_for("predict.new_visit_form", patient_id=patient_id))

    notes = f.get("notes", "").strip()

    # ── 2. Create Visit ───────────────────────────────────────────────────────
    visit_number = len(patient.visits) + 1
    visit = Visit(
        patient_id     = patient.id,
        recorded_by_id = current_user.id,
        visit_number   = visit_number,
        notes          = notes or None,
    )
    db.session.add(visit)
    db.session.flush()

    # ── 3. Save ClinicalInput ─────────────────────────────────────────────────
    ci = ClinicalInput(visit_id=visit.id, **raw)
    db.session.add(ci)

    # ── 4. Preprocess + predict ───────────────────────────────────────────────
    X       = preprocess_single_patient(raw)
    X_1d    = X[0]
    feature_names = models["feature_names"]

    prob_heart   = float(models["ensemble"].predict_proba(X)[0, 1])
    pred_class   = "Disease" if prob_heart >= 0.5 else "No Disease"

    shap_result  = patient_waterfall(models["rf"], X_1d, feature_names)
    lime_result  = explain_patient(
        models["lime_explainer"], models["ensemble"], X_1d, feature_names,
        num_features=10, num_samples=500,
    )
    heart_risk   = compute_heart_risk(prob_heart, raw)

    # ── 5. Save Prediction + Explanation ─────────────────────────────────────
    pred = Prediction(
        visit_id        = visit.id,
        disease_type    = "heart",
        predicted_class = pred_class,
        probability     = prob_heart,
        risk_score      = heart_risk.score,
        risk_tier       = heart_risk.tier,
        risk_tier_label = heart_risk.tier_label,
        risk_tier_color = heart_risk.tier_color,
        risk_tier_bg    = heart_risk.tier_bg_color,
    )
    pred.triggered_rules = heart_risk.triggered_rules
    db.session.add(pred)
    db.session.flush()

    exp = Explanation(prediction_id=pred.id)
    exp.shap_waterfall_b64 = shap_result["plot_b64"]
    exp.lime_b64           = lime_result["plot_b64"]
    exp.top_contributors   = shap_result["top_contributors"]
    exp.shap_values        = shap_result["shap_values"]
    exp.lime_values        = lime_result["data"]
    db.session.add(exp)

    # ── 6. Fire in-app notification + email alert ────────────────────────────
    if heart_risk.tier in ("HIGH", "MONITOR") and patient.assigned_doctor:
        notif = Notification(
            doctor_id     = patient.assigned_doctor.id,
            patient_id    = patient.id,
            visit_id      = visit.id,
            prediction_id = pred.id,
            risk_tier     = heart_risk.tier,
            risk_score    = heart_risk.score,
            message       = (
                f"{patient.full_name} — Visit {visit_number} — "
                f"{heart_risk.tier} cardiac risk (score {heart_risk.score}/100). "
                f"{len(heart_risk.triggered_rules)} clinical rule(s) triggered."
            ),
        )
        db.session.add(notif)
        db.session.flush()   # give pred.id / notif.id before mail send

        # Email alert — sent before commit so the explanation is available.
        # A failed send never blocks the prediction save.
        try:
            from backend.utils.email_alerts import send_high_risk_alert
            send_high_risk_alert(patient, visit, pred)
        except Exception as mail_exc:
            flash(f"Risk saved, but alert email failed: {mail_exc}", "warning")

    # ── 7. Optional X-ray ────────────────────────────────────────────────────
    xray_file = request.files.get("xray")
    if xray_file and xray_file.filename:
        try:
            _process_xray(xray_file, visit.id, patient.id,
                          patient.assigned_doctor, raw)
        except Exception as exc:
            flash(f"X-ray processing failed: {exc}", "warning")

    db.session.commit()

    return redirect(url_for("patients.visit_results",
                            patient_id=patient.id, visit_id=visit.id))


# ── X-ray helper ──────────────────────────────────────────────────────────────

def _process_xray(xray_file, visit_id: int, patient_id: int,
                  assigned_doctor, raw_features: dict):
    from backend.utils.risk_scorer import compute_pneumonia_risk
    from explainability.gradcam import generate_gradcam_overlay

    upload_dir = ROOT / "uploads"
    upload_dir.mkdir(exist_ok=True)
    ext      = Path(xray_file.filename).suffix or ".jpg"
    tmp_path = upload_dir / f"{uuid.uuid4().hex}{ext}"
    xray_file.save(str(tmp_path))

    try:
        with open(tmp_path, "rb") as fh:
            xray_b64 = base64.b64encode(fh.read()).decode("utf-8")

        gc = generate_gradcam_overlay(tmp_path)
        prob_pn  = gc["probabilities"].get("PNEUMONIA", 0.5)
        pn_cls   = gc["predicted_class"]

        vitals = {
            "temperature_c":    float(request.form.get("temperature_c", 37.0)),
            "spo2":             float(request.form.get("spo2", 98.0)),
            "respiratory_rate": float(request.form.get("respiratory_rate", 16)),
        }
        pn_risk = compute_pneumonia_risk(prob_pn, vitals)

        pn_pred = Prediction(
            visit_id        = visit_id,
            disease_type    = "pneumonia",
            predicted_class = pn_cls,
            probability     = prob_pn,
            risk_score      = pn_risk.score,
            risk_tier       = pn_risk.tier,
            risk_tier_label = pn_risk.tier_label,
            risk_tier_color = pn_risk.tier_color,
            risk_tier_bg    = pn_risk.tier_bg_color,
        )
        pn_pred.triggered_rules = pn_risk.triggered_rules
        db.session.add(pn_pred)
        db.session.flush()

        pn_exp = Explanation(prediction_id=pn_pred.id)
        pn_exp.gradcam_b64 = gc["overlay_b64"]
        pn_exp.xray_b64    = xray_b64
        db.session.add(pn_exp)

        if pn_risk.tier in ("HIGH", "MONITOR") and assigned_doctor:
            from backend.database.models import Notification
            notif = Notification(
                doctor_id     = assigned_doctor.id,
                patient_id    = patient_id,
                visit_id      = visit_id,
                prediction_id = pn_pred.id,
                risk_tier     = pn_risk.tier,
                risk_score    = pn_risk.score,
                message       = (
                    f"Pneumonia alert — {pn_cls} detected "
                    f"(confidence {round(prob_pn*100,1)}%). "
                    f"Risk score {pn_risk.score}/100."
                ),
            )
            db.session.add(notif)
    finally:
        tmp_path.unlink(missing_ok=True)


# ── Access control helper ─────────────────────────────────────────────────────

def _require_access(patient: Patient):
    """Raise 403 if current_user isn't allowed to add records for this patient."""
    from flask import abort
    role = current_user.role
    if role == "lab_staff":
        return
    if role == "doctor":
        if (patient.assigned_doctor
                and patient.assigned_doctor.user_id == current_user.id):
            return
        abort(403)
    abort(403)
