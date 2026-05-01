"""
Patient History routes — accessible to lab_staff and the assigned doctor.

GET  /patient/<id>/history        — show / pre-fill the history form
POST /patient/<id>/history        — create or update history record
"""

from datetime import datetime

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from backend.database.db import db
from backend.database.models import Patient, PatientHistory

history_bp = Blueprint("history", __name__)


def _can_edit(patient: Patient) -> bool:
    """Return True if current_user may edit this patient's history."""
    role = current_user.role
    if role == "lab_staff":
        return True
    if role == "doctor":
        dp = current_user.doctor_profile
        return dp is not None and patient.assigned_doctor_id == dp.id
    return False


@history_bp.route("/patient/<int:patient_id>/history", methods=["GET", "POST"])
@login_required
def edit_history(patient_id: int):
    patient = Patient.query.get_or_404(patient_id)

    if not _can_edit(patient):
        abort(403)

    # Fetch existing or initialise blank
    hist = patient.history or PatientHistory(patient_id=patient.id)
    is_new = hist.id is None

    if request.method == "POST":
        f = request.form

        hist.smoking_status     = f.get("smoking_status", "never")
        hist.cigarettes_per_day = _int_or_none(f.get("cigarettes_per_day"))
        hist.smoking_years      = _int_or_none(f.get("smoking_years"))

        hist.alcohol_status     = f.get("alcohol_status", "none")
        hist.alcohol_units_week = _int_or_none(f.get("alcohol_units_week"))

        hist.family_history_cad     = f.get("family_history_cad") == "1"
        hist.diabetes_type          = f.get("diabetes_type", "none")
        hist.hypertension_diagnosed = f.get("hypertension_diagnosed") == "1"

        # Multi-checkbox → list of event codes
        hist.previous_events = f.getlist("previous_events")

        hist.bmi                = _float_or_none(f.get("bmi"))
        hist.exercise_frequency = f.get("exercise_frequency", "sedentary")

        hist.notes          = f.get("notes", "").strip() or None
        hist.updated_by_id  = current_user.id
        hist.updated_at     = datetime.utcnow()

        if is_new:
            db.session.add(hist)

        db.session.commit()
        flash("Patient history saved successfully.", "success")

        # Redirect back to whoever called this page
        next_url = request.args.get("next")
        if next_url:
            return redirect(next_url)
        if current_user.role == "doctor":
            return redirect(url_for("doctor.patient_detail", patient_id=patient.id))
        return redirect(url_for("lab.patients"))

    return render_template(
        "patient_history.html",
        patient=patient,
        hist=hist,
        event_options=PatientHistory.PRIOR_EVENTS_OPTIONS,
    )


# ── helpers ───────────────────────────────────────────────────────────────────

def _int_or_none(v):
    try:
        return int(v) if v else None
    except (ValueError, TypeError):
        return None


def _float_or_none(v):
    try:
        return float(v) if v else None
    except (ValueError, TypeError):
        return None
