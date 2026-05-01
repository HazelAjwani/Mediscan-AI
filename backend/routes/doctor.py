"""Doctor routes — dashboard, assigned patients, alerts."""

from flask import Blueprint, abort, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from backend.database.db import db
from backend.database.models import Notification, Patient

doctor_bp = Blueprint("doctor", __name__, url_prefix="/doctor")


def _doctor_only():
    if not current_user.is_authenticated or current_user.role != "doctor":
        abort(403)


@doctor_bp.route("/dashboard")
@login_required
def dashboard():
    _doctor_only()
    from backend.app import get_models
    get_models()

    dp       = current_user.doctor_profile
    patients = dp.patients if dp else []

    unread   = [n for n in dp.notifications if not n.is_read] if dp else []
    read_old = ([n for n in sorted(dp.notifications, key=lambda x: x.created_at, reverse=True)
                  if n.is_read][:5]
                if dp else [])

    return render_template(
        "doctor/dashboard.html",
        doctor=dp,
        patients=patients,
        unread_alerts=unread,
        recent_alerts=read_old,
    )


@doctor_bp.route("/patients/<int:patient_id>")
@login_required
def patient_detail(patient_id: int):
    _doctor_only()
    patient = Patient.query.get_or_404(patient_id)
    dp      = current_user.doctor_profile
    if not dp or patient.assigned_doctor_id != dp.id:
        abort(403)
    return render_template("doctor/patient_detail.html", patient=patient)


@doctor_bp.route("/alerts/<int:notif_id>/mark-read", methods=["POST"])
@login_required
def mark_read(notif_id: int):
    _doctor_only()
    notif = Notification.query.get_or_404(notif_id)
    if notif.doctor_id != current_user.doctor_profile.id:
        abort(403)
    notif.is_read = True
    db.session.commit()
    return redirect(request.referrer or url_for("doctor.dashboard"))


@doctor_bp.route("/alerts/mark-all-read", methods=["POST"])
@login_required
def mark_all_read():
    _doctor_only()
    dp = current_user.doctor_profile
    for n in dp.notifications:
        n.is_read = True
    db.session.commit()
    return redirect(url_for("doctor.dashboard"))
