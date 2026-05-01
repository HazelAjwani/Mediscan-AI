"""Lab Staff routes — full admin panel."""

from datetime import datetime

from flask import (Blueprint, abort, flash, redirect,
                   render_template, request, url_for)
from flask_login import current_user, login_required

from backend.database.db import db
from backend.database.models import DoctorProfile, Notification, Patient, Prediction, User

lab_bp = Blueprint("lab", __name__, url_prefix="/lab")


def _lab_only():
    if not current_user.is_authenticated or current_user.role != "lab_staff":
        abort(403)


# ── Dashboard ─────────────────────────────────────────────────────────────────

@lab_bp.route("/dashboard")
@login_required
def dashboard():
    _lab_only()
    from backend.app import get_models
    get_models()   # warm the model cache

    patients = Patient.query.order_by(Patient.created_at.desc()).all()
    doctors  = DoctorProfile.query.all()

    total   = len(patients)
    high    = Prediction.query.filter_by(risk_tier="HIGH").count()
    monitor = Prediction.query.filter_by(risk_tier="MONITOR").count()
    low     = Prediction.query.filter_by(risk_tier="LOW").count()

    recent_alerts = (Notification.query
                     .order_by(Notification.created_at.desc())
                     .limit(8).all())

    return render_template(
        "lab/dashboard.html",
        patients=patients,
        doctors=doctors,
        stats=dict(total=total, high=high, monitor=monitor, low=low),
        recent_alerts=recent_alerts,
    )


# ── Manage doctors ────────────────────────────────────────────────────────────

@lab_bp.route("/doctors")
@login_required
def doctors():
    _lab_only()
    all_doctors = DoctorProfile.query.all()
    return render_template("lab/doctors.html", doctors=all_doctors)


@lab_bp.route("/doctors/add", methods=["GET", "POST"])
@login_required
def add_doctor():
    _lab_only()
    if request.method == "POST":
        f = request.form
        if User.query.filter_by(username=f["username"]).first():
            flash("Username already taken.", "error")
        elif User.query.filter_by(email=f["email"]).first():
            flash("Email already registered.", "error")
        else:
            u = User(username=f["username"], email=f["email"], role="doctor")
            u.set_password(f["password"])
            db.session.add(u)
            db.session.flush()
            dp = DoctorProfile(
                user_id        = u.id,
                full_name      = f["full_name"],
                specialization = f.get("specialization", "General Medicine"),
                department     = f.get("department", "Internal Medicine"),
                license_number = f.get("license_number", ""),
                phone          = f.get("phone", ""),
            )
            db.session.add(dp)
            db.session.commit()
            flash(f"Doctor {dp.full_name} added successfully.", "success")
            return redirect(url_for("lab.doctors"))
    return render_template("lab/add_doctor.html")


@lab_bp.route("/doctors/<int:doctor_id>/toggle-active", methods=["POST"])
@login_required
def toggle_doctor(doctor_id: int):
    _lab_only()
    dp = DoctorProfile.query.get_or_404(doctor_id)
    dp.user.is_active = not dp.user.is_active
    db.session.commit()
    status = "activated" if dp.user.is_active else "deactivated"
    flash(f"{dp.full_name} {status}.", "success")
    return redirect(url_for("lab.doctors"))


# ── Manage patients ───────────────────────────────────────────────────────────

@lab_bp.route("/patients")
@login_required
def patients():
    _lab_only()
    all_patients = Patient.query.order_by(Patient.created_at.desc()).all()
    all_doctors  = DoctorProfile.query.all()
    return render_template("lab/patients.html", patients=all_patients, doctors=all_doctors)


@lab_bp.route("/patients/add", methods=["GET", "POST"])
@login_required
def add_patient():
    _lab_only()
    doctors = DoctorProfile.query.all()
    if request.method == "POST":
        f = request.form
        username = f.get("username", "").strip()
        email    = f.get("email", "").strip()
        password = f.get("password", "").strip()

        if username and User.query.filter_by(username=username).first():
            flash("Username already taken.", "error")
            return render_template("lab/add_patient.html", doctors=doctors)

        pu = None
        if username and email and password:
            pu = User(username=username, email=email, role="patient")
            pu.set_password(password)
            db.session.add(pu)
            db.session.flush()

        dob_str = f.get("date_of_birth")
        dob     = datetime.strptime(dob_str, "%Y-%m-%d").date() if dob_str else None

        doctor_id = f.get("assigned_doctor_id")
        patient = Patient(
            user_id            = pu.id if pu else None,
            mrn                = Patient.generate_mrn(),
            full_name          = f["full_name"],
            date_of_birth      = dob,
            gender             = f.get("gender"),
            blood_group        = f.get("blood_group"),
            phone              = f.get("phone"),
            assigned_doctor_id = int(doctor_id) if doctor_id else None,
            created_by_id      = current_user.id,
        )
        db.session.add(patient)
        db.session.commit()
        flash(f"Patient {patient.full_name} registered (MRN: {patient.mrn}).", "success")
        return redirect(url_for("lab.patients"))
    return render_template("lab/add_patient.html", doctors=doctors)


@lab_bp.route("/patients/<int:patient_id>/assign", methods=["POST"])
@login_required
def assign_doctor(patient_id: int):
    _lab_only()
    patient   = Patient.query.get_or_404(patient_id)
    doctor_id = request.form.get("doctor_id")
    patient.assigned_doctor_id = int(doctor_id) if doctor_id else None
    db.session.commit()
    flash("Doctor assignment updated.", "success")
    return redirect(url_for("lab.patients"))


# ── Patient detail — full visit history ───────────────────────────────────────

@lab_bp.route("/patients/<int:patient_id>")
@login_required
def patient_detail(patient_id: int):
    _lab_only()
    patient     = Patient.query.get_or_404(patient_id)
    all_doctors = DoctorProfile.query.all()
    return render_template(
        "lab/patient_detail.html",
        patient=patient,
        all_doctors=all_doctors,
    )
