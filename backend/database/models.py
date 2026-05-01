"""
SQLAlchemy ORM models for MediScan AI.

Schema overview
───────────────
User            — authentication record for all roles
DoctorProfile   — extended info for doctors
Patient         — demographic + assignment info; has optional login
Visit           — one row per clinical encounter (replaces direct patient→input)
ClinicalInput   — 13 raw Cleveland features, attached to a Visit
Prediction      — model output per disease per Visit
Explanation     — XAI artefacts (b64 images + JSON) for each Prediction
Notification    — alert fired to assigned doctor when risk is HIGH/MONITOR
"""

import json
import secrets
from datetime import datetime

from flask_login import UserMixin
from werkzeug.security import check_password_hash, generate_password_hash

from backend.database.db import db


# ── User ──────────────────────────────────────────────────────────────────────

class User(UserMixin, db.Model):
    __tablename__ = "user"

    id            = db.Column(db.Integer, primary_key=True)
    username      = db.Column(db.String(60),  unique=True, nullable=False)
    email         = db.Column(db.String(120), unique=True, nullable=False)
    _password     = db.Column("password_hash", db.String(256), nullable=False)
    role          = db.Column(db.String(20),  nullable=False)
    # role values: 'lab_staff' | 'doctor' | 'patient'
    is_active     = db.Column(db.Boolean, default=True)
    created_at    = db.Column(db.DateTime, default=datetime.utcnow)
    last_login_at = db.Column(db.DateTime)

    doctor_profile = db.relationship("DoctorProfile", back_populates="user",
                                     uselist=False, cascade="all, delete-orphan")
    patient_record = db.relationship("Patient", back_populates="user",
                                     uselist=False,
                                     foreign_keys="Patient.user_id")

    def set_password(self, raw: str):
        self._password = generate_password_hash(raw)

    def check_password(self, raw: str) -> bool:
        return check_password_hash(self._password, raw)

    @property
    def display_name(self) -> str:
        if self.role == "doctor" and self.doctor_profile:
            return self.doctor_profile.full_name
        if self.role == "patient" and self.patient_record:
            return self.patient_record.full_name
        return self.username

    @property
    def role_label(self) -> str:
        return {"lab_staff": "Lab Staff", "doctor": "Doctor",
                "patient": "Patient"}.get(self.role, self.role)

    def __repr__(self):
        return f"<User {self.username} [{self.role}]>"


# ── DoctorProfile ─────────────────────────────────────────────────────────────

class DoctorProfile(db.Model):
    __tablename__ = "doctor_profile"

    id             = db.Column(db.Integer, primary_key=True)
    user_id        = db.Column(db.Integer, db.ForeignKey("user.id"),
                               nullable=False, unique=True)
    full_name      = db.Column(db.String(120), nullable=False)
    specialization = db.Column(db.String(100), default="General Medicine")
    department     = db.Column(db.String(100), default="Internal Medicine")
    license_number = db.Column(db.String(50))
    phone          = db.Column(db.String(20))

    user     = db.relationship("User", back_populates="doctor_profile")
    patients = db.relationship("Patient", back_populates="assigned_doctor",
                               foreign_keys="Patient.assigned_doctor_id")
    notifications = db.relationship("Notification", back_populates="doctor",
                                    cascade="all, delete-orphan")

    @property
    def unread_count(self) -> int:
        return sum(1 for n in self.notifications if not n.is_read)

    def __repr__(self):
        return f"<Doctor {self.full_name}>"


# ── Patient ───────────────────────────────────────────────────────────────────

class Patient(db.Model):
    __tablename__ = "patient"

    id                 = db.Column(db.Integer, primary_key=True)
    user_id            = db.Column(db.Integer, db.ForeignKey("user.id"),
                                   nullable=True)   # nullable: lab can add w/o login
    mrn                = db.Column(db.String(20), unique=True, nullable=False)
    full_name          = db.Column(db.String(120), nullable=False)
    date_of_birth      = db.Column(db.Date)
    gender             = db.Column(db.String(10))
    blood_group        = db.Column(db.String(5))
    phone              = db.Column(db.String(20))
    assigned_doctor_id = db.Column(db.Integer, db.ForeignKey("doctor_profile.id"),
                                   nullable=True)
    created_by_id      = db.Column(db.Integer, db.ForeignKey("user.id"))
    created_at         = db.Column(db.DateTime, default=datetime.utcnow)

    user             = db.relationship("User", back_populates="patient_record",
                                       foreign_keys=[user_id])
    assigned_doctor  = db.relationship("DoctorProfile", back_populates="patients",
                                       foreign_keys=[assigned_doctor_id])
    created_by       = db.relationship("User", foreign_keys=[created_by_id])
    visits           = db.relationship("Visit", back_populates="patient",
                                       order_by="Visit.visit_date",
                                       cascade="all, delete-orphan")
    history          = db.relationship("PatientHistory", back_populates="patient",
                                       uselist=False, cascade="all, delete-orphan")

    @staticmethod
    def generate_mrn() -> str:
        """Auto-generate a unique MRN like MRN-00042."""
        existing = db.session.query(db.func.count(Patient.id)).scalar() or 0
        return f"MRN-{existing + 1:05d}"

    @property
    def age(self) -> int | None:
        if not self.date_of_birth:
            return None
        today = datetime.today().date()
        dob   = self.date_of_birth
        return today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))

    @property
    def latest_visit(self):
        return self.visits[-1] if self.visits else None

    @property
    def latest_heart_prediction(self):
        for visit in reversed(self.visits):
            p = visit.heart_prediction
            if p:
                return p
        return None

    @property
    def risk_trend(self) -> list[dict]:
        """
        Returns [{visit_number, visit_date_str, risk_score, risk_tier}]
        for all visits that have a heart prediction.
        """
        trend = []
        for v in self.visits:
            p = v.heart_prediction
            if p:
                trend.append({
                    "visit_number": v.visit_number,
                    "date":         v.visit_date.strftime("%d %b %Y"),
                    "score":        p.risk_score,
                    "tier":         p.risk_tier,
                    "color":        p.risk_tier_color,
                })
        return trend

    def __repr__(self):
        return f"<Patient {self.mrn} — {self.full_name}>"


# ── Visit ─────────────────────────────────────────────────────────────────────

class Visit(db.Model):
    __tablename__ = "visit"

    id             = db.Column(db.Integer, primary_key=True)
    patient_id     = db.Column(db.Integer, db.ForeignKey("patient.id"),
                               nullable=False)
    recorded_by_id = db.Column(db.Integer, db.ForeignKey("user.id"))
    visit_number   = db.Column(db.Integer, nullable=False)   # 1, 2, 3 …
    visit_date     = db.Column(db.DateTime, default=datetime.utcnow)
    notes          = db.Column(db.Text)
    created_at     = db.Column(db.DateTime, default=datetime.utcnow)

    patient      = db.relationship("Patient", back_populates="visits")
    recorded_by  = db.relationship("User", foreign_keys=[recorded_by_id])
    clinical_input = db.relationship("ClinicalInput", back_populates="visit",
                                     uselist=False, cascade="all, delete-orphan")
    predictions  = db.relationship("Prediction", back_populates="visit",
                                   cascade="all, delete-orphan")
    notifications = db.relationship("Notification", back_populates="visit",
                                    cascade="all, delete-orphan")

    @property
    def heart_prediction(self):
        return next((p for p in self.predictions if p.disease_type == "heart"), None)

    @property
    def pneumonia_prediction(self):
        return next((p for p in self.predictions if p.disease_type == "pneumonia"), None)

    def __repr__(self):
        return f"<Visit #{self.visit_number} — Patient {self.patient_id}>"


# ── ClinicalInput ─────────────────────────────────────────────────────────────

class ClinicalInput(db.Model):
    __tablename__ = "clinical_input"

    id       = db.Column(db.Integer, primary_key=True)
    visit_id = db.Column(db.Integer, db.ForeignKey("visit.id"), nullable=False)

    age      = db.Column(db.Float)
    sex      = db.Column(db.Float)
    cp       = db.Column(db.Float)
    trestbps = db.Column(db.Float)
    chol     = db.Column(db.Float)
    fbs      = db.Column(db.Float)
    restecg  = db.Column(db.Float)
    thalach  = db.Column(db.Float)
    exang    = db.Column(db.Float)
    oldpeak  = db.Column(db.Float)
    slope    = db.Column(db.Float)
    ca       = db.Column(db.Float)
    thal     = db.Column(db.Float)

    visit = db.relationship("Visit", back_populates="clinical_input")

    def to_dict(self) -> dict:
        return {c.name: getattr(self, c.name)
                for c in self.__table__.columns if c.name not in ("id", "visit_id")}


# ── Prediction ────────────────────────────────────────────────────────────────

class Prediction(db.Model):
    __tablename__ = "prediction"

    id              = db.Column(db.Integer, primary_key=True)
    visit_id        = db.Column(db.Integer, db.ForeignKey("visit.id"), nullable=False)
    disease_type    = db.Column(db.String(20))
    predicted_class = db.Column(db.String(50))
    probability     = db.Column(db.Float)
    risk_score      = db.Column(db.Integer)
    risk_tier       = db.Column(db.String(10))
    risk_tier_label = db.Column(db.String(120))
    risk_tier_color = db.Column(db.String(10))
    risk_tier_bg    = db.Column(db.String(10))
    _triggered_rules = db.Column("triggered_rules", db.Text, default="[]")
    created_at       = db.Column(db.DateTime, default=datetime.utcnow)

    visit       = db.relationship("Visit", back_populates="predictions")
    explanation = db.relationship("Explanation", back_populates="prediction",
                                  uselist=False, cascade="all, delete-orphan")

    @property
    def triggered_rules(self) -> list:
        return json.loads(self._triggered_rules or "[]")

    @triggered_rules.setter
    def triggered_rules(self, v):
        self._triggered_rules = json.dumps(v)

    @property
    def confidence_pct(self) -> float:
        return round(self.probability * 100, 1)


# ── Explanation ───────────────────────────────────────────────────────────────

class Explanation(db.Model):
    __tablename__ = "explanation"

    id                 = db.Column(db.Integer, primary_key=True)
    prediction_id      = db.Column(db.Integer, db.ForeignKey("prediction.id"),
                                   nullable=False)
    shap_waterfall_b64 = db.Column(db.Text)
    lime_b64           = db.Column(db.Text)
    gradcam_b64        = db.Column(db.Text)
    xray_b64           = db.Column(db.Text)
    _top_contributors  = db.Column("top_contributors",  db.Text, default="[]")
    _shap_values_json  = db.Column("shap_values_json",  db.Text, default="[]")
    _lime_values_json  = db.Column("lime_values_json",  db.Text, default="[]")

    prediction = db.relationship("Prediction", back_populates="explanation")

    @property
    def shap_values(self) -> list:
        return json.loads(self._shap_values_json or "[]")

    @shap_values.setter
    def shap_values(self, v):
        self._shap_values_json = json.dumps(v)

    @property
    def lime_values(self) -> list:
        return json.loads(self._lime_values_json or "[]")

    @lime_values.setter
    def lime_values(self, v):
        self._lime_values_json = json.dumps(v)

    @property
    def top_contributors(self) -> list:
        return json.loads(self._top_contributors or "[]")

    @top_contributors.setter
    def top_contributors(self, v):
        self._top_contributors = json.dumps(v)


# ── Notification ──────────────────────────────────────────────────────────────

class Notification(db.Model):
    __tablename__ = "notification"

    id            = db.Column(db.Integer, primary_key=True)
    doctor_id     = db.Column(db.Integer, db.ForeignKey("doctor_profile.id"),
                              nullable=False)
    patient_id    = db.Column(db.Integer, db.ForeignKey("patient.id"),
                              nullable=False)
    visit_id      = db.Column(db.Integer, db.ForeignKey("visit.id"),
                              nullable=False)
    prediction_id = db.Column(db.Integer, db.ForeignKey("prediction.id"))
    risk_tier     = db.Column(db.String(10))
    risk_score    = db.Column(db.Integer)
    message       = db.Column(db.String(300))
    is_read       = db.Column(db.Boolean, default=False)
    created_at    = db.Column(db.DateTime, default=datetime.utcnow)

    doctor  = db.relationship("DoctorProfile", back_populates="notifications")
    patient = db.relationship("Patient",       foreign_keys=[patient_id])
    visit   = db.relationship("Visit",         back_populates="notifications")


# ── PatientHistory ────────────────────────────────────────────────────────────

class PatientHistory(db.Model):
    """
    Persistent clinical background for a patient — updated over time by
    lab staff or the assigned doctor. One row per patient.

    Structured fields let the recommendation engine produce personalised output
    (e.g., "smoker with family CAD history" → stronger antiplatelet + statin
    recommendation, urgent smoking cessation). The free-text `notes` field
    captures anything the structured form cannot.
    """
    __tablename__ = "patient_history"

    id         = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey("patient.id"),
                           nullable=False, unique=True)

    # ── Smoking ───────────────────────────────────────────────────────────────
    # never | current | former
    smoking_status     = db.Column(db.String(20), default="never")
    cigarettes_per_day = db.Column(db.Integer)          # if current / former
    smoking_years      = db.Column(db.Integer)

    # ── Alcohol ───────────────────────────────────────────────────────────────
    # none | social | heavy
    alcohol_status     = db.Column(db.String(20), default="none")
    alcohol_units_week = db.Column(db.Integer)

    # ── Medical background ────────────────────────────────────────────────────
    family_history_cad     = db.Column(db.Boolean, default=False)
    # none | prediabetic | type1 | type2
    diabetes_type          = db.Column(db.String(20), default="none")
    hypertension_diagnosed = db.Column(db.Boolean, default=False)
    # JSON list — values from PRIOR_EVENTS_OPTIONS
    _previous_events       = db.Column("previous_events", db.Text, default="[]")

    # ── Physical / lifestyle ──────────────────────────────────────────────────
    bmi                = db.Column(db.Float)
    # sedentary | light | moderate | active
    exercise_frequency = db.Column(db.String(20), default="sedentary")

    # ── Free-text addendum ────────────────────────────────────────────────────
    notes = db.Column(db.Text)

    # ── Metadata ──────────────────────────────────────────────────────────────
    updated_by_id = db.Column(db.Integer, db.ForeignKey("user.id"))
    updated_at    = db.Column(db.DateTime, default=datetime.utcnow,
                              onupdate=datetime.utcnow)

    patient    = db.relationship("Patient", back_populates="history")
    updated_by = db.relationship("User", foreign_keys=[updated_by_id])

    # ── Allowed prior events ──────────────────────────────────────────────────
    PRIOR_EVENTS_OPTIONS = [
        ("angina",        "Angina Pectoris"),
        ("mi",            "Myocardial Infarction (Heart Attack)"),
        ("pci",           "PCI / Coronary Stenting"),
        ("cabg",          "CABG (Bypass Surgery)"),
        ("heart_failure", "Heart Failure"),
        ("stroke",        "Stroke / TIA"),
        ("arrhythmia",    "Arrhythmia / Atrial Fibrillation"),
    ]

    @property
    def previous_events(self) -> list[str]:
        return json.loads(self._previous_events or "[]")

    @previous_events.setter
    def previous_events(self, v: list):
        self._previous_events = json.dumps(v)

    @property
    def risk_amplifier(self) -> int:
        """
        0–10 index of how much this history amplifies cardiac concern.
        Used by the recommender to escalate language severity.
        """
        score = 0
        if self.smoking_status == "current":
            score += 2
        elif self.smoking_status == "former":
            score += 1
        if self.family_history_cad:
            score += 2
        if self.diabetes_type in ("type1", "type2"):
            score += 2
        if self.hypertension_diagnosed:
            score += 1
        evts = self.previous_events
        if "mi" in evts or "heart_failure" in evts:
            score += 3
        elif any(e in evts for e in ("pci", "cabg", "angina")):
            score += 2
        if self.bmi and self.bmi >= 30:
            score += 1
        return min(score, 10)

    @property
    def summary_tags(self) -> list[dict]:
        """Short badge list for the Clinical Context card."""
        tags = []
        if self.smoking_status == "current":
            tags.append({"label": f"Smoker ({self.cigarettes_per_day or '?'} cig/day)",
                         "color": "#C62828", "bg": "#FFEBEE"})
        elif self.smoking_status == "former":
            tags.append({"label": "Former smoker", "color": "#E65100", "bg": "#FFF3E0"})
        if self.family_history_cad:
            tags.append({"label": "Family Hx CAD", "color": "#6A1B9A", "bg": "#F3E5F5"})
        if self.diabetes_type not in (None, "none", ""):
            tags.append({"label": f"Diabetes ({self.diabetes_type})",
                         "color": "#1565C0", "bg": "#E3F2FD"})
        if self.hypertension_diagnosed:
            tags.append({"label": "Hypertension Dx", "color": "#1565C0", "bg": "#E3F2FD"})
        evts = self.previous_events
        evt_labels = dict(self.PRIOR_EVENTS_OPTIONS)
        for e in evts:
            tags.append({"label": evt_labels.get(e, e),
                         "color": "#C62828", "bg": "#FFEBEE"})
        if self.alcohol_status == "heavy":
            tags.append({"label": "Heavy alcohol use", "color": "#E65100", "bg": "#FFF3E0"})
        if self.bmi and self.bmi >= 30:
            tags.append({"label": f"Obese (BMI {self.bmi})", "color": "#795548", "bg": "#EFEBE9"})
        return tags
