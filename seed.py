"""
seed.py — populate the MediScan AI database with demo data.

Run from the project root:
    python seed.py

What gets created
─────────────────
  1 lab_staff  : labstaff        / lab@mediscan
  3 doctors    : dr.schen        / MediDoc@1
                 dr.rpatel       / MediDoc@2
                 dr.eross        / MediDoc@3
  5 patients   : j.doe           / Patient@1   → dr.schen
                 m.santos        / Patient@2   → dr.schen
                 d.kim           / Patient@3   → dr.rpatel
                 p.nair          / Patient@4   → dr.rpatel
                 r.wilson        / Patient@5   → dr.eross

Each patient gets 2–3 pre-seeded visits with real ensemble predictions,
SHAP waterfall, LIME explanation, composite risk score, and notifications
fired to the assigned doctor where risk ≥ MONITOR.
"""

import sys
import json
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from backend.app import create_app
from backend.database.db import db
from backend.database.models import (
    ClinicalInput, DoctorProfile, Explanation, Notification,
    Patient, PatientHistory, Prediction, User, Visit,
)
from backend.utils.risk_scorer import (
    build_alert_summary, compute_heart_risk,
)
from explainability.lime_explainer import build_lime_explainer, explain_patient
from explainability.shap_explainer import patient_waterfall, global_feature_importance
from ml.heart.train_ensemble import load_ensemble, load_individual_models, _to_numpy
from preprocessing.clinical_preprocessor import (
    load_processed_data, preprocess_single_patient,
)

# ── Demo accounts ─────────────────────────────────────────────────────────────

LAB_STAFF = dict(
    username="labstaff",
    email="lab@mediscan.ai",
    password="lab@mediscan",
    role="lab_staff",
)

DOCTORS = [
    dict(username="dr.schen",  email="sarah.chen@mediscan.ai",  password="MediDoc@1",
         full_name="Dr. Sarah Chen",  specialization="Cardiology",
         department="Cardiac Sciences", license_number="LIC-2201"),
    dict(username="dr.rpatel", email="raj.patel@mediscan.ai",   password="MediDoc@2",
         full_name="Dr. Raj Patel",   specialization="Pulmonology",
         department="Respiratory Medicine", license_number="LIC-2202"),
    dict(username="dr.eross",  email="emily.ross@mediscan.ai",  password="MediDoc@3",
         full_name="Dr. Emily Ross",  specialization="Internal Medicine",
         department="General Medicine", license_number="LIC-2203"),
]

# Each patient entry: (account info, demographics, assigned_doctor_username, visits)
# Each visit: dict of 13 Cleveland features  +  days_ago offset
PATIENTS = [
    {
        "account": dict(username="j.doe",    email="john.doe@patient.ai",    password="Patient@1"),
        "profile": dict(full_name="John Doe",      dob="1962-04-15",
                        gender="Male",   blood_group="O+", phone="9876543210"),
        "doctor":  "dr.schen",
        "visits": [
            # Visit 1 — low risk baseline (90 days ago)
            dict(days_ago=90, features=dict(
                age=62, sex=1, cp=3, trestbps=128, chol=230,
                fbs=0, restecg=0, thalach=155, exang=0,
                oldpeak=1.0, slope=1, ca=0, thal=3)),
            # Visit 2 — worsening (45 days ago)
            dict(days_ago=45, features=dict(
                age=62, sex=1, cp=4, trestbps=142, chol=258,
                fbs=0, restecg=1, thalach=115, exang=1,
                oldpeak=2.5, slope=2, ca=1, thal=6)),
            # Visit 3 — HIGH risk (5 days ago)
            dict(days_ago=5,  features=dict(
                age=62, sex=1, cp=4, trestbps=155, chol=272,
                fbs=1, restecg=1, thalach=92, exang=1,
                oldpeak=3.8, slope=2, ca=2, thal=7)),
        ],
    },
    {
        "account": dict(username="m.santos", email="maria.santos@patient.ai", password="Patient@2"),
        "profile": dict(full_name="Maria Santos",  dob="1975-09-20",
                        gender="Female", blood_group="A+", phone="9123456780"),
        "doctor":  "dr.schen",
        "visits": [
            dict(days_ago=60, features=dict(
                age=49, sex=0, cp=2, trestbps=120, chol=210,
                fbs=0, restecg=0, thalach=165, exang=0,
                oldpeak=0.5, slope=1, ca=0, thal=3)),
            dict(days_ago=15, features=dict(
                age=49, sex=0, cp=3, trestbps=132, chol=228,
                fbs=0, restecg=0, thalach=148, exang=0,
                oldpeak=1.2, slope=2, ca=0, thal=3)),
        ],
    },
    {
        "account": dict(username="d.kim",    email="david.kim@patient.ai",    password="Patient@3"),
        "profile": dict(full_name="David Kim",     dob="1955-07-08",
                        gender="Male",   blood_group="B+", phone="9988776655"),
        "doctor":  "dr.rpatel",
        "visits": [
            dict(days_ago=120, features=dict(
                age=68, sex=1, cp=4, trestbps=138, chol=270,
                fbs=1, restecg=2, thalach=100, exang=1,
                oldpeak=2.8, slope=2, ca=1, thal=7)),
            dict(days_ago=30,  features=dict(
                age=68, sex=1, cp=4, trestbps=148, chol=285,
                fbs=1, restecg=2, thalach=90, exang=1,
                oldpeak=4.0, slope=3, ca=2, thal=7)),
        ],
    },
    {
        "account": dict(username="p.nair",   email="priya.nair@patient.ai",   password="Patient@4"),
        "profile": dict(full_name="Priya Nair",    dob="1988-12-03",
                        gender="Female", blood_group="AB+", phone="9012345678"),
        "doctor":  "dr.rpatel",
        "visits": [
            dict(days_ago=50, features=dict(
                age=36, sex=0, cp=1, trestbps=115, chol=185,
                fbs=0, restecg=0, thalach=172, exang=0,
                oldpeak=0.2, slope=1, ca=0, thal=3)),
        ],
    },
    {
        "account": dict(username="r.wilson", email="robert.wilson@patient.ai", password="Patient@5"),
        "profile": dict(full_name="Robert Wilson",  dob="1969-03-25",
                        gender="Male",   blood_group="O-", phone="9876012345"),
        "doctor":  "dr.eross",
        "visits": [
            dict(days_ago=75, features=dict(
                age=55, sex=1, cp=3, trestbps=130, chol=244,
                fbs=0, restecg=0, thalach=130, exang=1,
                oldpeak=1.8, slope=2, ca=0, thal=3)),
            dict(days_ago=20, features=dict(
                age=55, sex=1, cp=4, trestbps=145, chol=260,
                fbs=1, restecg=1, thalach=108, exang=1,
                oldpeak=3.2, slope=2, ca=1, thal=6)),
        ],
    },
]


# ── Main seed function ─────────────────────────────────────────────────────────

def seed():
    print("=" * 60)
    print("MediScan AI — Database Seeder")
    print("=" * 60)

    # ── Load ML models ────────────────────────────────────────────────────────
    print("\n[1/4] Loading ML models …")
    ensemble      = load_ensemble()
    rf, _, _      = load_individual_models()
    X_train, X_test, _, _ = load_processed_data()
    X_train_np    = _to_numpy(X_train)
    X_test_np     = _to_numpy(X_test)
    feature_names = json.loads(
        (ROOT / "data" / "processed" / "heart" / "feature_names.json").read_text()
    )
    lime_explainer = build_lime_explainer(X_train_np, feature_names)
    print("    Models loaded ✓")

    # ── Create users ──────────────────────────────────────────────────────────
    print("\n[2/4] Creating user accounts …")

    lab_user = User(username=LAB_STAFF["username"],
                    email=LAB_STAFF["email"],
                    role=LAB_STAFF["role"])
    lab_user.set_password(LAB_STAFF["password"])
    db.session.add(lab_user)

    doctor_map: dict[str, DoctorProfile] = {}
    for d in DOCTORS:
        u = User(username=d["username"], email=d["email"], role="doctor")
        u.set_password(d["password"])
        db.session.add(u)
        db.session.flush()
        dp = DoctorProfile(
            user_id=u.id,
            full_name=d["full_name"],
            specialization=d["specialization"],
            department=d["department"],
            license_number=d["license_number"],
        )
        db.session.add(dp)
        db.session.flush()
        doctor_map[d["username"]] = dp
        print(f"    Doctor: {d['full_name']} ({d['username']})")

    db.session.flush()

    # ── Create patients + visits ──────────────────────────────────────────────
    print("\n[3/4] Creating patients and running predictions …")

    for pat_data in PATIENTS:
        acc  = pat_data["account"]
        prof = pat_data["profile"]
        doc  = doctor_map[pat_data["doctor"]]

        # Patient user account
        pu = User(username=acc["username"], email=acc["email"], role="patient")
        pu.set_password(acc["password"])
        db.session.add(pu)
        db.session.flush()

        # Patient record
        dob = datetime.strptime(prof["dob"], "%Y-%m-%d").date()
        patient = Patient(
            user_id            = pu.id,
            mrn                = Patient.generate_mrn(),
            full_name          = prof["full_name"],
            date_of_birth      = dob,
            gender             = prof["gender"],
            blood_group        = prof["blood_group"],
            phone              = prof["phone"],
            assigned_doctor_id = doc.id,
            created_by_id      = lab_user.id,
        )
        db.session.add(patient)
        db.session.flush()

        print(f"\n    Patient: {prof['full_name']} ({acc['username']}) "
              f"— assigned to {doc.full_name}")

        for visit_num, visit_data in enumerate(pat_data["visits"], start=1):
            feats    = visit_data["features"]
            days_ago = visit_data["days_ago"]
            vdate    = datetime.utcnow() - timedelta(days=days_ago)

            # Visit record
            visit = Visit(
                patient_id     = patient.id,
                recorded_by_id = lab_user.id,
                visit_number   = visit_num,
                visit_date     = vdate,
            )
            db.session.add(visit)
            db.session.flush()

            # ClinicalInput
            ci = ClinicalInput(visit_id=visit.id, **feats)
            db.session.add(ci)

            # ── Preprocess + predict ──────────────────────────────────────────
            X    = preprocess_single_patient(feats)
            X_1d = X[0]
            prob = float(ensemble.predict_proba(X)[0, 1])
            cls  = "Disease" if prob >= 0.5 else "No Disease"

            # ── SHAP ──────────────────────────────────────────────────────────
            shap_result = patient_waterfall(rf, X_1d, feature_names)

            # ── LIME ──────────────────────────────────────────────────────────
            lime_result = explain_patient(
                lime_explainer, ensemble, X_1d, feature_names,
                num_features=10, num_samples=300,
            )

            # ── Risk score ────────────────────────────────────────────────────
            risk = compute_heart_risk(prob, feats)

            # ── Prediction row ────────────────────────────────────────────────
            pred = Prediction(
                visit_id        = visit.id,
                disease_type    = "heart",
                predicted_class = cls,
                probability     = prob,
                risk_score      = risk.score,
                risk_tier       = risk.tier,
                risk_tier_label = risk.tier_label,
                risk_tier_color = risk.tier_color,
                risk_tier_bg    = risk.tier_bg_color,
            )
            pred.triggered_rules = risk.triggered_rules
            db.session.add(pred)
            db.session.flush()

            # ── Explanation row ───────────────────────────────────────────────
            exp = Explanation(prediction_id=pred.id)
            exp.shap_waterfall_b64 = shap_result["plot_b64"]
            exp.lime_b64           = lime_result["plot_b64"]
            exp.top_contributors   = shap_result["top_contributors"]
            exp.shap_values        = shap_result["shap_values"]
            exp.lime_values        = lime_result["data"]
            db.session.add(exp)

            # ── Notification (if HIGH or MONITOR) ────────────────────────────
            if risk.tier in ("HIGH", "MONITOR"):
                notif = Notification(
                    doctor_id     = doc.id,
                    patient_id    = patient.id,
                    visit_id      = visit.id,
                    prediction_id = pred.id,
                    risk_tier     = risk.tier,
                    risk_score    = risk.score,
                    message       = (
                        f"{patient.full_name} — Visit {visit_num} — "
                        f"{risk.tier} cardiac risk (score {risk.score}/100). "
                        f"{len(risk.triggered_rules)} clinical rule(s) triggered."
                    ),
                )
                db.session.add(notif)

            tier_icon = "🔴" if risk.tier == "HIGH" else ("🟠" if risk.tier == "MONITOR" else "🟢")
            print(f"      Visit {visit_num}: prob={prob:.3f}  "
                  f"score={risk.score}/100  {tier_icon} {risk.tier}")

    # ── Patient Histories ─────────────────────────────────────────────────────
    print("\n[4/5] Seeding patient clinical histories …")

    # Retrieve patients by name for history assignment
    p_map = {p.full_name: p for p in Patient.query.all()}

    histories = [
        # John Doe — heavy smoker, family CAD, hypertensive, prior angina
        dict(
            patient_name        = "John Doe",
            smoking_status      = "current",
            cigarettes_per_day  = 20,
            smoking_years       = 30,
            alcohol_status      = "social",
            alcohol_units_week  = 8,
            family_history_cad  = True,
            diabetes_type       = "none",
            hypertension_diagnosed = True,
            previous_events     = ["angina"],
            bmi                 = 28.4,
            exercise_frequency  = "sedentary",
            notes               = (
                "Patient has a 30-year heavy smoking history. Father died of MI age 55. "
                "On amlodipine 5 mg for hypertension since 2019. Reports increasing "
                "exertional chest tightness over past 3 months. Works as a truck driver "
                "(high occupational stress, irregular sleep)."
            ),
        ),
        # Maria Santos — healthy profile, low risk baseline
        dict(
            patient_name        = "Maria Santos",
            smoking_status      = "never",
            alcohol_status      = "social",
            alcohol_units_week  = 4,
            family_history_cad  = False,
            diabetes_type       = "none",
            hypertension_diagnosed = False,
            previous_events     = [],
            bmi                 = 23.1,
            exercise_frequency  = "moderate",
            notes               = (
                "Active lifestyle; participates in weekly yoga and swimming. "
                "No significant family history. Routine check-up prompted by employer health scheme."
            ),
        ),
        # David Kim — former smoker, type 2 diabetic, prior MI + PCI
        dict(
            patient_name        = "David Kim",
            smoking_status      = "former",
            cigarettes_per_day  = 15,
            smoking_years       = 20,
            alcohol_status      = "heavy",
            alcohol_units_week  = 18,
            family_history_cad  = True,
            diabetes_type       = "type2",
            hypertension_diagnosed = True,
            previous_events     = ["mi", "pci"],
            bmi                 = 32.7,
            exercise_frequency  = "sedentary",
            notes               = (
                "NSTEMI in 2020; underwent PCI with drug-eluting stent to LAD. "
                "On aspirin 75 mg + clopidogrel 75 mg + rosuvastatin 20 mg. "
                "HbA1c 8.2% at last review — poor glycaemic control. "
                "Quit smoking 2021. Still drinks heavily; advised alcohol cessation multiple times. "
                "Widower, lives alone — limited social support."
            ),
        ),
        # Priya Nair — young, no risk factors, excellent health
        dict(
            patient_name        = "Priya Nair",
            smoking_status      = "never",
            alcohol_status      = "none",
            family_history_cad  = False,
            diabetes_type       = "none",
            hypertension_diagnosed = False,
            previous_events     = [],
            bmi                 = 21.5,
            exercise_frequency  = "active",
            notes               = (
                "Healthy 36-year-old with no cardiac risk factors. Referred for "
                "pre-employment medical. Runs 10 km three times per week."
            ),
        ),
        # Robert Wilson — current smoker, family history, prediabetic
        dict(
            patient_name        = "Robert Wilson",
            smoking_status      = "current",
            cigarettes_per_day  = 12,
            smoking_years       = 18,
            alcohol_status      = "social",
            alcohol_units_week  = 10,
            family_history_cad  = True,
            diabetes_type       = "prediabetic",
            hypertension_diagnosed = False,
            previous_events     = [],
            bmi                 = 27.9,
            exercise_frequency  = "light",
            notes               = (
                "Fasting glucose 6.1 mmol/L at last check (prediabetic range). "
                "Mother had bypass surgery at age 62. Smoker but cutting down. "
                "Works in construction; moderate physical activity at work but "
                "sedentary leisure. Interested in lifestyle intervention programme."
            ),
        ),
    ]

    for h_data in histories:
        name    = h_data.pop("patient_name")
        patient = p_map.get(name)
        if not patient:
            continue
        evts = h_data.pop("previous_events", [])
        hist = PatientHistory(
            patient_id     = patient.id,
            updated_by_id  = lab_user.id,
            **h_data,
        )
        hist.previous_events = evts
        db.session.add(hist)
        tag_count = len(hist.summary_tags) if hasattr(hist, 'summary_tags') else '?'
        print(f"    {name}: smoking={h_data.get('smoking_status','?')}, "
              f"family_cad={h_data.get('family_history_cad','?')}, "
              f"events={evts or 'none'}")

    # ── Commit ────────────────────────────────────────────────────────────────
    print("\n[5/5] Committing to database …")
    db.session.commit()

    print("\n" + "=" * 60)
    print("Seed complete! Summary:")
    print(f"  Users      : {User.query.count()}")
    print(f"  Doctors    : {DoctorProfile.query.count()}")
    print(f"  Patients   : {Patient.query.count()}")
    print(f"  Histories  : {PatientHistory.query.count()}")
    print(f"  Visits     : {Visit.query.count()}")
    print(f"  Predictions: {Prediction.query.count()}")
    print(f"  Alerts     : {Notification.query.count()}")
    print("=" * 60)
    print("\nLogin credentials:")
    print("  labstaff   /  lab@mediscan")
    print("  dr.schen   /  MediDoc@1")
    print("  dr.rpatel  /  MediDoc@2")
    print("  dr.eross   /  MediDoc@3")
    print("  j.doe      /  Patient@1")
    print("  m.santos   /  Patient@2")
    print("  d.kim      /  Patient@3")
    print("  p.nair     /  Patient@4")
    print("  r.wilson   /  Patient@5")
    print()


if __name__ == "__main__":
    app = create_app()
    with app.app_context():
        # Fresh start — drop and recreate tables
        print("Dropping existing tables …")
        db.drop_all()
        db.create_all()
        print("Tables created ✓\n")
        seed()
