"""
Flask application factory for MediScan AI.

Model loading strategy: all ML models are loaded once at first request and
cached in a module-level dict (lazy singleton via get_models()).
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from flask import Flask, redirect, url_for
from flask_cors import CORS
from flask_login import LoginManager
from flask_mail import Mail

from backend.config import get_config
from backend.database.db import db

# Module-level Mail instance — imported by email_alerts.py
mail = Mail()

# Module-level model cache
_model_cache: dict = {}


def get_models() -> dict:
    """Lazily load and cache all ML models + explainers."""
    if _model_cache:
        return _model_cache

    print("[startup] Loading ML models and explainers …", flush=True)

    from ml.heart.train_ensemble import (
        load_ensemble, load_individual_models, _to_numpy,
    )
    from preprocessing.clinical_preprocessor import load_processed_data
    from explainability.lime_explainer import build_lime_explainer
    from explainability.shap_explainer import global_feature_importance

    ensemble         = load_ensemble()
    rf, xgb, mlp    = load_individual_models()
    X_train, X_test, _, _ = load_processed_data()
    X_train_np = _to_numpy(X_train)
    X_test_np  = _to_numpy(X_test)

    feature_names: list = json.loads(
        (ROOT / "data" / "processed" / "heart" / "feature_names.json").read_text()
    )

    lime_explainer = build_lime_explainer(X_train_np, feature_names)
    global_shap    = global_feature_importance(rf, X_test_np, feature_names)

    _model_cache.update({
        "ensemble":       ensemble,
        "rf":             rf,
        "X_train_np":     X_train_np,
        "feature_names":  feature_names,
        "lime_explainer": lime_explainer,
        "global_shap":    global_shap,
    })
    print("[startup] Models loaded ✓", flush=True)
    return _model_cache


def create_app() -> Flask:
    cfg = get_config()

    app = Flask(
        __name__,
        template_folder=str(ROOT / "frontend" / "templates"),
        static_folder=str(ROOT / "frontend" / "static"),
    )
    app.config.from_object(cfg)
    CORS(app)

    # ── Database ──────────────────────────────────────────────────────────────
    db.init_app(app)

    # ── Email ─────────────────────────────────────────────────────────────────
    mail.init_app(app)
    with app.app_context():
        from backend.database import models  # noqa: F401 — registers all models
        db.create_all()

    # ── Flask-Login ───────────────────────────────────────────────────────────
    login_manager = LoginManager()
    login_manager.init_app(app)
    login_manager.login_view        = "auth.login"
    login_manager.login_message     = "Please log in to access this page."
    login_manager.login_message_category = "warning"

    @login_manager.user_loader
    def load_user(user_id: str):
        from backend.database.models import User
        return User.query.get(int(user_id))

    # ── Blueprints ────────────────────────────────────────────────────────────
    from backend.routes.auth     import auth_bp
    from backend.routes.lab      import lab_bp
    from backend.routes.doctor   import doctor_bp
    from backend.routes.portal   import portal_bp
    from backend.routes.predict  import predict_bp
    from backend.routes.patients import patients_bp
    from backend.routes.history  import history_bp
    from backend.routes.report   import report_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(lab_bp)
    app.register_blueprint(doctor_bp)
    app.register_blueprint(portal_bp)
    app.register_blueprint(predict_bp)
    app.register_blueprint(patients_bp)
    app.register_blueprint(history_bp)
    app.register_blueprint(report_bp)

    # ── Root redirect based on role ───────────────────────────────────────────
    @app.route("/")
    def index():
        from flask_login import current_user
        if not current_user.is_authenticated:
            return redirect(url_for("auth.login"))
        role = current_user.role
        if role == "lab_staff":
            return redirect(url_for("lab.dashboard"))
        if role == "doctor":
            return redirect(url_for("doctor.dashboard"))
        return redirect(url_for("portal.timeline"))

    # ── Context processor — injects current user + role-aware stats ──────────
    @app.context_processor
    def inject_globals():
        from flask_login import current_user
        from backend.database.models import Patient, Prediction, Visit

        notif_count = 0
        nav_total = nav_high = nav_monitor = 0

        if not current_user.is_authenticated:
            return dict(nav_total=0, nav_high=0, nav_monitor=0, notif_count=0)

        try:
            role = current_user.role

            if role == "lab_staff":
                # Global counts — lab staff sees everything
                nav_total   = Patient.query.count()
                nav_high    = Prediction.query.filter_by(risk_tier="HIGH").count()
                nav_monitor = Prediction.query.filter_by(risk_tier="MONITOR").count()

            elif role == "doctor":
                dp = current_user.doctor_profile
                if dp:
                    notif_count   = dp.unread_count
                    nav_total     = len(dp.patients)
                    # Count HIGH / MONITOR only among this doctor's patients
                    patient_ids   = [p.id for p in dp.patients]
                    if patient_ids:
                        visit_ids = [v.id for p in dp.patients for v in p.visits]
                        if visit_ids:
                            nav_high = (Prediction.query
                                        .filter(Prediction.visit_id.in_(visit_ids),
                                                Prediction.risk_tier == "HIGH").count())
                            nav_monitor = (Prediction.query
                                           .filter(Prediction.visit_id.in_(visit_ids),
                                                   Prediction.risk_tier == "MONITOR").count())

            elif role == "patient":
                patient = current_user.patient_record
                if patient:
                    nav_total   = len(patient.visits)
                    visit_ids   = [v.id for v in patient.visits]
                    if visit_ids:
                        nav_high    = (Prediction.query
                                       .filter(Prediction.visit_id.in_(visit_ids),
                                               Prediction.risk_tier == "HIGH").count())
                        nav_monitor = (Prediction.query
                                       .filter(Prediction.visit_id.in_(visit_ids),
                                               Prediction.risk_tier == "MONITOR").count())

        except Exception:
            pass

        return dict(
            nav_total=nav_total,
            nav_high=nav_high,
            nav_monitor=nav_monitor,
            notif_count=notif_count,
        )

    return app
