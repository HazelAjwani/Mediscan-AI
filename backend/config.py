"""
Backend configuration — reads from environment / .env file.
Defaults to SQLite so the app runs without any database setup.
Switch DATABASE_URL to postgresql://... for production.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent


class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "mediscan-dev-secret-change-in-prod")

    # SQLite by default (zero-config); override with PostgreSQL URL in .env
    SQLALCHEMY_DATABASE_URI = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{ROOT / 'mediscan_ai.db'}",
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # File upload settings
    UPLOAD_FOLDER = str(ROOT / "uploads")
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024   # 16 MB max upload

    # Model and data paths (consumed by the model-loader singleton)
    MODELS_DIR         = str(ROOT / "saved_models")
    PROCESSED_DIR      = str(ROOT / "data" / "processed" / "heart")
    FEATURE_NAMES_PATH = str(ROOT / "data" / "processed" / "heart" / "feature_names.json")

    # ── Email / Flask-Mail ────────────────────────────────────────────────────
    # Set these in your .env file (see .env.example).
    # For Gmail: generate an App Password at
    #   https://myaccount.google.com/apppasswords  (requires 2-Step Verification)
    MAIL_SERVER   = os.getenv("MAIL_SERVER",   "smtp.gmail.com")
    MAIL_PORT     = int(os.getenv("MAIL_PORT", "587"))
    MAIL_USE_TLS  = os.getenv("MAIL_USE_TLS",  "true").lower() == "true"
    MAIL_USE_SSL  = os.getenv("MAIL_USE_SSL",  "false").lower() == "true"
    MAIL_USERNAME = os.getenv("MAIL_USERNAME", "")   # your Gmail address
    MAIL_PASSWORD = os.getenv("MAIL_PASSWORD", "")   # Gmail App Password (16 chars)
    MAIL_DEFAULT_SENDER = os.getenv(
        "MAIL_DEFAULT_SENDER",
        f"MediScan AI <{os.getenv('MAIL_USERNAME', 'noreply@mediscan.ai')}>",
    )
    # ── Testing override ──────────────────────────────────────────────────────
    # When set, ALL alert emails are sent to this address instead of the
    # doctor's actual email. Useful during development / demo.
    MAIL_TEST_RECIPIENT = os.getenv("MAIL_TEST_RECIPIENT", "")


class DevelopmentConfig(Config):
    DEBUG = True
    FLASK_ENV = "development"


class ProductionConfig(Config):
    DEBUG = False
    FLASK_ENV = "production"


config_map = {
    "development": DevelopmentConfig,
    "production":  ProductionConfig,
    "default":     DevelopmentConfig,
}

def get_config():
    env = os.getenv("FLASK_ENV", "development")
    return config_map.get(env, DevelopmentConfig)
