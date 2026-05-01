"""
Email Alert System — MediScan AI

Sends a rich HTML alert email to the assigned doctor (or the test recipient)
whenever a HIGH or MONITOR risk prediction is saved for one of their patients.

How recipients are resolved
───────────────────────────
1. If MAIL_TEST_RECIPIENT is set in .env → that address is ALWAYS used (demo/dev mode).
2. Otherwise, the email goes to the assigned doctor's User.email address.
3. If neither is available, the alert is silently skipped and a warning is logged.

Gmail Quick-start
─────────────────
• Enable 2-Step Verification on your Google account.
• Create an App Password:  https://myaccount.google.com/apppasswords
  (select "Mail" + "Other" → give it any name → copy the 16-char password)
• Paste credentials into .env  (see .env.example).
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import TYPE_CHECKING

from flask import current_app, render_template, request
from flask_mail import Message

if TYPE_CHECKING:
    from backend.database.models import Patient, Prediction, Visit

log = logging.getLogger(__name__)

FEATURE_LABELS = {
    "age":      "Age",
    "sex":      "Sex",
    "cp":       "Chest Pain Type",
    "trestbps": "Resting BP (mmHg)",
    "chol":     "Cholesterol (mg/dL)",
    "fbs":      "Fasting Blood Sugar",
    "restecg":  "Resting ECG",
    "thalach":  "Max Heart Rate",
    "exang":    "Exercise Angina",
    "oldpeak":  "ST Depression",
    "slope":    "ST Slope",
    "ca":       "Major Vessels",
    "thal":     "Thal",
}


def send_high_risk_alert(
    patient:    "Patient",
    visit:      "Visit",
    prediction: "Prediction",
) -> bool:
    """
    Fire an alert email for a HIGH-risk cardiac prediction.

    Returns True if the email was queued successfully, False otherwise.
    Call this *before* db.session.commit() so that if mail fails the
    transaction can still complete (we never block the save on mail).
    """
    from backend.app import mail  # imported here to avoid circular import

    # ── Decide recipient ───────────────────────────────────────────────────
    test_to = current_app.config.get("MAIL_TEST_RECIPIENT", "").strip()
    if test_to:
        recipient = test_to
        recipient_name = "Test Recipient"
    elif patient.assigned_doctor and patient.assigned_doctor.user:
        recipient = patient.assigned_doctor.user.email
        recipient_name = patient.assigned_doctor.full_name
    else:
        log.warning(
            "HIGH RISK alert skipped — no email for patient %s (no doctor assigned "
            "and MAIL_TEST_RECIPIENT not set)", patient.mrn
        )
        return False

    if not current_app.config.get("MAIL_USERNAME", "").strip():
        log.warning(
            "HIGH RISK alert skipped — MAIL_USERNAME not configured. "
            "Set MAIL_USERNAME and MAIL_PASSWORD in .env to enable alerts."
        )
        return False

    # ── Build context for the template ────────────────────────────────────
    exp         = prediction.explanation
    top_shap    = []
    if exp and exp.shap_values:
        rows     = sorted(exp.shap_values,
                          key=lambda r: abs(r.get("shap_value", 0)), reverse=True)
        top_shap = [
            {**r, "label": FEATURE_LABELS.get(r.get("feature", ""), r.get("feature", ""))}
            for r in rows[:5]
        ]

    triggered = prediction.triggered_rules or []

    # ── Build visit URL (works even when called outside a request) ─────────
    try:
        from flask import url_for
        visit_url = url_for(
            "patients.visit_results",
            patient_id=patient.id,
            visit_id=visit.id,
            _external=True,
        )
    except RuntimeError:
        visit_url = f"[Log in to MediScan AI → Patient {patient.mrn} → Visit {visit.visit_number}]"

    tier_color = {"HIGH": "#C62828", "MONITOR": "#E65100"}.get(prediction.risk_tier, "#1565C0")

    ctx = dict(
        patient        = patient,
        visit          = visit,
        prediction     = prediction,
        triggered      = triggered,
        top_shap       = top_shap,
        visit_url      = visit_url,
        recipient_name = recipient_name,
        tier_color     = tier_color,
        generated_at   = datetime.utcnow(),
        test_mode      = bool(test_to),
    )

    html_body = render_template("email/alert_high_risk.html", **ctx)

    # ── Plain-text fallback ────────────────────────────────────────────────
    text_body = _plain_text(patient, visit, prediction, triggered, visit_url)

    # ── Subject line ───────────────────────────────────────────────────────
    icon     = "⚠" if prediction.risk_tier == "HIGH" else "◔"
    subject  = (
        f"{icon} {prediction.risk_tier} RISK ALERT — "
        f"{patient.full_name} ({patient.mrn})"
    )

    msg = Message(
        subject    = subject,
        recipients = [recipient],
        html       = html_body,
        body       = text_body,
    )

    try:
        mail.send(msg)
        log.info(
            "Alert email sent  tier=%s  patient=%s  to=%s",
            prediction.risk_tier, patient.mrn, recipient,
        )
        return True
    except Exception as exc:
        log.error("Failed to send alert email for %s: %s", patient.mrn, exc)
        return False


def send_monitor_alert(
    patient:    "Patient",
    visit:      "Visit",
    prediction: "Prediction",
) -> bool:
    """Send a softer MONITOR-tier alert (same template, different subject/colour)."""
    return send_high_risk_alert(patient, visit, prediction)


# ── Plain-text fallback ────────────────────────────────────────────────────────

def _plain_text(patient, visit, prediction, triggered, visit_url) -> str:
    lines = [
        "=" * 60,
        f"MediScan AI  —  {prediction.risk_tier} RISK ALERT",
        "=" * 60,
        "",
        f"Patient   : {patient.full_name}",
        f"MRN       : {patient.mrn}",
        f"DOB       : {patient.date_of_birth.strftime('%d %b %Y') if patient.date_of_birth else '—'}",
        f"Age       : {patient.age or '—'} years",
        "",
        f"Visit #   : {visit.visit_number}  ({visit.visit_date.strftime('%d %b %Y')})",
        f"Doctor    : {patient.assigned_doctor.full_name if patient.assigned_doctor else 'Unassigned'}",
        "",
        f"Cardiac Risk Score : {prediction.risk_score} / 100",
        f"Risk Tier          : {prediction.risk_tier}",
        f"Model Probability  : {prediction.confidence_pct}%",
        "",
    ]

    if triggered:
        lines.append(f"Triggered Clinical Rules ({len(triggered)}):")
        for r in triggered:
            lines.append(f"  ⚡ {r}")
        lines.append("")

    lines += [
        "─" * 60,
        "View full results + AI recommendations:",
        visit_url,
        "",
        "─" * 60,
        "This alert was generated automatically by MediScan AI.",
        "Do NOT reply to this email.",
        "─" * 60,
    ]
    return "\n".join(lines)
