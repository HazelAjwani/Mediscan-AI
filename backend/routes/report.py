"""
PDF Clinical Report route.

GET /patient/<patient_id>/visit/<visit_id>/report.pdf
    → streams a WeasyPrint-generated PDF to the browser (download).

GET /patient/<patient_id>/visit/<visit_id>/report.html  (preview, same template)
    → returns the raw HTML so you can inspect / print from browser.
"""

import base64
import math
from datetime import datetime

from flask import Blueprint, abort, make_response, render_template
from flask_login import current_user, login_required
from weasyprint import HTML

from backend.database.models import Patient, Visit
from backend.utils.clinical_recommender import (
    generate_cardiac_recommendations,
    generate_pneumonia_recommendations,
)

report_bp = Blueprint("report", __name__)

# ── Human-readable feature labels ────────────────────────────────────────────
FEATURE_LABELS = {
    "age":      "Age (years)",
    "sex":      "Sex",
    "cp":       "Chest Pain Type",
    "trestbps": "Resting BP (mmHg)",
    "chol":     "Cholesterol (mg/dL)",
    "fbs":      "Fasting Blood Sugar >120",
    "restecg":  "Resting ECG",
    "thalach":  "Max Heart Rate",
    "exang":    "Exercise-Induced Angina",
    "oldpeak":  "ST Depression",
    "slope":    "ST Slope",
    "ca":       "Major Vessels (Fluoroscopy)",
    "thal":     "Thal",
}


# ── Access guard ──────────────────────────────────────────────────────────────
def _can_view(patient: Patient) -> bool:
    role = current_user.role
    if role == "lab_staff":
        return True
    if role == "doctor":
        dp = current_user.doctor_profile
        return dp is not None and patient.assigned_doctor_id == dp.id
    if role == "patient":
        pr = current_user.patient_record
        return pr is not None and pr.id == patient.id
    return False


# ── SVG helper — semicircular gauge ──────────────────────────────────────────
def _gauge_svg(score: int, tier: str) -> str:
    """Return an inline SVG semicircular gauge for the given risk score."""
    cx, cy, r = 110, 100, 80
    needle_r = 70

    color = {"HIGH": "#C62828", "MONITOR": "#E65100"}.get(tier, "#2E7D32")

    # Background arc zones (low → green, mid → orange, high → red)
    def _arc_path(start_deg: float, end_deg: float, col: str, width: int = 16) -> str:
        sr = math.radians(start_deg)
        er = math.radians(end_deg)
        x1 = cx + r * math.cos(sr)
        y1 = cy - r * math.sin(sr)
        x2 = cx + r * math.cos(er)
        y2 = cy - r * math.sin(er)
        laf = 1 if abs(end_deg - start_deg) > 180 else 0
        sweep = 0  # counter-clockwise
        return (
            f'<path d="M {x1:.2f},{y1:.2f} A {r},{r} 0 {laf},{sweep} {x2:.2f},{y2:.2f}"'
            f' fill="none" stroke="{col}" stroke-width="{width}"'
            f' stroke-linecap="round"/>'
        )

    # Gauge fill — from 180° down to the score position
    score_deg = 180 - (score / 100 * 180)
    laf_fill  = 1 if score > 50 else 0
    sx = cx + r * math.cos(math.radians(180))
    sy = cy - r * math.sin(math.radians(180))
    ex = cx + r * math.cos(math.radians(score_deg))
    ey = cy - r * math.sin(math.radians(score_deg))
    fill_path = (
        f'<path d="M {sx:.2f},{sy:.2f} A {r},{r} 0 {laf_fill},0 {ex:.2f},{ey:.2f}"'
        f' fill="none" stroke="{color}" stroke-width="16" stroke-linecap="round" opacity="0.9"/>'
    )

    # Needle
    needle_ang = math.radians(score_deg)
    nx = cx + needle_r * math.cos(needle_ang)
    ny = cy - needle_r * math.sin(needle_ang)
    needle = (
        f'<line x1="{cx}" y1="{cy}" x2="{nx:.2f}" y2="{ny:.2f}"'
        f' stroke="#37474F" stroke-width="3" stroke-linecap="round"/>'
        f'<circle cx="{cx}" cy="{cy}" r="5" fill="#37474F"/>'
    )

    # Labels
    labels = (
        f'<text x="{cx - r - 8}" y="{cy + 18}" font-size="9" fill="#555" text-anchor="middle">0</text>'
        f'<text x="{cx}" y="{cy - r - 8}" font-size="9" fill="#555" text-anchor="middle">50</text>'
        f'<text x="{cx + r + 8}" y="{cy + 18}" font-size="9" fill="#555" text-anchor="middle">100</text>'
    )
    score_label = (
        f'<text x="{cx}" y="{cy + 28}" font-size="22" font-weight="bold" '
        f'fill="{color}" text-anchor="middle">{score}</text>'
        f'<text x="{cx}" y="{cy + 42}" font-size="9" fill="#666" text-anchor="middle">/100</text>'
    )
    tier_label = (
        f'<text x="{cx}" y="{cy + 56}" font-size="10" font-weight="bold" '
        f'fill="{color}" text-anchor="middle">{tier}</text>'
    )

    bg_arc = _arc_path(0, 180, "#EEEEEE", 16)

    return (
        f'<svg width="220" height="120" viewBox="0 0 220 110" xmlns="http://www.w3.org/2000/svg">'
        f'{bg_arc}{fill_path}{needle}{labels}{score_label}{tier_label}'
        f'</svg>'
    )


# ── SHAP bar chart SVG ────────────────────────────────────────────────────────
def _shap_svg(shap_rows: list[dict]) -> str:
    """
    shap_rows: [{feature, shap_value, value}, ...]  (already top-N, sorted by |shap|)
    Returns an inline SVG horizontal bar chart.
    """
    if not shap_rows:
        return ""

    max_val   = max(abs(r["shap_value"]) for r in shap_rows) or 1
    bar_width = 140   # max bar px
    row_h     = 24
    label_w   = 170
    val_w     = 50
    total_w   = label_w + bar_width * 2 + 20 + val_w
    total_h   = len(shap_rows) * row_h + 10

    svgparts = [
        f'<svg width="{total_w}" height="{total_h}" '
        f'viewBox="0 0 {total_w} {total_h}" xmlns="http://www.w3.org/2000/svg" '
        f'font-family="Arial,sans-serif" font-size="10">'
    ]

    center_x = label_w + bar_width  # zero line

    for i, row in enumerate(shap_rows):
        y      = i * row_h + 4
        sv     = row["shap_value"]
        feat   = FEATURE_LABELS.get(row["feature"], row["feature"])
        fval   = row.get("value", "")
        color  = "#C62828" if sv > 0 else "#1565C0"
        bw     = int(abs(sv) / max_val * bar_width)
        bar_x  = center_x if sv >= 0 else center_x - bw
        mid_y  = y + row_h // 2

        # Row background (alternating)
        if i % 2 == 0:
            svgparts.append(
                f'<rect x="0" y="{y}" width="{total_w}" height="{row_h}" fill="#F9FAFB"/>'
            )

        # Feature label (right-aligned)
        svgparts.append(
            f'<text x="{label_w - 6}" y="{mid_y + 4}" text-anchor="end" '
            f'fill="#333">{feat}</text>'
        )

        # Bar
        if bw > 0:
            svgparts.append(
                f'<rect x="{bar_x}" y="{y + 5}" width="{bw}" height="{row_h - 10}" '
                f'fill="{color}" rx="2"/>'
            )

        # Zero line
        svgparts.append(
            f'<line x1="{center_x}" y1="{y}" x2="{center_x}" y2="{y + row_h}" '
            f'stroke="#CCCCCC" stroke-width="1"/>'
        )

        # SHAP value text
        svgparts.append(
            f'<text x="{center_x + bar_width + 6}" y="{mid_y + 4}" fill="{color}" '
            f'font-weight="bold">{sv:+.3f}</text>'
        )

    svgparts.append("</svg>")
    return "".join(svgparts)


# ── Route ─────────────────────────────────────────────────────────────────────
def _build_report_context(patient_id: int, visit_id: int) -> dict:
    patient = Patient.query.get_or_404(patient_id)
    visit   = Visit.query.get_or_404(visit_id)

    if visit.patient_id != patient.id:
        abort(404)
    if not _can_view(patient):
        abort(403)

    heart_pred  = visit.heart_prediction
    heart_exp   = heart_pred.explanation if heart_pred else None
    pneumo_pred = visit.pneumonia_prediction

    # Recommendations
    cardiac_rec = None
    if heart_pred:
        ci = visit.clinical_input
        cardiac_rec = generate_cardiac_recommendations(
            risk_tier         = heart_pred.risk_tier,
            risk_score        = heart_pred.risk_score,
            triggered_rules   = heart_pred.triggered_rules,
            top_shap          = heart_exp.shap_values[:8] if heart_exp else [],
            clinical_features = ci.to_dict() if ci else {},
            patient_history   = patient.history,
        )

    pneumo_rec = None
    if pneumo_pred:
        pneumo_rec = generate_pneumonia_recommendations(
            risk_tier  = pneumo_pred.risk_tier,
            risk_score = pneumo_pred.risk_score,
        )

    # Gauge SVGs
    heart_gauge_svg = (
        _gauge_svg(heart_pred.risk_score, heart_pred.risk_tier)
        if heart_pred else ""
    )
    pneumo_gauge_svg = (
        _gauge_svg(pneumo_pred.risk_score, pneumo_pred.risk_tier)
        if pneumo_pred else ""
    )

    # SHAP bar chart SVG
    shap_chart_svg = ""
    if heart_exp and heart_exp.shap_values:
        rows = sorted(heart_exp.shap_values, key=lambda r: abs(r.get("shap_value", 0)), reverse=True)
        shap_chart_svg = _shap_svg(rows[:10])

    # Grad-CAM — stored as base64 on the pneumonia explanation
    gradcam_data_uri = None
    pneumo_exp = pneumo_pred.explanation if pneumo_pred else None
    if pneumo_exp and pneumo_exp.gradcam_b64:
        gradcam_data_uri = "data:image/png;base64," + pneumo_exp.gradcam_b64

    return dict(
        patient          = patient,
        visit            = visit,
        heart_pred       = heart_pred,
        heart_exp        = heart_exp,
        pneumo_pred      = pneumo_pred,
        cardiac_rec      = cardiac_rec,
        pneumo_rec       = pneumo_rec,
        heart_gauge_svg  = heart_gauge_svg,
        pneumo_gauge_svg = pneumo_gauge_svg,
        shap_chart_svg   = shap_chart_svg,
        gradcam_data_uri = gradcam_data_uri,
        generated_at     = datetime.utcnow(),
        reporter         = current_user,
        feature_labels   = FEATURE_LABELS,
    )


@report_bp.route("/patient/<int:patient_id>/visit/<int:visit_id>/report.pdf")
@login_required
def download_pdf(patient_id: int, visit_id: int):
    ctx  = _build_report_context(patient_id, visit_id)
    html = render_template("report.html", **ctx)
    pdf  = HTML(string=html, base_url=None).write_pdf()

    patient  = ctx["patient"]
    visit    = ctx["visit"]
    filename = f"MediScan_{patient.mrn}_Visit{visit.visit_number}.pdf"

    response = make_response(pdf)
    response.headers["Content-Type"]        = "application/pdf"
    response.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    return response


@report_bp.route("/patient/<int:patient_id>/visit/<int:visit_id>/report.html")
@login_required
def preview_report(patient_id: int, visit_id: int):
    """Preview the report as raw HTML — useful during development."""
    ctx = _build_report_context(patient_id, visit_id)
    return render_template("report.html", **ctx)
