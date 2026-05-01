"""Patient portal — read-only view of own records."""

from flask import Blueprint, abort, render_template
from flask_login import current_user, login_required

portal_bp = Blueprint("portal", __name__, url_prefix="/portal")


@portal_bp.route("/timeline")
@login_required
def timeline():
    if current_user.role != "patient":
        abort(403)
    patient = current_user.patient_record
    if not patient:
        abort(404)
    import json
    return render_template(
        "portal/timeline.html",
        patient=patient,
        risk_trend=json.dumps(patient.risk_trend),
    )
