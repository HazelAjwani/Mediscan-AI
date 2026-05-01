"""
Module 3 – Composite Risk Scorer
Owner  : Hazel Ajwani

Combines raw model probability with a rule-based clinical severity index
to produce a 0–100 composite risk score and a three-tier alert classification.

Algorithm (paper Section III-E):
  composite = 0.70 × model_probability × 100
            + 0.30 × vital_index_score

  vital_index_score is derived from absolute clinical values
  (e.g., systolic BP > 140 mmHg, resting HR < 100 bpm as max exercise HR)
  and is normalised to [0, 100].

Three-tier classification (paper Section III-E):
  score ≥ 65  → HIGH RISK   — alert banner, top SHAP contributors highlighted red
  score 40–64 → MONITOR     — monitoring recommendation
  score < 40  → LOW RISK    — routine care confirmation

Paper quote:
  'This three-tier scheme, rather than a binary alert, was designed in response
   to prior-literature findings that binary CDSS alerts are frequently dismissed
   due to poor specificity.'
"""

from dataclasses import dataclass, field

# ──────────────────────────────────────────────────────────────────────────────
# Configurable thresholds (defaults from paper)
# ──────────────────────────────────────────────────────────────────────────────
HIGH_RISK_THRESHOLD = 65
MONITOR_THRESHOLD   = 40

MODEL_WEIGHT = 0.70
VITAL_WEIGHT = 0.30

# Maximum possible raw vital points (used to normalise the vital component to 0–100)
MAX_CARDIAC_VITAL   = 55
MAX_PNEUMONIA_VITAL = 45


# ──────────────────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class RiskResult:
    score: int                    # 0–100 composite integer score
    tier: str                     # 'HIGH' | 'MONITOR' | 'LOW'
    tier_label: str               # human-readable label for the dashboard
    tier_color: str               # hex color for UI badges
    tier_bg_color: str            # lighter background hex for alert panels
    model_probability: float      # raw model output [0, 1]
    vital_score_raw: int          # un-normalised rule-based points
    vital_score_pct: float        # normalised vital score [0, 100]
    composite: float              # pre-rounding composite value
    triggered_rules: list[str] = field(default_factory=list)  # which rules fired


@dataclass
class AlertSummary:
    """High-level summary shown in the dashboard alert banner."""
    show_alert: bool
    tier: str
    tier_label: str
    score: int
    tier_color: str
    tier_bg_color: str
    top_contributors: list[str]   # top SHAP feature names (highlighted in red if HIGH)
    triggered_rules: list[str]


# ──────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────────────
def _classify_tier(score: int) -> tuple[str, str, str, str]:
    if score >= HIGH_RISK_THRESHOLD:
        return "HIGH",    "High Risk — Immediate Attention Required",    "#D32F2F", "#FFEBEE"
    if score >= MONITOR_THRESHOLD:
        return "MONITOR", "Monitor — Elevated Risk, Recommend Follow-up", "#E65100", "#FFF3E0"
    return     "LOW",    "Low Risk — Routine Care Recommended",           "#2E7D32", "#E8F5E9"


def _composite(model_prob: float, vital_pct: float) -> tuple[float, int]:
    raw = MODEL_WEIGHT * model_prob * 100.0 + VITAL_WEIGHT * vital_pct
    score = max(0, min(100, round(raw)))
    return raw, score


# ──────────────────────────────────────────────────────────────────────────────
# Cardiac risk scorer
# ──────────────────────────────────────────────────────────────────────────────
def compute_heart_risk(
    model_probability: float,
    clinical_features: dict,
) -> RiskResult:
    """
    Compute composite cardiac risk score from ensemble probability + vital rules.

    Parameters
    ----------
    model_probability : float in [0, 1]
        Output of SoftVotingEnsemble.predict_proba(X)[:, 1]
    clinical_features : dict
        Raw (pre-normalisation) values as entered in the web form.
        Relevant keys: trestbps, thalach, oldpeak, cp, fbs, exang

    Returns
    -------
    RiskResult
    """
    raw = 0
    triggered = []

    # Rule 1: Resting blood pressure > 140 mmHg  (hypertension stage 2)
    trestbps = float(clinical_features.get("trestbps", 0))
    if trestbps > 140:
        raw += 15
        triggered.append(f"Resting BP {trestbps:.0f} mmHg > 140 mmHg  (+15 pts)")

    # Rule 2: Maximum heart rate achieved < 100 bpm  (poor chronotropic response)
    thalach = float(clinical_features.get("thalach", 150))
    if thalach < 100:
        raw += 15
        triggered.append(f"Max HR {thalach:.0f} bpm < 100 bpm  (+15 pts)")

    # Rule 3: ST depression (oldpeak) > 2.0  (significant ischaemia marker)
    oldpeak = float(clinical_features.get("oldpeak", 0))
    if oldpeak > 2.0:
        raw += 10
        triggered.append(f"ST depression (oldpeak) {oldpeak:.1f} > 2.0  (+10 pts)")

    # Rule 4: Chest pain type = 4  (asymptomatic — paradoxically highest MI risk)
    cp = int(float(clinical_features.get("cp", 0)))
    if cp == 4:
        raw += 10
        triggered.append("Chest pain type 4 (asymptomatic) — highest MI risk  (+10 pts)")

    # Rule 5: Fasting blood sugar > 120 mg/dl  (diabetes/pre-diabetes marker)
    fbs = int(float(clinical_features.get("fbs", 0)))
    if fbs == 1:
        raw += 5
        triggered.append("Fasting blood sugar > 120 mg/dl  (+5 pts)")

    vital_pct = min(raw, MAX_CARDIAC_VITAL) / MAX_CARDIAC_VITAL * 100.0
    composite, score = _composite(model_probability, vital_pct)
    tier, tier_label, tier_color, tier_bg = _classify_tier(score)

    return RiskResult(
        score=score, tier=tier, tier_label=tier_label,
        tier_color=tier_color, tier_bg_color=tier_bg,
        model_probability=model_probability,
        vital_score_raw=raw, vital_score_pct=round(vital_pct, 2),
        composite=round(composite, 2), triggered_rules=triggered,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Pneumonia risk scorer
# ──────────────────────────────────────────────────────────────────────────────
def compute_pneumonia_risk(
    model_probability: float,
    clinical_features: dict | None = None,
) -> RiskResult:
    """
    Compute composite pneumonia risk score from CNN probability + vital rules.

    Parameters
    ----------
    model_probability : float in [0, 1]
        Calibrated PNEUMONIA class probability from ResNet-18.
    clinical_features : dict (optional)
        Keys: temperature_c, spo2, respiratory_rate

    Returns
    -------
    RiskResult
    """
    cf = clinical_features or {}
    raw = 0
    triggered = []

    # Rule 1: Fever > 38.5 °C
    temp = float(cf.get("temperature_c", 37.0))
    if temp > 38.5:
        raw += 15
        triggered.append(f"Temperature {temp:.1f}°C > 38.5°C  (+15 pts)")

    # Rule 2: Oxygen saturation (SpO2) < 95%
    spo2 = float(cf.get("spo2", 98.0))
    if spo2 < 95:
        raw += 20
        triggered.append(f"SpO2 {spo2:.0f}% < 95%  (+20 pts)")

    # Rule 3: Elevated respiratory rate > 25 breaths/min
    rr = float(cf.get("respiratory_rate", 16))
    if rr > 25:
        raw += 10
        triggered.append(f"Respiratory rate {rr:.0f} > 25 breaths/min  (+10 pts)")

    vital_pct = min(raw, MAX_PNEUMONIA_VITAL) / MAX_PNEUMONIA_VITAL * 100.0
    composite, score = _composite(model_probability, vital_pct)
    tier, tier_label, tier_color, tier_bg = _classify_tier(score)

    return RiskResult(
        score=score, tier=tier, tier_label=tier_label,
        tier_color=tier_color, tier_bg_color=tier_bg,
        model_probability=model_probability,
        vital_score_raw=raw, vital_score_pct=round(vital_pct, 2),
        composite=round(composite, 2), triggered_rules=triggered,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Alert summary builder (consumed by Flask response)
# ──────────────────────────────────────────────────────────────────────────────
def build_alert_summary(
    risk: RiskResult,
    top_contributors: list[str],
) -> AlertSummary:
    """
    Build the AlertSummary object that the Flask route sends to the template.

    Parameters
    ----------
    risk             : RiskResult from compute_heart_risk / compute_pneumonia_risk
    top_contributors : top-3 SHAP feature names from patient_waterfall()['top_contributors']
    """
    return AlertSummary(
        show_alert=risk.tier in ("HIGH", "MONITOR"),
        tier=risk.tier,
        tier_label=risk.tier_label,
        score=risk.score,
        tier_color=risk.tier_color,
        tier_bg_color=risk.tier_bg_color,
        top_contributors=top_contributors[:3],
        triggered_rules=risk.triggered_rules,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Serialisation helper (for Flask JSON responses)
# ──────────────────────────────────────────────────────────────────────────────
def risk_to_dict(risk: RiskResult) -> dict:
    return {
        "score":             risk.score,
        "tier":              risk.tier,
        "tier_label":        risk.tier_label,
        "tier_color":        risk.tier_color,
        "tier_bg_color":     risk.tier_bg_color,
        "model_probability": round(risk.model_probability, 4),
        "vital_score_raw":   risk.vital_score_raw,
        "vital_score_pct":   risk.vital_score_pct,
        "composite":         risk.composite,
        "triggered_rules":   risk.triggered_rules,
    }


def alert_to_dict(alert: AlertSummary) -> dict:
    return {
        "show_alert":       alert.show_alert,
        "tier":             alert.tier,
        "tier_label":       alert.tier_label,
        "score":            alert.score,
        "tier_color":       alert.tier_color,
        "tier_bg_color":    alert.tier_bg_color,
        "top_contributors": alert.top_contributors,
        "triggered_rules":  alert.triggered_rules,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Entry point — demo
# ──────────────────────────────────────────────────────────────────────────────
def _demo_case(label: str, prob: float, features: dict, fn=compute_heart_risk) -> None:
    r = fn(prob, features)
    print(f"\n  {label}")
    print(f"    Model probability : {prob:.2f}  ({prob*100:.0f}%)")
    print(f"    Vital score       : {r.vital_score_raw} raw pts → {r.vital_score_pct:.1f}%")
    print(f"    Composite         : {r.composite:.1f}")
    print(f"    ┌─ Score  : {r.score}/100")
    print(f"    └─ Tier   : [{r.tier}]  {r.tier_label}")
    if r.triggered_rules:
        for rule in r.triggered_rules:
            print(f"       ⚠  {rule}")
    else:
        print("       ✓  No vital sign rules triggered")


def run_demo() -> None:
    print("=" * 65)
    print("MediScan AI – Module 3: Risk Scorer Demo")
    print("=" * 65)
    print("\nCardiac Risk — three representative scenarios:\n")

    _demo_case(
        "Case A: LOW RISK   (young patient, normal vitals)",
        prob=0.12,
        features={"trestbps": 120, "thalach": 165, "oldpeak": 0.5, "cp": 2, "fbs": 0},
    )
    _demo_case(
        "Case B: MONITOR    (moderate probability, borderline vitals)",
        prob=0.55,
        features={"trestbps": 135, "thalach": 110, "oldpeak": 1.8, "cp": 3, "fbs": 0},
    )
    _demo_case(
        "Case C: HIGH RISK  (high probability, multiple vital flags)",
        prob=0.83,
        features={"trestbps": 158, "thalach": 88, "oldpeak": 2.8, "cp": 4, "fbs": 1},
    )

    print("\n\nPneumonia Risk — three representative scenarios:\n")

    _demo_case(
        "Case D: LOW RISK   (low CNN probability, normal vitals)",
        prob=0.08,
        features={"temperature_c": 37.1, "spo2": 98, "respiratory_rate": 14},
        fn=compute_pneumonia_risk,
    )
    _demo_case(
        "Case E: HIGH RISK  (high CNN probability, O2 drop + fever)",
        prob=0.91,
        features={"temperature_c": 39.2, "spo2": 92, "respiratory_rate": 28},
        fn=compute_pneumonia_risk,
    )

    print("\n[done] Risk scorer demo complete.\n")


if __name__ == "__main__":
    run_demo()
