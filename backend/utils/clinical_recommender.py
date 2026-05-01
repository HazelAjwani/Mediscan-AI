"""
Clinical Recommendation Engine for MediScan AI.

Generates structured, clinician-facing recommendations by combining:
  • Risk tier and composite score
  • Triggered vital-sign rules (from risk_scorer)
  • Top SHAP feature contributors (which features drove the prediction)
  • Raw clinical feature values

Output structure (RecommendationReport dataclass):
  risk_explanation  — plain-language summary of WHY the patient is at risk
  immediate_actions — ordered list of time-sensitive steps
  recommended_tests — specific diagnostic investigations
  medication_hints  — drug-class considerations (not prescriptions)
  lifestyle_advice  — modifiable risk factor guidance
  follow_up         — suggested review timeline
  urgency_color     — hex colour for the UI card header
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from backend.database.models import PatientHistory


# ── Output structure ──────────────────────────────────────────────────────────

@dataclass
class RecommendationReport:
    risk_explanation:  str
    immediate_actions: list[str] = field(default_factory=list)
    recommended_tests: list[str] = field(default_factory=list)
    medication_hints:  list[str] = field(default_factory=list)
    lifestyle_advice:  list[str] = field(default_factory=list)
    follow_up:         str = ""
    urgency_color:     str = "#2E7D32"   # green default
    urgency_label:     str = "Routine"


# ── Feature-to-recommendation map ────────────────────────────────────────────
# Maps SHAP feature name fragments → (test recommendation, why it matters)

_FEATURE_TEST_MAP = {
    "cp_4":         ("Silent ischaemia work-up (asymptomatic CP type 4)", "Asymptomatic presentation masks true disease burden"),
    "cp_3":         ("Non-anginal chest pain evaluation — rule out GERD, musculoskeletal", None),
    "thalach":      ("Exercise stress test — assess chronotropic reserve", "Low max HR indicates impaired cardiac output response"),
    "oldpeak":      ("12-lead ECG + Holter monitoring", "Elevated ST depression indicates myocardial ischaemia"),
    "exang":        ("Coronary angiography consideration", "Exercise-induced angina strongly correlates with obstructive CAD"),
    "ca":           ("CT coronary angiography (CTCA)", "Calcified vessels visible on fluoroscopy indicate advanced atherosclerosis"),
    "thal_7":       ("Myocardial perfusion imaging (MPI / SPECT)", "Reversible thalassemia defect indicates viable but ischaemic myocardium"),
    "thal_6":       ("Cardiac MRI for scar tissue mapping", "Fixed thalassemia defect suggests prior myocardial infarction"),
    "trestbps":     ("24-hour ambulatory blood pressure monitoring (ABPM)", "Sustained hypertension accelerates coronary artery disease"),
    "chol":         ("Fasting lipid profile + ApoB / LDL-C ratio", "Elevated cholesterol drives atherosclerotic plaque formation"),
    "restecg_1":    ("Serial ECG + cardiac biomarkers (troponin I/T)", "ST-T wave abnormality may indicate active ischaemia"),
    "restecg_2":    ("Echocardiography for LV function assessment", "LV hypertrophy linked to diastolic dysfunction and heart failure risk"),
    "slope_2":      ("Stress echocardiography", "Flat ST slope during exercise indicates poor haemodynamic reserve"),
    "slope_3":      ("Urgent coronary angiography", "Downsloping ST is the most ominous exercise ECG finding"),
    "fbs":          ("HbA1c + fasting glucose + diabetes screening", "Diabetic patients have 2–4× higher CAD risk"),
}

_FEATURE_MED_MAP = {
    "trestbps":   "ACE inhibitor or ARB for hypertension management (per physician discretion)",
    "chol":       "Statin therapy consideration (high-intensity: atorvastatin 40–80 mg)",
    "fbs":        "Metformin or GLP-1 agonist if diabetic — discuss with endocrinologist",
    "exang":      "Sublingual nitrate for angina relief; long-acting nitrate for prophylaxis",
    "oldpeak":    "Beta-blocker (bisoprolol/metoprolol) to reduce ischaemic burden",
    "thal_7":     "Antiplatelet therapy (aspirin 75–100 mg daily) + consider dual antiplatelet",
    "ca":         "Antiplatelet therapy + statin + consider PCI/CABG referral",
}


# ── Main function ─────────────────────────────────────────────────────────────

def generate_cardiac_recommendations(
    risk_tier: str,
    risk_score: int,
    triggered_rules: list[str],
    top_shap: list[dict],               # [{feature, shap_value, value}, ...]
    clinical_features: dict,            # raw {age, sex, cp, trestbps, ...}
    patient_history: "PatientHistory | None" = None,
) -> RecommendationReport:
    """
    Generate a structured clinical recommendation report for a cardiac prediction.

    Parameters
    ----------
    risk_tier        : 'HIGH' | 'MONITOR' | 'LOW'
    risk_score       : 0–100 composite score
    triggered_rules  : list of rule strings from risk_scorer
    top_shap         : top SHAP contributors [{feature, shap_value, value}]
    clinical_features: raw 13 Cleveland feature values

    Returns
    -------
    RecommendationReport
    """

    report = RecommendationReport(risk_explanation="")

    # ── Urgency level ─────────────────────────────────────────────────────────
    if risk_tier == "HIGH":
        report.urgency_color = "#C62828"
        report.urgency_label = "Urgent — Immediate Action Required"
    elif risk_tier == "MONITOR":
        report.urgency_color = "#E65100"
        report.urgency_label = "Moderate — Scheduled Evaluation Needed"
    else:
        report.urgency_color = "#2E7D32"
        report.urgency_label = "Low — Routine Monitoring"

    # ── Risk explanation ──────────────────────────────────────────────────────
    report.risk_explanation = _build_explanation(
        risk_tier, risk_score, triggered_rules, top_shap, clinical_features
    )

    # ── Immediate actions ─────────────────────────────────────────────────────
    if risk_tier == "HIGH":
        report.immediate_actions = [
            "Urgent cardiology referral — do not discharge without review",
            "Obtain 12-lead ECG immediately",
            "Draw cardiac biomarkers: troponin I/T, BNP / NT-proBNP, CK-MB",
            "Continuous cardiac monitoring (pulse oximetry, BP every 15 min)",
            "Establish IV access; keep patient NPO pending further evaluation",
        ]
        if clinical_features.get("exang", 0) == 1:
            report.immediate_actions.append(
                "Administer sublingual glyceryl trinitrate (GTN) if angina present; re-assess in 5 min"
            )
        if clinical_features.get("trestbps", 0) > 160:
            report.immediate_actions.append(
                "Hypertensive urgency protocol — IV labetalol / nicardipine per attending"
            )

    elif risk_tier == "MONITOR":
        report.immediate_actions = [
            "Schedule cardiology out-patient appointment within 2 weeks",
            "Obtain resting 12-lead ECG at this visit",
            "Order fasting blood panel (lipids, glucose, renal function)",
            "Educate patient on warning symptoms: chest pain, dyspnoea, palpitations → ER immediately",
        ]

    else:
        report.immediate_actions = [
            "Continue current management; reinforce lifestyle modifications",
            "Annual cardiac risk review recommended",
        ]

    # ── Recommended tests (feature-driven) ───────────────────────────────────
    tests_added = set()
    risk_shap = [s for s in top_shap if s.get("shap_value", 0) > 0]  # disease-pushing only

    for entry in risk_shap[:6]:
        feat = entry.get("feature", "")
        for key, (test, _) in _FEATURE_TEST_MAP.items():
            if key in feat and test not in tests_added:
                report.recommended_tests.append(test)
                tests_added.add(test)

    # Always include for HIGH
    if risk_tier == "HIGH":
        for t in [
            "Echocardiogram (transthoracic) — assess LVEF and wall motion",
            "Coronary artery calcium (CAC) score if CTCA not available",
        ]:
            if t not in tests_added:
                report.recommended_tests.append(t)

    if not report.recommended_tests:
        report.recommended_tests = [
            "Resting ECG",
            "Fasting lipid profile",
            "Blood glucose and HbA1c",
        ]

    # ── Medication hints ──────────────────────────────────────────────────────
    meds_added = set()
    for entry in risk_shap[:5]:
        feat = entry.get("feature", "")
        for key, med in _FEATURE_MED_MAP.items():
            if key in feat and med not in meds_added:
                report.medication_hints.append(med)
                meds_added.add(med)

    if risk_tier in ("HIGH", "MONITOR") and not report.medication_hints:
        report.medication_hints = [
            "Aspirin 75 mg daily if not contraindicated",
            "Statin therapy per lipid levels (discuss with physician)",
        ]

    if report.medication_hints:
        report.medication_hints.append(
            "⚠ These are indicative drug classes only — prescribing authority rests with the attending physician."
        )

    # ── Patient history augmentation ─────────────────────────────────────────
    if patient_history:
        _apply_history(report, patient_history, risk_tier)

    # ── Lifestyle advice ──────────────────────────────────────────────────────
    report.lifestyle_advice = _build_lifestyle(clinical_features, risk_tier,
                                               patient_history)

    # ── Follow-up timeline ────────────────────────────────────────────────────
    if risk_tier == "HIGH":
        report.follow_up = (
            "Hospital admission for observation or same-day cardiology review. "
            "Repeat assessment within 24–48 hours. "
            "Next MediScan visit: within 1 week post-discharge."
        )
    elif risk_tier == "MONITOR":
        report.follow_up = (
            "Out-patient cardiology review within 2 weeks. "
            "Repeat MediScan assessment in 4–6 weeks to monitor trend. "
            "Patient to return immediately if symptoms worsen."
        )
    else:
        report.follow_up = (
            "Routine annual review. "
            "Next MediScan assessment in 3–6 months. "
            "Encourage patient to track blood pressure and cholesterol at home."
        )

    return report


# ── Pneumonia recommendations ─────────────────────────────────────────────────

def generate_pneumonia_recommendations(
    risk_tier: str,
    risk_score: int,
    predicted_class: str,
    triggered_rules: list[str],
    vitals: dict,
) -> RecommendationReport:
    """Generate recommendations for pneumonia prediction results."""

    report = RecommendationReport(risk_explanation="")

    if risk_tier == "HIGH":
        report.urgency_color = "#C62828"
        report.urgency_label = "Urgent — Severe Pneumonia Suspected"
    elif risk_tier == "MONITOR":
        report.urgency_color = "#E65100"
        report.urgency_label = "Moderate — Community-Acquired Pneumonia"
    else:
        report.urgency_color = "#2E7D32"
        report.urgency_label = "Low — Monitor for Symptoms"

    spo2  = vitals.get("spo2", 98)
    temp  = vitals.get("temperature_c", 37.0)
    rr    = vitals.get("respiratory_rate", 16)

    if predicted_class == "PNEUMONIA":
        report.risk_explanation = (
            f"The ResNet-18 CNN model classifies this chest X-ray as consistent with "
            f"pneumonia (composite risk score: {risk_score}/100). "
        )
        if spo2 < 94:
            report.risk_explanation += f"SpO₂ of {spo2}% is critically low, indicating impaired gas exchange. "
        if temp > 38.5:
            report.risk_explanation += f"Temperature of {temp}°C suggests active infection. "
        if rr > 20:
            report.risk_explanation += f"Respiratory rate of {rr} br/min indicates respiratory distress. "
    else:
        report.risk_explanation = (
            f"Chest X-ray does not show primary pneumonia features "
            f"(score: {risk_score}/100). Continue to monitor respiratory symptoms."
        )

    if risk_tier == "HIGH":
        report.immediate_actions = [
            "Administer supplemental oxygen to maintain SpO₂ ≥ 94%",
            "Blood cultures × 2 before antibiotic administration",
            "Sputum culture and Gram stain",
            "Consider hospital admission — assess PSI / CURB-65 score",
            "IV fluid resuscitation if haemodynamically unstable",
        ]
        report.recommended_tests = [
            "Repeat chest X-ray in 24–48 hours",
            "ABG (arterial blood gas) if SpO₂ < 92%",
            "FBC, CRP, procalcitonin, LFTs, U&E",
            "Urine Legionella and pneumococcal antigen",
            "CT chest if consolidation atypical or non-resolving",
        ]
        report.medication_hints = [
            "Empirical antibiotic therapy per local CAP guidelines (e.g., amoxicillin + clarithromycin)",
            "IV co-amoxiclav + azithromycin for moderate–severe CAP",
            "Dexamethasone consideration for severe CAP (per attending)",
            "⚠ Prescribing authority rests with the attending physician.",
        ]
        report.follow_up = "Hospital admission strongly recommended. Re-imaging in 6 weeks post-treatment to confirm resolution."
    elif risk_tier == "MONITOR":
        report.immediate_actions = [
            "Start oral antibiotics per local CAP protocol",
            "Ensure adequate hydration (2–3 L/day unless contraindicated)",
            "Antipyretic for fever management",
        ]
        report.recommended_tests = [
            "FBC, CRP, blood cultures if febrile",
            "Repeat chest X-ray in 6 weeks to confirm resolution",
            "Pulse oximetry monitoring",
        ]
        report.medication_hints = [
            "Oral amoxicillin 500 mg TDS × 5–7 days (simple CAP)",
            "Add clarithromycin if atypical pathogen suspected",
            "⚠ Prescribing authority rests with the attending physician.",
        ]
        report.follow_up = "GP review in 48 hours. Return immediately if dyspnoea worsens or SpO₂ drops below 94%."
    else:
        report.immediate_actions = [
            "Monitor temperature, SpO₂, and respiratory rate daily",
            "Rest and adequate fluid intake",
            "Return if symptoms develop or worsen",
        ]
        report.recommended_tests = ["Chest X-ray if symptoms persist beyond 48 hours"]
        report.follow_up = "Routine GP review in 1 week."

    report.lifestyle_advice = [
        "Annual influenza vaccination",
        "Pneumococcal vaccination if eligible (age ≥65 or immunocompromised)",
        "Smoking cessation — significantly reduces CAP risk",
        "Avoid cold, damp environments during recovery",
    ]

    return report


# ── Private helpers ───────────────────────────────────────────────────────────

def _build_explanation(tier, score, rules, top_shap, feats) -> str:
    parts = []

    if tier == "HIGH":
        parts.append(
            f"This patient carries a HIGH cardiac risk (composite score {score}/100). "
            "The ensemble model detected a pattern strongly consistent with coronary artery disease."
        )
    elif tier == "MONITOR":
        parts.append(
            f"This patient carries a MODERATE cardiac risk (composite score {score}/100). "
            "Several indicators warrant clinical attention and further evaluation."
        )
    else:
        parts.append(
            f"Cardiac risk is currently LOW (composite score {score}/100). "
            "The model does not identify a high-risk pattern at this time."
        )

    # Triggered rules explanation
    if rules:
        rule_text = "; ".join(rules)
        parts.append(f"Triggered clinical rules: {rule_text}.")

    # Top positive SHAP contributors (in plain language)
    pos_shap = [s for s in top_shap if s.get("shap_value", 0) > 0][:3]
    if pos_shap:
        driver_names = [_friendly_feature_name(s["feature"]) for s in pos_shap]
        parts.append(
            f"The primary drivers of elevated risk identified by the SHAP explainer are: "
            f"{', '.join(driver_names)}."
        )

    # Specific feature value highlights
    highlights = _feature_value_highlights(feats)
    if highlights:
        parts.extend(highlights)

    return " ".join(parts)


def _friendly_feature_name(feat: str) -> str:
    """Convert raw feature name (possibly one-hot encoded) to readable text."""
    mapping = {
        "cp_4":       "asymptomatic chest pain (type 4)",
        "cp_3":       "non-anginal chest pain (type 3)",
        "cp_2":       "atypical angina (type 2)",
        "cp_1":       "typical angina (type 1)",
        "thal_7":     "reversible thalassemia defect",
        "thal_6":     "fixed thalassemia defect",
        "thal_3":     "normal thalassemia",
        "slope_3":    "downsloping ST segment",
        "slope_2":    "flat ST segment",
        "slope_1":    "upsloping ST segment",
        "restecg_2":  "LV hypertrophy on ECG",
        "restecg_1":  "ST-T wave abnormality on ECG",
        "thalach":    "maximum heart rate",
        "oldpeak":    "ST depression (oldpeak)",
        "exang":      "exercise-induced angina",
        "ca":         "number of calcified major vessels",
        "trestbps":   "resting blood pressure",
        "chol":       "serum cholesterol",
        "age":        "patient age",
        "sex":        "sex",
        "fbs":        "elevated fasting blood sugar",
    }
    for key, label in mapping.items():
        if key in feat:
            return label
    return feat.replace("_", " ")


def _feature_value_highlights(feats: dict) -> list[str]:
    highlights = []
    bp = feats.get("trestbps", 0)
    if bp > 140:
        highlights.append(f"Resting BP of {int(bp)} mmHg exceeds hypertension threshold (>140 mmHg).")
    chol = feats.get("chol", 0)
    if chol > 240:
        highlights.append(f"Cholesterol of {int(chol)} mg/dl is in the high-risk range (>240 mg/dl).")
    thalach = feats.get("thalach", 0)
    if thalach < 100:
        highlights.append(f"Maximum heart rate of {int(thalach)} bpm is critically low, suggesting chronotropic incompetence.")
    oldpeak = feats.get("oldpeak", 0)
    if oldpeak > 2:
        highlights.append(f"ST depression of {oldpeak} mm is clinically significant (>2.0 mm indicates ischaemia).")
    return highlights


def _apply_history(report: RecommendationReport, h, tier: str):
    """
    Augment an already-built RecommendationReport with patient history data.
    Inserts history-specific items at the front of each list so they are seen
    first, since they represent the highest-confidence personalisation signals.
    """
    evts = h.previous_events if h else []

    # ── Prior cardiac events → secondary prevention overrides ─────────────────
    if "mi" in evts:
        report.immediate_actions.insert(
            0, "⚠ Prior MI on record — apply secondary prevention protocol immediately"
        )
        report.medication_hints.insert(
            0, "Dual antiplatelet therapy (aspirin 75 mg + clopidogrel 75 mg) — secondary prevention mandatory"
        )
        report.medication_hints.insert(
            1, "High-intensity statin (atorvastatin 40–80 mg) — LDL target <1.4 mmol/L for secondary prevention"
        )
        report.recommended_tests.insert(
            0, "Echocardiogram — assess LVEF post-MI; target LVEF monitoring every 6 months"
        )
    elif any(e in evts for e in ("pci", "cabg")):
        report.medication_hints.insert(
            0, "Continue antiplatelet therapy (aspirin); dual antiplatelet if within 12 months of PCI/CABG"
        )
        report.recommended_tests.insert(
            0, "Functional stress test — assess graft/stent patency if symptoms recur"
        )
    elif "angina" in evts:
        report.medication_hints.insert(
            0, "Long-acting nitrate for angina prophylaxis; beta-blocker for rate control"
        )
    if "heart_failure" in evts:
        report.immediate_actions.insert(
            0, "⚠ Known heart failure — assess fluid status; check BNP / NT-proBNP"
        )
        report.recommended_tests.insert(0, "Chest X-ray — assess for pulmonary oedema")
    if "stroke" in evts or "arrhythmia" in evts:
        report.recommended_tests.append("12-lead ECG + 24-hour Holter — screen for AF (stroke risk)")
        report.medication_hints.append(
            "Anticoagulation review (NOAC vs warfarin) if AF confirmed — CHA₂DS₂-VASc score"
        )

    # ── Smoking ───────────────────────────────────────────────────────────────
    if h.smoking_status == "current":
        cig  = h.cigarettes_per_day or "?"
        yrs  = h.smoking_years or "?"
        note = f"Active smoker: {cig} cigarettes/day for {yrs} year(s)."
        report.risk_explanation += (
            f" {note} Smoking independently doubles CAD mortality risk and"
            " synergises with all other risk factors present."
        )
        report.immediate_actions.append(
            f"Smoking cessation counselling — URGENT. {cig} cig/day × {yrs} yrs"
            " increases CAD risk 2–4×; cessation reduces risk by 50% within 1 year."
        )
        report.recommended_tests.append(
            "Pulmonary function test (PFT) — screen for COPD which co-exists in >40% of heavy smokers"
        )
        if tier == "HIGH":
            report.medication_hints.append(
                "Varenicline (Champix) or NRT for smoking cessation — discuss with physician"
            )
    elif h.smoking_status == "former":
        report.risk_explanation += (
            f" Former smoker ({h.smoking_years or '?'} year history)."
            " Residual risk persists for up to 15 years after cessation."
        )

    # ── Family history ────────────────────────────────────────────────────────
    if h.family_history_cad:
        report.risk_explanation += (
            " Family history of CAD indicates genetic predisposition;"
            " risk is amplified 1.7–2.0× compared to the general population."
        )
        report.recommended_tests.append(
            "Familial hypercholesterolaemia (FH) genetic panel — Dutch Lipid Clinic criteria"
        )
        report.recommended_tests.append(
            "Lipoprotein(a) [Lp(a)] assay — elevated in ~20% of familial CAD cases"
        )

    # ── Diabetes ──────────────────────────────────────────────────────────────
    if h.diabetes_type in ("type1", "type2", "prediabetic"):
        dtype = h.diabetes_type.replace("type", "Type ")
        report.risk_explanation += (
            f" {dtype} diabetes present — diabetic patients carry 2–4× higher CAD mortality."
        )
        report.recommended_tests.append(
            "HbA1c + fasting glucose — target HbA1c <7% to reduce macrovascular events"
        )
        report.medication_hints.append(
            "SGLT-2 inhibitor (empagliflozin/dapagliflozin) — proven CV outcome benefit in diabetic CAD patients"
        )

    # ── Hypertension ─────────────────────────────────────────────────────────
    if h.hypertension_diagnosed:
        report.risk_explanation += " Diagnosed hypertension is a major independent risk factor for CAD and stroke."
        report.recommended_tests.append(
            "24-hour ambulatory BP monitoring (ABPM) — confirm target BP <130/80 mmHg"
        )
        report.medication_hints.append(
            "ACE inhibitor or ARB preferred in hypertensive CAD patients (renal + cardiac protective)"
        )

    # ── Alcohol ───────────────────────────────────────────────────────────────
    if h.alcohol_status == "heavy":
        units = h.alcohol_units_week or "?"
        report.risk_explanation += (
            f" Heavy alcohol use ({units} units/week) contributes to hypertension,"
            " cardiomyopathy, and arrhythmia risk."
        )
        report.recommended_tests.append(
            "Liver function tests (LFTs) + GGT — screen for alcoholic hepatopathy"
        )
        report.immediate_actions.append(
            f"Alcohol reduction counselling — {units} units/week is above safe limit (14 units/week max)"
        )

    # ── Obesity ───────────────────────────────────────────────────────────────
    if h.bmi and h.bmi >= 30:
        report.risk_explanation += (
            f" BMI {h.bmi:.1f} indicates obesity — each 5 kg/m² increase raises"
            " CAD risk by ~30%."
        )
        report.recommended_tests.append(
            "Sleep study (polysomnography) — obese patients have 40–50% prevalence of obstructive sleep apnoea"
        )

    # ── Free-text notes visibility note ──────────────────────────────────────
    if h.notes and h.notes.strip():
        report.risk_explanation += (
            " Additional clinical notes recorded by treating clinician — see Clinical Context panel."
        )


def _build_lifestyle(feats: dict, tier: str, history=None) -> list[str]:
    advice = []

    # History-driven (most specific — placed first)
    if history:
        if history.smoking_status == "current":
            advice.append(
                "🚭 Smoking cessation — single most impactful modifiable risk factor; "
                "reduces CAD risk by 50% within 1 year. Refer to cessation programme."
            )
        if history.alcohol_status == "heavy":
            advice.append(
                "🍷 Alcohol reduction to ≤14 units/week; alcohol raises BP and"
                " triggers arrhythmias."
            )
        if history.exercise_frequency in ("sedentary", "light"):
            advice.append(
                "🏃 Begin graded aerobic exercise programme: 30 min/day, 5 days/week"
                " (post-cardiology clearance required for HIGH-risk patients)."
            )
        if history.bmi and history.bmi >= 25:
            target = "18.5–24.9"
            advice.append(
                f"⚖ Weight management: current BMI {history.bmi:.1f}; "
                f"target BMI {target}. 10% weight loss reduces BP by ~5 mmHg."
            )

    # Feature-driven
    if feats.get("fbs", 0) == 1:
        advice.append(
            "🥗 Diabetic diet: low-glycaemic index foods, regular blood sugar monitoring,"
            " dietitian referral."
        )
    if feats.get("chol", 0) > 200:
        advice.append(
            "🐟 Cholesterol diet: Mediterranean diet (olive oil, oily fish, nuts);"
            " reduce saturated fat and processed food."
        )
    if feats.get("trestbps", 0) > 130:
        advice.append(
            "🧂 Blood pressure: restrict sodium <2 g/day, DASH diet, limit caffeine,"
            " daily home BP monitoring."
        )

    # Universal
    advice += [
        "😴 Sleep hygiene: 7–8 hours/night; untreated sleep apnoea worsens"
        " hypertension and arrhythmia risk.",
        "🧘 Stress management: mindfulness-based stress reduction (MBSR) shown to"
        " reduce BP by 3–5 mmHg.",
    ]
    return advice[:6]
