Part 1 — The Flowchart Prompt (Draw This First)
Use this prompt in any AI image generator (ChatGPT, Napkin.ai, etc.) or draw it by hand:
> Prompt:
> "Draw a top-to-bottom system flowchart for a Clinical Decision Support System called MediScan AI. Use boxes and arrows. Show these layers in order from top to bottom:
>
> 1. User Input Layer (top): Three boxes side by side — 'Lab Staff enters 13 patient vitals (age, cholesterol, chest pain type, etc.)' | 'Doctor reviews results' | 'Patient checks history'. An arrow from the first box goes down.
>
> 2. Web Layer: One box — 'Flask Web App (Python): handles login, forms, routing'. Arrow down.
>
> 3. Two parallel paths branching from Flask:
> - Left path: 'Heart Disease Prediction' → box: 'Preprocessing (normalize 13 features)' → box: 'ML Ensemble (Random Forest + XGBoost + MLP) → outputs probability %'
> - Right path: 'Pneumonia Detection' → box: 'Image Preprocessing (resize X-ray to 224×224)' → box: 'ResNet-18 CNN → NORMAL / PNEUMONIA'
>
> 4. Both paths meet at Explainability Layer: Three boxes — 'SHAP (why did this feature push the score?)' | 'LIME (local feature weights)' | 'Grad-CAM (heatmap on X-ray)'
>
> 5. Risk & Alert Layer: One box — 'Risk Scorer: 0–100 composite score → LOW / MONITOR / HIGH'. If HIGH → arrow to 'Email Alert sent to Doctor'.
>
> 6. Results & Storage Layer (bottom): 'Results shown on dashboard (gauge, charts, recommendations)' → 'Saved to PostgreSQL/SQLite Database' → 'PDF Report generated'
>
> Label each arrow with what is being passed (e.g., form data, image file, probability, SHAP values). Keep it clean and clinical-looking."
Part 2 — Tech Stack: What Is Used Where and Why
Here is every technology, exactly where it appears in the code, and the one-line reason it was chosen:
Technology	Where in the project	Why
Python 3	Everything	Primary language — best ML/data ecosystem
Flask	backend/app.py, all backend/routes/*.py	Lightweight web framework; easy REST API setup
Flask-Login	backend/app.py, backend/routes/auth.py	Handles session-based login / logout / role checks
Flask-Mail	backend/app.py, backend/utils/email_alerts.py	Sends HTML emails (high-risk alerts) via SMTP
Flask-CORS	backend/app.py	Allows frontend JS to call API endpoints
SQLAlchemy (ORM)	backend/database/db.py, backend/database/models.py	Maps Python classes to database tables; no raw SQL needed
SQLite (dev) / PostgreSQL (prod)	backend/config.py, mediscan_ai.db	SQLite for local dev (zero setup); Postgres for production
python-dotenv	backend/config.py, .env	Loads secret keys and credentials from .env file
scikit-learn	preprocessing/clinical_preprocessor.py, ml/heart/train_ensemble.py	StandardScaler, RandomForestClassifier, MLP, metrics
XGBoost	ml/heart/train_ensemble.py	Gradient-boosted trees; high accuracy on tabular data
Soft-Voting Ensemble	ml/heart/train_ensemble.py	Averages probabilities from RF + XGB + MLP → more robust
PyTorch	ml/pneumonia/train_resnet.py, explainability/gradcam.py	Deep learning framework; used for ResNet-18 image model
torchvision / ResNet-18	ml/pneumonia/train_resnet.py	Pretrained CNN fine-tuned on chest X-ray data
SHAP	explainability/shap_explainer.py	Explains why the ensemble gave a specific probability (global + per-patient)
LIME	explainability/lime_explainer.py	Local surrogate model — shows which features mattered for this one patient
Grad-CAM	explainability/gradcam.py	Hooks into ResNet's last conv layer to produce a heatmap over the X-ray
NumPy / Pandas	preprocessing/*.py, ml/heart/train_ensemble.py	Array math and dataframe operations
Pillow (PIL)	preprocessing/image_preprocessor.py	Opens and transforms JPEG/PNG X-ray images
joblib / pickle	ml/heart/train_ensemble.py	Serialises trained models to .pkl files
WeasyPrint	backend/routes/report.py	Converts HTML report template → PDF download
Chart.js (CDN)	frontend/templates/base.html, frontend/static/js/dashboard.js	Renders risk trend charts in the browser
Jinja2	All frontend/templates/*.html	Flask's built-in templating engine (fills HTML with Python data)
HTML / CSS / JS	frontend/	Standard browser stack; no React needed for this scope
Jupyter Notebooks	ml/notebooks/	Development exploration (EDA, model walkthrough, XAI demos) — not runtime
UCI Cleveland Dataset	data/raw/heart/processed.cleveland.data	Gold-standard public heart disease dataset (303 patients, 14 attributes)
Kaggle Chest X-Ray Dataset	data/raw/chest_xray/	5,800+ labelled X-rays (NORMAL vs PNEUMONIA)
How to explain this at the demo: Don't list all of these at once. Introduce the tech as you reach that layer in the study. For example, when you explain preprocessing, mention pandas + sklearn. When you explain the model, mention XGBoost + PyTorch. That way it flows naturally.

Part 3 - The Complete File Study Plan (Build Order)
This is the exact order we will study every file, mirroring how the project would have been built:
PHASE 0 — Big Picture (Before Any Code)
What we cover first, before opening a single file:
What is a CDSS (Clinical Decision Support System)?
The 4-layer architecture (Presentation → Application → Intelligence → Persistence)
The 3 user roles: Lab Staff, Doctor, Patient
The 2 disease pathways: Heart (tabular) vs Pneumonia (image)
The "black-box problem" and why XAI (SHAP/LIME/Grad-CAM) was added
PHASE 1 — Project Setup (The skeleton)
requirements.txt
.env.example → .env
backend/config.py
PHASE 2 — Database Layer (The schema)
backend/database/db.py
backend/database/models.py (all 9 ORM models, one by one)
PHASE 3 — Raw Data & Preprocessing (Feeding the models)
data/raw/heart/heart-disease.names (what the 13 features mean clinically)
data/raw/heart/processed.cleveland.data (actual UCI dataset)
preprocessing/clinical_preprocessor.py (full pipeline)
preprocessing/image_preprocessor.py (X-ray transforms)
data/processed/heart/feature_names.json
data/processed/heart/imputation_medians.json
data/processed/heart/class_weights.json
data/processed/heart/eval_metrics.json
data/processed/heart/X_train.csv / X_test.csv / y_train.csv / y_test.csv
PHASE 4 — ML Training (Building the intelligence)
ml/heart/train_ensemble.py (RF + XGB + MLP + SoftVoting)
ml/pneumonia/train_resnet.py (ResNet-18 fine-tuning + TemperatureScaling)
ml/notebooks/01_heart_eda.ipynb
ml/notebooks/02_heart_model.ipynb
ml/notebooks/03_explainability.ipynb
saved_models/heart_rf.pkl, heart_xgb.pkl, heart_mlp.pkl, heart_ensemble.pkl (what these files ARE, not their binary content)
PHASE 5 — Explainability (The "why" behind every prediction)
explainability/shap_explainer.py
explainability/lime_explainer.py
explainability/gradcam.py
data/processed/heart/shap_global_importance.png (what this chart shows)
data/processed/heart/shap_patient_waterfall.png
data/processed/heart/lime_patient_explanation.png
PHASE 6 — Backend Utilities (Clinical logic layer)
backend/utils/risk_scorer.py
backend/utils/email_alerts.py
backend/utils/clinical_recommender.py
PHASE 7 — Flask App Factory (Wiring everything together)
backend/app.py
PHASE 8 — Routes (Every URL endpoint, in logical order)
backend/routes/auth.py (login, logout, change password)
backend/routes/lab.py (lab staff dashboard, patient/doctor management)
backend/routes/doctor.py (doctor dashboard, patient detail, notifications)
backend/routes/portal.py (patient-facing timeline)
backend/routes/predict.py ← heaviest file; the core of the system
backend/routes/patients.py (results view + stats API)
backend/routes/history.py (lifestyle notes)
backend/routes/report.py (HTML preview + PDF download)
PHASE 9 — Frontend (What the user actually sees)
frontend/templates/base.html (master layout)
frontend/static/css/style.css
frontend/static/css/login.css
frontend/static/js/dashboard.js
frontend/templates/login.html
frontend/templates/change_password.html
frontend/templates/lab/dashboard.html
frontend/templates/lab/patients.html
frontend/templates/lab/patient_detail.html
frontend/templates/lab/add_patient.html
frontend/templates/lab/doctors.html
frontend/templates/lab/add_doctor.html
frontend/templates/doctor/dashboard.html
frontend/templates/doctor/patient_detail.html
frontend/templates/portal/timeline.html
frontend/templates/new_visit.html (the 13-field form + X-ray upload)
frontend/templates/visit_results.html (gauges, SHAP, LIME, Grad-CAM, recommendations)
frontend/templates/history.html
frontend/templates/patient_history.html
frontend/templates/report.html
frontend/templates/email/alert_high_risk.html
PHASE 10 — Entry Points & Demo Seeding (Running the app)
run.py
seed.py
Total: 61 files, 10 phases.
How We'll Proceed
Whenever you're ready, just say "start Phase 1" (or any phase number) and I will open every file in that phase, read it line by line, and explain it to you in plain English — what it does, why it exists, what questions the audience might ask, and what the right answer is.
We go one phase at a time. You do not need to know Python deeply. I will translate everything into clear, confident language you can say during your demo.