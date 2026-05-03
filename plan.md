## The One Sentence That Explains Everything

> "MediScan AI is a hospital web app where a lab staff member enters a patient's test results, and the system instantly tells the doctor: how likely is heart disease, is there pneumonia in the X-ray, how serious is it, and exactly why the AI thinks so."

That's it. Everything in the project exists to make that one sentence happen.

---

## The "Explain to a Newbie" Strategy — 5 Layers, Top to Bottom

Forget phases for a moment. Think of the project as 5 concentric layers, like an onion. Explain from the outside in:
Lab Staff fills form (13 vitals + X-ray)
        ↓
Flask receives it (backend/routes/predict.py)
        ↓
Preprocessor cleans and scales the numbers
        ↓
      TWO things happen in parallel:
  [Heart Model]              [Pneumonia Model]
  RF + XGB + MLP             ResNet-18 CNN
  → probability %            → NORMAL / PNEUMONIA
        ↓                           ↓
  SHAP + LIME explain it     Grad-CAM heatmap on X-ray
        ↓                           ↓
      Risk Scorer → 0–100 score → LOW / MONITOR / HIGH
                        ↓
        If HIGH → Email alert to Doctor
                        ↓
        Results saved to database
                        ↓
        Results page shown (gauge, charts, recommendations)
---

### Layer 1 — "What does it do?" (The Demo Layer)

Files: frontend/templates/, the browser

Start here. Show the screen. Don't mention code yet.

> "Three types of people use this app. A lab staff member logs in, picks a patient, fills in 13 blood test numbers and uploads a chest X-ray, and hits Submit. Within seconds, the doctor gets an email alert and sees a dashboard showing: 73% heart disease probability, HIGH risk, here's why. The patient logs in and sees their own health timeline over their visits."

One question you'll get: "Who are the three users?"

Answer: Lab Staff (enters data), Doctor (reviews AI results and gets alerts), Patient (views their own history).

---

### Layer 2 — "How does the data flow?" (The Journey of One Patient Visit)

Draw or describe this sequence. This is the spine of the whole project:

This one diagram explains 80% of the project. Everything else is just the detail of each arrow.

---

### Layer 3 — "What's the intelligence?" (The Two Disease Engines)

Now zoom into the two parallel boxes above:

Heart Disease (Tabular ML):

> "13 numbers go in — age, cholesterol, chest pain type, resting blood pressure, etc. Three machine learning models each vote: Random Forest, XGBoost, and a Neural Network. Their probability outputs are averaged (soft voting). The result is a single percentage: probability of heart disease."

> "SHAP then asks: which of the 13 numbers pushed this score up or down? LIME double-checks that on just this one patient. Both explanations appear as charts on the results page."

Pneumonia (Image Deep Learning):

> "A chest X-ray image goes in. It's resized to 224×224 pixels. ResNet-18 — a convolutional neural network pretrained on a million images — scans it for the textural patterns of pneumonia. It outputs NORMAL or PNEUMONIA. Grad-CAM then highlights exactly which region of the lung the model looked at, producing a heatmap overlay."

---

### Layer 4 — "How is it built?" (The Tech Stack in 3 groups)

Don't list all 20 libraries. Group them into 3:

|Group|What it does|Tools|
|---|---|---|
|The Brain|ML models + explainability|scikit-learn, XGBoost, PyTorch, SHAP, LIME, Grad-CAM|
|The Plumbing|Web server + database|Flask, SQLAlchemy, SQLite/PostgreSQL|
|The Face|What users see|HTML, CSS, Jinja2, Chart.js|

---

### Layer 5 — "How does it know what it knows?" (The Data)

> "The heart model was trained on the UCI Cleveland dataset — 303 real patients, collected at the Cleveland Clinic. It's the gold-standard public dataset for cardiac risk research, used in hundreds of papers. The pneumonia model was trained on 5,800 labelled chest X-rays from Kaggle. Both models are pre-trained and saved — at runtime the app just loads them and runs the prediction in milliseconds."


## The Exact Order to Say It In (Your Demo Script Structure)
1. Open the browser. Show the login page.
  → "Three roles. Let me log in as Lab Staff."
2. Show the patient list and add-patient form.
  → "Lab staff manages patients and assigns them to doctors."
3. Show the New Visit form (13 fields + X-ray upload).
  → "This is where the intelligence starts. These 13 fields
     come from the UCI Cleveland Heart Disease dataset."
4. Submit. Show the results page.
  → "In under 2 seconds: probability, risk tier, SHAP chart,
     LIME chart, Grad-CAM heatmap, recommendations, PDF report."
5. Show the doctor dashboard.
  → "Meanwhile, the doctor received an email alert and sees
     this notification here."
6. Show the patient portal.
  → "The patient sees their own risk trend over time."
7. NOW explain the code — only if asked.
  → Follow the 5-layer structure above.
  
The Golden Rule for Your Demo
Show the output first. Explain the code second.
Judges and professors are humans. They respond to seeing a dashboard light up red and an email land in an inbox. Once they're impressed by the result, they're curious about the how. If you start with requirements.txt, you lose them in 30 seconds.

---
## The 10 Stages (All 61 Files, Nothing Skipped)

### STAGE 0 — The One-Minute Pitch

No files. Pure concepts. This is what you say before you open a single screen.

| Concept                | What to cover                                                                                                                                                                                                                           |
| ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| What is a CDSS?        | A Clinical Decision Support System — software that assists doctors by analysing patient data and flagging risk. Not replacing the doctor. Augmenting them.                                                                              |
| The 3 users            | Lab Staff (enters data), Doctor (reviews AI output, receives alerts), Patient (views own history)                                                                                                                                       |
| The 2 disease pathways | Heart disease: 13 blood-test numbers → tabular ML. Pneumonia: chest X-ray image → deep learning CNN                                                                                                                                     |
| The black-box problem  | ML models are accurate but opaque. A doctor cannot act on "73% heart disease" with no explanation. That's why SHAP, LIME, and Grad-CAM were added — the "why" layer                                                                     |
| The one sentence       | "MediScan AI is a hospital web app where lab staff enter a patient's vitals, and the system tells the doctor how likely heart disease is, whether there's pneumonia in the X-ray, how serious it is, and exactly why the AI thinks so." |

---

### STAGE 1 — The Project Foundation

"Before a single model loads or a single page renders, these 3 files set the rules."

|#|File|What it is|
|---|---|---|
|1|requirements.txt|Shopping list of every Python library — the project won't start without these installed|
|2|.env.example|Template showing what secrets the app needs (never committed to GitHub)|
|3|.env|The actual secrets file — Gmail password, database URL, secret key|
|4|backend/config.py|Reads .env and organises every setting into a Config class that the whole app imports|

Files: 4 | Already covered: ✓

---

### STAGE 2 — The Database

"The memory of the entire system. Every patient, every visit, every prediction, every alert — stored here."

|#|File|What it is|
|---|---|---|
|5|backend/database/db.py|Creates the single db object — the shared phone line to the database|
|6|backend/database/models.py|All 9 tables as Python classes — no raw SQL ever written|

The 9 models inside models.py:

|Model|Role|
|---|---|
|User|Login for all 3 roles; bcrypt-hashed passwords|
|DoctorProfile|Clinical identity of each doctor (name, specialization, license)|
|Patient|Every registered patient; MRN, DOB, assigned doctor|
|Visit|One row per clinical encounter — enables the risk-over-time chart|
|ClinicalInput|The 13 raw vitals entered by lab staff|
|Prediction|Model output: probability, risk score, tier (LOW/MONITOR/HIGH)|
|Explanation|SHAP/LIME/Grad-CAM images + raw values, stored as base64|
|Notification|Every alert fired to a doctor; read/unread flag|
|PatientHistory|Lifestyle background (smoking, BMI, prior events) used by recommender|

Files: 2 | Already covered: ✓

---

### STAGE 3 — The Raw Data

"What the brain learned from. The UCI Cleveland dataset and the X-ray library. Before any code, this data had to exist."

|#|File|What it is|
|---|---|---|
|7|data/raw/heart/heart-disease.names|The official description of the 13 Cleveland features — what each one means clinically|
|8|data/raw/heart/processed.cleveland.data|The actual 303-patient dataset from the Cleveland Clinic|
|9|data/processed/heart/feature_names.json|The ordered list of 13 feature names the model expects|
|10|data/processed/heart/imputation_medians.json|Median values used to fill in missing data at runtime|
|11|data/processed/heart/class_weights.json|How much extra weight to give the minority class (disease=yes) during training|
|12|data/processed/heart/eval_metrics.json|The final test-set performance numbers: accuracy, AUC, F1, etc.|
|13|data/processed/heart/X_train.csv|Cleaned training features (used during training; not at runtime)|
|14|data/processed/heart/X_test.csv|Cleaned test features|
|15|data/processed/heart/y_train.csv|Training labels (0 = no disease, 1 = disease)|
|16|data/processed/heart/y_test.csv|Test labels|

Files: 10

---

### STAGE 4 — The Preprocessing Pipeline

"Raw data is dirty. This is where it gets cleaned, scaled, and made model-ready."

|#|File|What it is|
|---|---|---|
|17|preprocessing/clinical_preprocessor.py|Full pipeline for the 13 vitals: missing value imputation, encoding, StandardScaler normalisation|
|18|preprocessing/image_preprocessor.py|X-ray pipeline: open image with Pillow, resize to 224×224, normalise pixel values for ResNet|

Files: 2

---

### STAGE 5 — Training the Intelligence

"Building the two brains. This code runs once during development, produces saved model files, and is never run again at runtime."

|#|File|What it is|
|---|---|---|
|19|ml/heart/train_ensemble.py|Trains Random Forest + XGBoost + MLP, combines them into a Soft-Voting Ensemble, saves 4 .pkl files|
|20|ml/pneumonia/train_resnet.py|Fine-tunes pretrained ResNet-18 on 5,800 chest X-rays, adds Temperature Scaling for calibration, saves .pth file|
|21|saved_models/heart_rf.pkl|Saved Random Forest model|
|22|saved_models/heart_xgb.pkl|Saved XGBoost model|
|23|saved_models/heart_mlp.pkl|Saved Neural Network model|
|24|saved_models/heart_ensemble.pkl|The combined Soft-Voting Ensemble (what actually runs at prediction time)|
|25|ml/notebooks/01_heart_eda.ipynb|Exploratory Data Analysis — charts of the Cleveland dataset; class balance; feature distributions|
|26|ml/notebooks/02_heart_model.ipynb|Model building walkthrough — training, cross-validation, ROC curves, metrics|
|27|ml/notebooks/03_explainability.ipynb|SHAP and LIME demos — interactive charts showing how the explanations work|

Files: 9

---

### STAGE 6 — The "Why" Layer (Explainability)

"The most important differentiator. This is what turns a black-box percentage into a clinically trustworthy decision."

|#|File|What it is|
|---|---|---|
|28|explainability/shap_explainer.py|Runs SHAP on the heart ensemble — produces global importance ranking AND a per-patient waterfall chart|
|29|explainability/lime_explainer.py|Runs LIME on one patient — builds a local surrogate model and shows which features pushed the score|
|30|explainability/gradcam.py|Hooks into ResNet-18's last convolutional layer — produces a coloured heatmap overlaid on the X-ray|
|31|data/processed/heart/shap_global_importance.png|The bar chart of which vitals matter most across all patients|
|32|data/processed/heart/shap_patient_waterfall.png|Waterfall chart for one specific patient — shows each feature's push up or down|
|33|data/processed/heart/lime_patient_explanation.png|LIME's local feature weight chart for that same patient|

Files: 6

---

### STAGE 7 — Clinical Logic

"The brain has spoken. Now these three files decide what the result means and what to do about it."

|#|File|What it is|
|---|---|---|
|34|backend/utils/risk_scorer.py|Converts raw model probability + patient history into a 0–100 composite risk score → LOW / MONITOR / HIGH tier|
|35|backend/utils/email_alerts.py|Sends the HTML alert email to the doctor via Gmail SMTP when risk is HIGH or MONITOR|
|36|backend/utils/clinical_recommender.py|Generates personalised clinical recommendations based on risk tier + patient history + triggered rules|

Files: 3

---

### STAGE 8 — The Flask App Core

"The glue. This is where every piece gets wired together into a running web application."

|#|File|What it is|
|---|---|---|
|37|backend/app.py|The app factory — creates the Flask app, registers all extensions (Login, Mail, CORS, SQLAlchemy), registers all route blueprints|
|38|run.py|One-line entry point — python run.py starts the server|
|39|seed.py|Populates the database with demo users, patients, and sample visits for the demo|

Files: 3

---

### STAGE 9 — The Routes (Every URL in the System)

"Every URL the browser can visit is defined here. These files are the bridge between the frontend and all the logic behind it."

|#|File|What URLs it handles|
|---|---|---|
|40|backend/routes/auth.py|/login, /logout, /change-password|
|41|backend/routes/lab.py|Lab staff dashboard, patient list, add patient, doctor list, add doctor|
|42|backend/routes/doctor.py|Doctor dashboard, patient detail view, notifications inbox|
|43|backend/routes/portal.py|Patient-facing self-service timeline|
|44|backend/routes/predict.py|THE CORE FILE — receives the form, runs preprocessing, runs both models, runs SHAP/LIME/Grad-CAM, runs risk scorer, fires alert, saves everything to DB, returns results|
|45|backend/routes/patients.py|Results display page, statistics API for Chart.js|
|46|backend/routes/history.py|Lifestyle notes — view and edit patient history|
|47|backend/routes/report.py|HTML report preview + WeasyPrint PDF download|

Files: 8

---

### STAGE 10 — The Frontend (What the User Actually Sees)

"Everything the eye touches. Every screen, every form, every chart."

Layout & Shared Files (3)

|#|File|What it is|
|---|---|---|
|48|frontend/templates/base.html|The master HTML template — navbar, sidebar, Chart.js CDN, Jinja2 blocks every page extends|
|49|frontend/static/css/style.css|Global styles — colours, cards, gauges, badges, layout|
|50|frontend/static/css/login.css|Login page specific styles|
|51|frontend/static/js/dashboard.js|JavaScript — draws the risk trend line chart, gauge animation, live form validation|

Auth Pages (2)

|#|File|What it is|
|---|---|---|
|52|frontend/templates/login.html|Login form|
|53|frontend/templates/change_password.html|Change password form|

Lab Staff Pages (6)

|#|File|What it is|
|---|---|---|
|54|frontend/templates/lab/dashboard.html|Lab staff home — stats cards, recent patients|
|55|frontend/templates/lab/patients.html|Patient list table with search|
|56|frontend/templates/lab/patient_detail.html|One patient's full record — visits, predictions, history|
|57|frontend/templates/lab/add_patient.html|Add new patient form|
|58|frontend/templates/lab/doctors.html|List of all doctors in the system|
|59|frontend/templates/lab/add_doctor.html|Add new doctor form|

Doctor Pages (2)

|#|File|What it is|
|---|---|---|
|60|frontend/templates/doctor/dashboard.html|Doctor home — assigned patients, unread notification badge|
|61|frontend/templates/doctor/patient_detail.html|Patient record from doctor's perspective|

Patient Portal (1)

|#|File|What it is|
|---|---|---|
|62|frontend/templates/portal/timeline.html|Patient's self-service view — risk history timeline|

Core Visit Pages (5)

|#|File|What it is|
|---|---|---|
|63|frontend/templates/new_visit.html|The 13-field vitals form + X-ray upload — where the prediction journey begins|
|64|frontend/templates/visit_results.html|THE main results page — risk gauge, SHAP chart, LIME chart, Grad-CAM, recommendations, PDF button|
|65|frontend/templates/history.html|Lifestyle history form (smoking, BMI, prior events)|
|66|frontend/templates/patient_history.html|Read-only history view|
|67|frontend/templates/report.html|Printable/PDF report template|

Email Template (1)

|#|File|What it is|
|---|---|---|
|68|frontend/templates/email/alert_high_risk.html|The HTML email the doctor receives when a patient hits HIGH risk|

Files: 21

---

## Complete File Count

|Stage|Topic|Files|
|---|---|---|
|0|Big Picture Concepts|0|
|1|Project Foundation|4|
|2|Database|2 (+ 9 models inside)|
|3|Raw Data|10|
|4|Preprocessing|2|
|5|ML Training|9|
|6|Explainability|6|
|7|Clinical Logic|3|
|8|Flask App Core|3|
|9|Routes|8|
|10|Frontend|21|
|TOTAL||68 items|

(The difference from "61 files" in the original plan is that we're counting data artifacts, images, and CSVs separately — nothing is skipped.)

---

## The Rule for Every Stage

When we study each file I will give you:

1. The one-liner — what this file does in one sentence

2. The story position — where in the patient visit journey this file lives

3. Line-by-line plain English — no Python knowledge required

4. 3 likely examiner questions — with exact answers you can say out loud

5. The demo sentence — exactly what to say if this file comes up during your presentation

---