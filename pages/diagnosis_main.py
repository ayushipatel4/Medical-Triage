import json
import os
import sqlite3
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
from geopy.distance import geodesic
from geopy.geocoders import Nominatim

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="At-Home Triage System",
    page_icon="🏥",
    layout="wide"
)

DATA_PATH = "disease_symptom_medication_dataset_compressed.csv"
MODEL_BUNDLE_PATH = "triage_model_bundle.joblib"
DB_PATH = "patient_records.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS patient_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            full_name TEXT,
            age INTEGER,
            gender TEXT,
            blood_group TEXT,
            height_cm REAL,
            weight_kg REAL,
            bmi REAL,
            location_query TEXT,
            matched_location TEXT,
            medical_history TEXT,
            selected_symptoms TEXT,
            primary_disease TEXT,
            confidence REAL,
            severity_score REAL,
            action_timeline TEXT,
            top_3_predictions TEXT,
            medications TEXT,
            emergency_flag TEXT,
            risk_level TEXT,
            risk_notes TEXT,
            ai_interpretation TEXT,
            nearby_pharmacies TEXT,
            nearby_hospitals TEXT,
            doctor_name TEXT,
            doctor_specialty TEXT,
            doctor_phone TEXT,
            doctor_email TEXT,
            doctor_address TEXT,
            doctor_hours TEXT,
            doctor_mode TEXT,
            consultation_requested INTEGER DEFAULT 0
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS vitals_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT,
            logged_at TEXT,
            systolic_bp INTEGER,
            diastolic_bp INTEGER,
            pulse INTEGER,
            temperature_f REAL,
            oxygen_sat REAL,
            blood_glucose REAL,
            notes TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS symptom_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT,
            logged_at TEXT,
            symptoms TEXT,
            severity INTEGER,
            notes TEXT
        )
    """)

    existing_cols = pd.read_sql_query("PRAGMA table_info(patient_records)", conn)["name"].tolist()
    add_if_missing = {
        "height_cm": "ALTER TABLE patient_records ADD COLUMN height_cm REAL",
        "weight_kg": "ALTER TABLE patient_records ADD COLUMN weight_kg REAL",
        "bmi": "ALTER TABLE patient_records ADD COLUMN bmi REAL",
        "location_query": "ALTER TABLE patient_records ADD COLUMN location_query TEXT",
        "matched_location": "ALTER TABLE patient_records ADD COLUMN matched_location TEXT",
        "severity_score": "ALTER TABLE patient_records ADD COLUMN severity_score REAL",
        "action_timeline": "ALTER TABLE patient_records ADD COLUMN action_timeline TEXT",
        "risk_level": "ALTER TABLE patient_records ADD COLUMN risk_level TEXT",
        "risk_notes": "ALTER TABLE patient_records ADD COLUMN risk_notes TEXT",
        "ai_interpretation": "ALTER TABLE patient_records ADD COLUMN ai_interpretation TEXT",
        "nearby_pharmacies": "ALTER TABLE patient_records ADD COLUMN nearby_pharmacies TEXT",
        "nearby_hospitals": "ALTER TABLE patient_records ADD COLUMN nearby_hospitals TEXT",
    }

    for col, sql in add_if_missing.items():
        if col not in existing_cols:
            cur.execute(sql)

    conn.commit()
    conn.close()


def serialize_value(value):
    if isinstance(value, (list, dict, tuple)):
        return json.dumps(value)
    return value


def save_patient_record(record):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cols = list(record.keys())
    placeholders = ",".join(["?"] * len(cols))
    sql = f"INSERT INTO patient_records ({','.join(cols)}) VALUES ({placeholders})"
    values = [serialize_value(record[c]) for c in cols]

    cur.execute(sql, values)
    record_id = cur.lastrowid

    conn.commit()
    conn.close()
    return record_id


def update_consultation_request(record_id):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("UPDATE patient_records SET consultation_requested = 1 WHERE id = ?", (record_id,))
    conn.commit()
    conn.close()


def load_patient_records(limit=100):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        f"SELECT * FROM patient_records ORDER BY id DESC LIMIT {limit}",
        conn
    )
    conn.close()
    return df


def save_vitals(patient_name, sys_bp, dia_bp, pulse, temp, o2, glucose, notes):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO vitals_log (
            patient_name, logged_at, systolic_bp, diastolic_bp,
            pulse, temperature_f, oxygen_sat, blood_glucose, notes
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        patient_name,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        sys_bp, dia_bp, pulse, temp, o2, glucose, notes,
    ))

    conn.commit()
    conn.close()


def load_vitals(patient_name):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM vitals_log WHERE patient_name=? ORDER BY logged_at DESC LIMIT 30",
        conn,
        params=(patient_name,)
    )
    conn.close()
    return df


def save_symptom_log(patient_name, symptoms, severity, notes):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO symptom_log (patient_name, logged_at, symptoms, severity, notes)
        VALUES (?, ?, ?, ?, ?)
    """, (
        patient_name,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        json.dumps(symptoms), severity, notes,
    ))

    conn.commit()
    conn.close()


def load_symptom_log(patient_name):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM symptom_log WHERE patient_name=? ORDER BY logged_at DESC LIMIT 30",
        conn,
        params=(patient_name,)
    )
    conn.close()
    return df


init_db()

def top_k_accuracy_from_proba(classes, probs, y_true, k=3):
    top_idx = np.argsort(probs, axis=1)[:, -k:]
    top_labels = classes[top_idx]
    y_true = np.array(y_true)
    return np.mean([yt in row for yt, row in zip(y_true, top_labels)])


def evaluate_models_cv(X, y, models, random_state=42):
    min_class_count = y.value_counts().min()
    n_splits = min(5, min_class_count)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results = []

    for model_name, model in models.items():
        fold_acc, fold_f1, fold_top3 = [], [], []

        for train_idx, val_idx in skf.split(X, y):
            X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
            y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[val_idx]

            m = clone(model)
            m.fit(X_train_fold, y_train_fold)

            preds = m.predict(X_val_fold)
            probs = m.predict_proba(X_val_fold)

            fold_acc.append(accuracy_score(y_val_fold, preds))
            fold_f1.append(f1_score(y_val_fold, preds, average="macro"))
            fold_top3.append(top_k_accuracy_from_proba(m.classes_, probs, y_val_fold, k=3))

        results.append({
            "model": model_name,
            "cv_accuracy_mean": np.mean(fold_acc),
            "cv_accuracy_std": np.std(fold_acc),
            "cv_macro_f1_mean": np.mean(fold_f1),
            "cv_macro_f1_std": np.std(fold_f1),
            "cv_top3_mean": np.mean(fold_top3),
            "cv_top3_std": np.std(fold_top3),
            "n_splits_used": n_splits,
        })

    return pd.DataFrame(results).sort_values(
        by=["cv_macro_f1_mean", "cv_top3_mean", "cv_accuracy_mean"],
        ascending=False
    )


def train_and_save_bundle():
    if not os.path.exists(DATA_PATH):
        st.error(f"Dataset file not found: {DATA_PATH}")
        st.stop()

    df = pd.read_csv(DATA_PATH, low_memory=False)

    if "Disease" in df.columns and "disease" not in df.columns:
        df = df.rename(columns={"Disease": "disease"})

    if "disease" not in df.columns:
        st.error("The dataset must contain a 'disease' column.")
        st.stop()

    text_cols = [c for c in ["disease", "Medications", "Emergency", "Doctor_Consult"] if c in df.columns]

    candidate_X = df.drop(columns=text_cols, errors="ignore")
    candidate_X = candidate_X.apply(pd.to_numeric, errors="coerce")
    candidate_X = candidate_X.dropna(axis=1, how="all")

    X = candidate_X.fillna(0).astype(np.float32)
    y = df["disease"].astype(str).str.strip()

    medications_map = (
        df[["disease", "Medications"]]
        .drop_duplicates(subset=["disease"])
        .set_index("disease")["Medications"]
        .to_dict()
        if "Medications" in df.columns else {}
    )

    emergency_map = (
        df[["disease", "Emergency"]]
        .drop_duplicates(subset=["disease"])
        .set_index("disease")["Emergency"]
        .to_dict()
        if "Emergency" in df.columns else {}
    )

    disease_symptom_profile = X.groupby(y).mean()

    class_counts = y.value_counts()
    valid_classes = class_counts[class_counts >= 5].index

    X_filtered = X[y.isin(valid_classes)].copy()
    y_filtered = y[y.isin(valid_classes)].copy()

   
    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced_subsample",
            min_samples_leaf=2
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=400,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced_subsample",
            min_samples_leaf=2
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42
        ),
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                solver="lbfgs",
                multi_class="auto"
            ))
        ])
    }

    comparison = evaluate_models_cv(X_filtered, y_filtered, models)
    best_model_name = comparison.iloc[0]["model"]
    best_base_model = models[best_model_name]

    X_train, X_test, y_train, y_test = train_test_split(
        X_filtered, y_filtered,
        test_size=0.20, random_state=42, stratify=y_filtered
    )

    best_base_model.fit(X_train, y_train)

    calibrated_model = CalibratedClassifierCV(best_base_model, method="sigmoid", cv=3)
    calibrated_model.fit(X_train, y_train)

    test_preds = calibrated_model.predict(X_test)
    test_probs = calibrated_model.predict_proba(X_test)

    bundle = {
        "model_name": best_model_name,
        "model": calibrated_model,
        "symptom_cols": X_filtered.columns.tolist(),
        "medications_map": medications_map,
        "emergency_map": emergency_map,
        "disease_symptom_profile": disease_symptom_profile,
        "cv_results": comparison,
        "holdout_metrics": {
            "accuracy": float(accuracy_score(y_test, test_preds)),
            "macro_f1": float(f1_score(y_test, test_preds, average="macro")),
            "top3_accuracy": float(top_k_accuracy_from_proba(
                calibrated_model.classes_, test_probs, y_test, k=3
            )),
        }
    }

    joblib.dump(bundle, MODEL_BUNDLE_PATH)
    return bundle


@st.cache_resource
def load_or_create_bundle():
    if os.path.exists(MODEL_BUNDLE_PATH):
        return joblib.load(MODEL_BUNDLE_PATH)
    return train_and_save_bundle()


bundle = load_or_create_bundle()

model = bundle["model"]
symptom_cols = bundle["symptom_cols"]
medications_map = bundle.get("medications_map", {})
emergency_map = bundle.get("emergency_map", {})
disease_symptom_profile = bundle.get("disease_symptom_profile", None)
model_name = bundle.get("model_name", "Unknown Model")
holdout_metrics = bundle.get("holdout_metrics", {})
cv_results = bundle.get("cv_results", pd.DataFrame())

def miles_to_meters(miles):
    return int(float(miles) * 1609.34)


def predict_top_diseases(selected_symptoms):
    input_vector = np.zeros(len(symptom_cols), dtype=np.float32)
    index_map = {feature: idx for idx, feature in enumerate(symptom_cols)}

    for symptom in selected_symptoms:
        if symptom in index_map:
            input_vector[index_map[symptom]] = 1.0

    probs = model.predict_proba(input_vector.reshape(1, -1))[0]
    classes = model.classes_

    top_idx = np.argsort(probs)[::-1][:3]
    return [(classes[i], float(probs[i])) for i in top_idx]


def get_medications(disease_name):
    value = medications_map.get(disease_name, "Consult a physician")
    if isinstance(value, str):
        meds = [m.strip() for m in value.split(",") if m.strip()]
        return meds if meds else ["Consult a physician"]
    return ["Consult a physician"]


def get_emergency_flag(disease_name):
    return str(emergency_map.get(disease_name, "Unknown"))


def calculate_bmi(height_cm, weight_kg):
    if height_cm is None or height_cm <= 0:
        return None
    return round(weight_kg / ((height_cm / 100) ** 2), 2)


def get_risk_notes(age, gender, bmi, medical_history, selected_symptoms, predicted_disease):
    notes = []
    urgency_boost = 0

    history_text = str(medical_history).lower()
    symptoms_text = " ".join(selected_symptoms).lower()
    disease_text = str(predicted_disease).lower()

    if age >= 60:
        notes.append("Patient age (60+) increases baseline clinical risk.")
        urgency_boost += 1

    if bmi is not None:
        if bmi < 18.5:
            notes.append("Underweight BMI may affect recovery and immune response.")
        elif 25 <= bmi < 30:
            notes.append("Overweight BMI noted — relevant for cardiovascular and metabolic risk.")
        elif bmi >= 30:
            notes.append("Obese BMI range — elevated risk for cardiac and respiratory complications.")
            urgency_boost += 1

    if any(term in history_text for term in ["diabetes", "hypertension", "heart", "asthma"]):
        notes.append("Existing comorbidities (diabetes, hypertension, cardiac, or asthma history) warrant closer monitoring.")
        urgency_boost += 1

    if "chest" in symptoms_text or "shortness" in symptoms_text or "breathing" in symptoms_text:
        notes.append("Chest or respiratory symptoms present — these require prompt clinical evaluation.")
        urgency_boost += 1

    if gender.lower() == "female" and any(term in symptoms_text for term in ["dizziness", "fatigue"]):
        notes.append("Dizziness or fatigue in female patients may require broader hormonal and cardiovascular evaluation.")

    if any(term in disease_text for term in ["heart", "cardiac", "hypertension"]):
        notes.append("Predicted condition is cardiovascular in nature — timely physician review is important.")
        urgency_boost += 1

    return notes, urgency_boost


def adjust_recommendation(emergency_flag, urgency_boost):
    if str(emergency_flag).strip().lower() == "yes" or urgency_boost >= 2:
        return "high"
    elif urgency_boost == 1:
        return "medium"
    return "low"


def get_severity_score(confidence, urgency_boost):
    return round(min(1.0, float(confidence) + (0.1 * urgency_boost)), 2)


def get_action_timeline(risk_level, confidence):
    if confidence < 0.60:
        return "Prediction confidence is below 60%. Professional medical evaluation is strongly recommended before acting on this result."
    if risk_level == "high":
        return "Seek medical attention as soon as possible — ideally within 1 to 2 hours."
    if risk_level == "medium":
        return "Consult a doctor within 24 hours and monitor symptoms closely in the meantime."
    return "Monitor symptoms at home for 24 to 72 hours. Seek care if symptoms worsen or new symptoms develop."


def explain_prediction(predicted_disease, selected_symptoms, disease_profile_df, max_items=5):
    if disease_profile_df is None or predicted_disease not in disease_profile_df.index:
        return []

    symptom_scores = disease_profile_df.loc[predicted_disease]
    matched = [
        (symptom, float(symptom_scores[symptom]))
        for symptom in selected_symptoms
        if symptom in symptom_scores.index
    ]

    return sorted(matched, key=lambda x: x[1], reverse=True)[:max_items]


def generate_symptom_interpreter(record):
    disease = record.get("primary_disease", "the predicted condition")
    confidence = record.get("confidence", 0) * 100
    risk_level = record.get("risk_level", "unknown").upper()
    symptoms = record.get("selected_symptoms", [])
    meds = record.get("medications", [])
    bmi = record.get("bmi", None)
    age = record.get("age", "N/A")
    gender = record.get("gender", "N/A")
    history = record.get("medical_history", "Not provided")
    action = record.get("action_timeline", "Consult a healthcare professional.")
    risk_notes = record.get("risk_notes", [])
    top3 = record.get("top_3_predictions", [])

    bmi_display = f"{bmi}" if bmi is not None else "Not recorded"
    symptoms_display = ", ".join(symptoms) if symptoms else "None selected"

    top3_text = ""
    for i, (d, p) in enumerate(top3, 1):
        top3_text += f"  {i}. {d} ({p*100:.1f}% confidence)\n"

    meds_text = "\n".join([f"  • {m}" for m in meds]) if meds else "  • Consult a physician for specific medication guidance"

    risk_notes_text = ""
    if risk_notes:
        for note in risk_notes:
            risk_notes_text += f"  • {note}\n"
    else:
        risk_notes_text = "  • No additional risk factors identified from the provided information.\n"

    risk_color_label = {"HIGH": "⚠ HIGH", "MEDIUM": "⚡ MODERATE", "LOW": "✓ LOW"}.get(risk_level, risk_level)

    explanation = f"""╔══════════════════════════════════════════════════════════════╗
  CLINICAL SYMPTOM INTERPRETATION REPORT
  Generated: {datetime.now().strftime("%B %d, %Y at %I:%M %p")}
╚══════════════════════════════════════════════════════════════╝

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SECTION 1 — ASSESSMENT SUMMARY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Primary Predicted Condition : {disease}
  Model Confidence            : {confidence:.1f}%
  Overall Risk Classification : {risk_color_label}
  Recommended Action          : {action}

  Differential Diagnoses (Top 3):
{top3_text}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SECTION 2 — PATIENT PROFILE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Age           : {age}
  Gender        : {gender}
  BMI           : {bmi_display}
  Medical Hx    : {history}
  Symptoms      : {symptoms_display}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SECTION 3 — RISK FACTOR ANALYSIS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{risk_notes_text}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SECTION 4 — MEDICATION REFERENCE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Dataset-based medication suggestions for {disease}:
{meds_text}

  ⚠ These suggestions are for reference only. All medications
    must be confirmed by a licensed physician or pharmacist
    before use, especially if the patient has existing
    conditions or takes other medications.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SECTION 5 — HOME CARE GUIDANCE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  • Rest adequately and avoid strenuous physical activity
    while symptoms are active.
  • Maintain adequate hydration unless medically contraindicated.
  • Do not self-medicate beyond standard OTC guidance.
  • Monitor symptom progression and document any new developments.
  • Avoid alcohol and smoking during recovery.

  Seek Emergency Care Immediately If:
  • Severe chest pain or pressure
  • Difficulty breathing or shortness of breath at rest
  • Sudden confusion, slurred speech, or loss of consciousness
  • Severe allergic reaction (throat swelling, rash, anaphylaxis)
  • Oxygen saturation below 90%

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SECTION 6 — DIETARY & LIFESTYLE NOTES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  • Consume light, balanced meals if appetite is reduced.
  • Prioritize sleep — aim for 7–9 hours per night during recovery.
  • Avoid processed or high-sodium foods if blood pressure is a concern.
  • If BMI is elevated, gradual lifestyle changes can reduce long-term
    risk for the predicted condition category.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 SECTION 7 — QUESTIONS FOR YOUR PHYSICIAN
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  • What diagnostic tests are needed to confirm or rule out {disease}?
  • Are the listed medications appropriate given my current health profile?
  • Are there any contraindications based on my existing conditions?
  • What warning signs should prompt me to seek urgent care?
  • What is the expected recovery timeline if this diagnosis is confirmed?

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 DISCLAIMER
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  This report is generated by a machine learning prototype system
  developed for educational and decision-support purposes only.
  It does not constitute a clinical diagnosis and must not replace
  a licensed healthcare provider, physical examination, laboratory
  testing, imaging, or emergency medical care.
"""
    return explanation.strip()


def generate_health_summary_report(record):
    return f"""
Patient Health Summary Report
Generated At: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

─────────────────────────────────────────
PATIENT INFORMATION
─────────────────────────────────────────
Name         : {record.get("full_name", "N/A")}
Age          : {record.get("age", "N/A")}
Gender       : {record.get("gender", "N/A")}
Blood Group  : {record.get("blood_group", "N/A")}
Height       : {record.get("height_cm", "N/A")} cm
Weight       : {record.get("weight_kg", "N/A")} kg
BMI          : {record.get("bmi", "N/A")}
Location     : {record.get("location_query", "N/A")}

─────────────────────────────────────────
CLINICAL PRESENTATION
─────────────────────────────────────────
Symptoms     : {", ".join(record.get("selected_symptoms", []))}
Medical Hx   : {record.get("medical_history", "N/A")}

─────────────────────────────────────────
AI ASSESSMENT
─────────────────────────────────────────
Predicted Condition : {record.get("primary_disease", "N/A")}
Confidence          : {record.get("confidence", 0) * 100:.2f}%
Risk Level          : {record.get("risk_level", "N/A").upper()}
Severity Score      : {record.get("severity_score", "N/A")}
Emergency Flag      : {record.get("emergency_flag", "N/A")}

─────────────────────────────────────────
RECOMMENDED MEDICATIONS
─────────────────────────────────────────
{chr(10).join(["• " + med for med in record.get("medications", [])])}

─────────────────────────────────────────
ACTION TIMELINE
─────────────────────────────────────────
{record.get("action_timeline", "N/A")}

─────────────────────────────────────────
FULL SYMPTOM INTERPRETATION
─────────────────────────────────────────
{record.get("ai_interpretation", "N/A")}

─────────────────────────────────────────
DISCLAIMER
─────────────────────────────────────────
This report is generated by a prototype decision-support system for
educational purposes only. It does not replace professional clinical
evaluation, diagnosis, or emergency care.
""".strip()


def interpret_vitals(sys_bp, dia_bp, pulse, temp, o2, glucose):
    flags = []

    if sys_bp and dia_bp:
        if sys_bp >= 180 or dia_bp >= 120:
            flags.append(("high", "Hypertensive crisis range — seek immediate care."))
        elif sys_bp >= 140 or dia_bp >= 90:
            flags.append(("medium", "Elevated blood pressure — monitor closely."))
        elif sys_bp < 90 or dia_bp < 60:
            flags.append(("medium", "Low blood pressure — may require attention."))
        else:
            flags.append(("low", "Blood pressure is within normal range."))

    if pulse:
        if pulse > 100:
            flags.append(("medium", "Elevated heart rate (tachycardia)."))
        elif pulse < 60:
            flags.append(("medium", "Low heart rate (bradycardia)."))
        else:
            flags.append(("low", "Heart rate is within normal range."))

    if temp:
        if temp >= 103:
            flags.append(("high", "High fever — seek medical attention promptly."))
        elif temp >= 100.4:
            flags.append(("medium", "Fever detected — rest and monitor closely."))
        elif temp < 96:
            flags.append(("medium", "Low body temperature — monitor carefully."))
        else:
            flags.append(("low", "Body temperature is normal."))

    if o2:
        if o2 < 90:
            flags.append(("high", "Critical oxygen saturation — emergency attention required."))
        elif o2 < 95:
            flags.append(("medium", "Low oxygen saturation — monitor closely."))
        else:
            flags.append(("low", "Oxygen saturation is within normal range."))

    if glucose:
        if glucose > 300:
            flags.append(("high", "Very high blood glucose — urgent attention may be needed."))
        elif glucose > 180:
            flags.append(("medium", "Elevated blood glucose — consult a doctor."))
        elif glucose < 70:
            flags.append(("medium", "Low blood glucose — risk of hypoglycemia."))
        else:
            flags.append(("low", "Blood glucose is within normal range."))

    return flags


def geocode_location(location_query):
    if not location_query or not str(location_query).strip():
        return None

    geolocator = Nominatim(user_agent="triage_app_v2_geocoder")
    time.sleep(1.2)

    try:
        location = geolocator.geocode(location_query, timeout=15, addressdetails=True)
        if location:
            return {
                "display_name": location.address,
                "lat": float(location.latitude),
                "lon": float(location.longitude),
            }
    except Exception as e:
        st.warning(f"Geocoding error: {str(e)}")

    return None


def query_overpass_for_amenities(lat, lon, amenity_values, radius_m=5000, limit=5):
    """
    Reliable nearby facility lookup using Overpass API.

    This version fixes the 406 Not Acceptable issue by:
    1. Sending a clean Overpass query.
    2. Using a real User-Agent and Accept header.
    3. Trying multiple Overpass endpoints.
    4. Falling back from GET to POST if one method is rejected.
    5. Returning an empty list instead of breaking the Streamlit app.
    """
    if not amenity_values:
        return []

    try:
        lat = float(lat)
        lon = float(lon)
        radius_m = int(radius_m)
    except Exception:
        return []

    # Keep only safe amenity text values.
    clean_amenities = []
    for value in amenity_values:
        value = str(value).strip().lower()
        if value and value.replace("_", "").isalnum():
            clean_amenities.append(value)

    if not clean_amenities:
        return []

    amenity_pattern = "|".join(clean_amenities)

    
    overpass_query_1 = f"""
[out:json][timeout:25];
(
  node["amenity"~"^({amenity_pattern})$"](around:{radius_m},{lat},{lon});
  way["amenity"~"^({amenity_pattern})$"](around:{radius_m},{lat},{lon});
  relation["amenity"~"^({amenity_pattern})$"](around:{radius_m},{lat},{lon});
);
out center tags qt;
""".strip()

   
    union_parts = []
    for amenity in clean_amenities:
        union_parts.append(f'node["amenity"="{amenity}"](around:{radius_m},{lat},{lon});')
        union_parts.append(f'way["amenity"="{amenity}"](around:{radius_m},{lat},{lon});')
        union_parts.append(f'relation["amenity"="{amenity}"](around:{radius_m},{lat},{lon});')

    overpass_query_2 = f"""
[out:json][timeout:25];
(
  {' '.join(union_parts)}
);
out center tags qt;
""".strip()

    endpoints = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
        "https://overpass.openstreetmap.ru/api/interpreter",
    ]

    headers = {
        "User-Agent": "AtHomeTriageSystem/1.0 (educational Streamlit app)",
        "Accept": "application/json",
    }

    elements = []
    last_error = None

    for query in [overpass_query_1, overpass_query_2]:
        for endpoint in endpoints:
            
            try:
                response = requests.get(
                    endpoint,
                    params={"data": query},
                    headers=headers,
                    timeout=35
                )

                if response.status_code == 200:
                    elements = response.json().get("elements", [])
                    last_error = None
                    break

                last_error = f"{response.status_code} {response.reason}"

            except Exception as e:
                last_error = str(e)

            
            try:
                response = requests.post(
                    endpoint,
                    data=query.encode("utf-8"),
                    headers={
                        **headers,
                        "Content-Type": "text/plain; charset=utf-8",
                    },
                    timeout=35
                )

                if response.status_code == 200:
                    elements = response.json().get("elements", [])
                    last_error = None
                    break

                last_error = f"{response.status_code} {response.reason}"

            except Exception as e:
                last_error = str(e)

        if elements or last_error is None:
            break

    if not elements:
        if last_error:
            st.warning(
                "Nearby facility lookup is temporarily unavailable from OpenStreetMap/Overpass. "
                f"Last response: {last_error}"
            )
        return []

    origin = (lat, lon)
    results = []

    for el in elements:
        tags = el.get("tags", {})
        amenity = tags.get("amenity", "facility")

        name = str(tags.get("name", "")).strip()
        if not name:
            name = f"Unnamed {amenity.title()}"

        if "lat" in el and "lon" in el:
            dest = (float(el["lat"]), float(el["lon"]))
        elif "center" in el:
            dest = (float(el["center"]["lat"]), float(el["center"]["lon"]))
        else:
            continue

        address_parts = [
            tags.get("addr:housenumber", ""),
            tags.get("addr:street", ""),
            tags.get("addr:city", ""),
            tags.get("addr:state", ""),
            tags.get("addr:postcode", ""),
        ]
        address = " ".join(str(p).strip() for p in address_parts if str(p).strip())

        try:
            distance_miles = round(geodesic(origin, dest).miles, 2)
        except Exception:
            continue

        results.append({
            "name": name,
            "address": address or "Address not available",
            "distance_miles": distance_miles,
            "amenity": amenity,
            "phone": tags.get("phone", tags.get("contact:phone", "")),
            "website": tags.get("website", tags.get("contact:website", "")),
        })

    seen = set()
    deduped = []

    for item in sorted(results, key=lambda x: x["distance_miles"]):
        key = (
            item["name"].lower().strip(),
            item["address"].lower().strip(),
            str(item["amenity"]).lower().strip()
        )
        if key not in seen:
            seen.add(key)
            deduped.append(item)

    return deduped[:limit]


def get_nearby_resources(location_query, radius_miles=5):
    geo = geocode_location(location_query)

    if geo is None:
        return {
            "matched_location": None,
            "pharmacies": [],
            "hospitals": [],
            "error": "Location could not be geocoded. Try a more specific city, ZIP code, or full address."
        }

    lat = geo["lat"]
    lon = geo["lon"]
    radius_m = miles_to_meters(radius_miles)

    
    pharmacies = query_overpass_for_amenities(lat, lon, ["pharmacy"], radius_m=radius_m, limit=5)
    if not pharmacies and radius_miles < 15:
        pharmacies = query_overpass_for_amenities(lat, lon, ["pharmacy"], radius_m=miles_to_meters(15), limit=5)

    
    hospitals = query_overpass_for_amenities(lat, lon, ["hospital", "clinic"], radius_m=radius_m, limit=5)
    if not hospitals and radius_miles < 15:
        hospitals = query_overpass_for_amenities(
            lat, lon, ["hospital", "clinic", "doctors"],
            radius_m=miles_to_meters(15), limit=5
        )

    return {
        "matched_location": geo["display_name"],
        "pharmacies": pharmacies,
        "hospitals": hospitals,
        "error": None
    }


def get_demo_doctor_info(predicted_disease, emergency_status):
    if str(emergency_status).strip().lower() == "yes":
        return {
            "name": "Dr. Michael Carter",
            "specialty": "Emergency Medicine Specialist",
            "phone": "(410) 555-0182",
            "email": "emergency.consult@healthbridge-demo.com",
            "address": "HealthBridge Urgent Care, Baltimore, MD",
            "hours": "24/7 Emergency Consultation",
            "mode": "Phone and emergency walk-in",
        }

    disease_text = str(predicted_disease).lower()

    if any(word in disease_text for word in ["skin", "fungal", "allergy", "rash", "acne", "psoriasis"]):
        return {
            "name": "Dr. Sophia Bennett",
            "specialty": "Dermatology",
            "phone": "(410) 555-0147",
            "email": "dermatology@healthbridge-demo.com",
            "address": "HealthBridge Specialty Clinic, Baltimore, MD",
            "hours": "Mon–Fri, 9:00 AM – 5:00 PM",
            "mode": "Video and in-person consultation",
        }

    if any(word in disease_text for word in ["heart", "cardiac", "chest", "hypertension", "artery"]):
        return {
            "name": "Dr. Daniel Brooks",
            "specialty": "Cardiology",
            "phone": "(410) 555-0119",
            "email": "cardiology@healthbridge-demo.com",
            "address": "HealthBridge Heart Institute, Baltimore, MD",
            "hours": "Mon–Fri, 8:30 AM – 4:30 PM",
            "mode": "In-person and telehealth consultation",
        }

    if any(word in disease_text for word in ["diabetes", "thyroid", "hormone", "metabolic"]):
        return {
            "name": "Dr. Priya Menon",
            "specialty": "Endocrinology",
            "phone": "(410) 555-0163",
            "email": "endo@healthbridge-demo.com",
            "address": "HealthBridge Endocrine Center, Bethesda, MD",
            "hours": "Mon–Thu, 9:00 AM – 5:00 PM",
            "mode": "In-person and telehealth consultation",
        }

    return {
        "name": "Dr. Olivia Reed",
        "specialty": "General Internal Medicine",
        "phone": "(410) 555-0128",
        "email": "general.consult@healthbridge-demo.com",
        "address": "HealthBridge Primary Care, Catonsville, MD",
        "hours": "Mon–Fri, 9:00 AM – 6:00 PM",
        "mode": "Video and in-person consultation",
    }


def safe_json_loads(value, default=None):
    if default is None:
        default = []
    if pd.isna(value) if not isinstance(value, (list, dict)) else False:
        return default
    if value in ("", None):
        return default
    try:
        return json.loads(value)
    except Exception:
        return default


def format_nearby_places(value):
    places = safe_json_loads(value, [])
    formatted = []
    for p in places:
        if not isinstance(p, dict):
            continue
        distance = p.get("distance_miles")
        unit = "mi"
        name = p.get("name", "Unknown")
        if distance is not None:
            formatted.append(f"{name} ({distance} {unit})")
        else:
            formatted.append(name)
    return "; ".join(formatted)



st.markdown("""
<style>
    .stApp {
        background: linear-gradient(180deg, #0b1220 0%, #08101b 100%);
        color: #e5e7eb;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        padding-left: 2rem;
        padding-right: 2rem;
        max-width: 1450px;
    }
    .hero {
        background: linear-gradient(135deg, rgba(37,99,235,0.16), rgba(14,165,233,0.08));
        border: 1px solid #1f2e46;
        border-radius: 20px;
        padding: 1.3rem 1.5rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 28px rgba(0,0,0,0.22);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 0.2rem;
    }
    .hero-subtitle {
        color: #a5b4cc;
        font-size: 1rem;
    }
    .section-card, .result-card, .doctor-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 18px;
        padding: 1.25rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.20);
        margin-bottom: 1rem;
    }
    .doctor-card {
        background: #0f172a;
        border: 1px solid #263244;
    }
    .contact-box {
        background: #0d1929;
        border: 1px solid #1e3a5f;
        border-radius: 14px;
        padding: 1rem;
        margin-top: 0.75rem;
        color: #e2e8f0;
        line-height: 1.6;
    }
    .ai-response-box {
        background: #060e1a;
        border: 1px solid #1e3a5f;
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        margin-top: 0.75rem;
        color: #cbd5e1;
        line-height: 1.75;
        white-space: pre-wrap;
        font-family: "Courier New", Courier, monospace;
        font-size: 0.88rem;
        letter-spacing: 0.01em;
    }
    .metric-chip {
        display: inline-block;
        background: #0f172a;
        border: 1px solid #23314a;
        border-radius: 12px;
        padding: 0.6rem 0.85rem;
        margin-right: 0.5rem;
        margin-bottom: 0.5rem;
        color: #dbeafe;
        font-size: 0.95rem;
    }
    .result-label {
        color: #94a3b8;
        font-size: 0.87rem;
        margin-bottom: 0.25rem;
    }
    .result-value {
        color: #f8fafc;
        font-size: 1.45rem;
        font-weight: 700;
        margin-bottom: 0.85rem;
    }
    .profile-line {
        color: #e5e7eb;
        font-size: 1rem;
        margin-bottom: 0.45rem;
    }
    .profile-line strong {
        color: #f8fafc;
    }
    .place-row {
        background: #0d1929;
        border: 1px solid #1e3a5f;
        border-radius: 10px;
        padding: 0.6rem 0.9rem;
        margin-bottom: 0.5rem;
    }
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #2563eb, #1d4ed8);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.78rem 1rem;
        font-weight: 600;
    }
    div[data-testid="stTextInput"] input,
    div[data-testid="stNumberInput"] input,
    div[data-testid="stTextArea"] textarea,
    div[data-baseweb="select"] > div {
        background-color: #0f172a !important;
        color: #f8fafc !important;
        border: 1px solid #2a3648 !important;
        border-radius: 12px !important;
    }
    div[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
        background-color: #0f172a !important;
        border: 1px solid #2a3648 !important;
        border-radius: 12px !important;
    }
    h1, h2, h3, h4, label, p, li {
        color: #e5e7eb !important;
    }
</style>
""", unsafe_allow_html=True)

if "last_result" not in st.session_state:
    st.session_state.last_result = None


accuracy_val = holdout_metrics.get("accuracy")
macro_f1_val = holdout_metrics.get("macro_f1")
top3_val = holdout_metrics.get("top3_accuracy")

st.markdown("""
<div class="hero">
    <div class="hero-title">At-Home Triage and Health Support System</div>
    <div class="hero-subtitle">
        Disease prediction · Risk scoring · Symptom interpretation · Vitals tracking · Nearby care resources · Patient records
    </div>
</div>
""", unsafe_allow_html=True)

chips = [f'<span class="metric-chip">Model: {model_name}</span>']
if accuracy_val is not None:
    chips.append(f'<span class="metric-chip">Accuracy: {accuracy_val:.3f}</span>')
if macro_f1_val is not None:
    chips.append(f'<span class="metric-chip">Macro F1: {macro_f1_val:.3f}</span>')
if top3_val is not None:
    chips.append(f'<span class="metric-chip">Top-3 Accuracy: {top3_val:.3f}</span>')

st.markdown("".join(chips), unsafe_allow_html=True)

diagnosis_tab, interpreter_tab, vitals_tab, symptoms_tab, records_tab, model_tab = st.tabs([
    "Diagnosis",
    "Symptom Interpreter",
    "Vitals Monitor",
    "Symptom Tracker",
    "Patient Records",
    "Model Summary"
])

with diagnosis_tab:
    left_col, right_col = st.columns([1.35, 1.0], gap="large")

    with left_col:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Patient Intake")

        with st.form("patient_form", clear_on_submit=False):
            full_name = st.text_input("Full Name")
            age = st.number_input("Age", min_value=0, max_value=120, value=25)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            blood_group = st.selectbox("Blood Group", ["A+", "A-", "B+", "B-", "O+", "O-", "AB+", "AB-"])
            height_cm = st.number_input("Height (cm)", min_value=50, max_value=250, value=170)
            weight_kg = st.number_input("Weight (kg)", min_value=10, max_value=250, value=65)
            location_query = st.text_input(
                "Location",
                placeholder="e.g. Ellicott City, MD or 21043 or New York, NY"
            )
            search_radius_miles = st.slider("Search Radius (miles)", min_value=1, max_value=20, value=5)
            medical_history = st.text_area(
                "Medical History",
                placeholder="Enter relevant past conditions, allergies, or current medications"
            )
            selected_symptoms = st.multiselect(
                "Choose one or more symptoms",
                symptom_cols,
                placeholder="Search and select symptoms"
            )
            submitted = st.form_submit_button("Run Diagnosis", use_container_width=True)

        bmi = calculate_bmi(height_cm, weight_kg)

        st.markdown("#### Current Patient Profile")
        profile_items = {
            "Name": full_name or "Not provided",
            "Age": age,
            "Gender": gender,
            "Blood Group": blood_group,
            "Height": f"{height_cm} cm",
            "Weight": f"{weight_kg} kg",
            "BMI": bmi if bmi is not None else "Not available",
            "Location": location_query or "Not provided",
            "Medical History": medical_history or "Not provided",
        }

        for label, value in profile_items.items():
            st.markdown(
                f'<div class="profile-line"><strong>{label}:</strong> {value}</div>',
                unsafe_allow_html=True
            )

        st.markdown("</div>", unsafe_allow_html=True)

        if submitted:
            if len(selected_symptoms) == 0:
                st.warning("Please select at least one symptom before running diagnosis.")
            else:
                with st.spinner("Running diagnosis and locating nearby facilities..."):
                    top_predictions = predict_top_diseases(selected_symptoms)
                    primary_disease, primary_confidence = top_predictions[0]

                    medications = get_medications(primary_disease)
                    emergency_flag = get_emergency_flag(primary_disease)

                    risk_notes, urgency_boost = get_risk_notes(
                        age, gender, bmi, medical_history, selected_symptoms, primary_disease
                    )

                    risk_level = adjust_recommendation(emergency_flag, urgency_boost)
                    severity_score = get_severity_score(primary_confidence, urgency_boost)
                    action_timeline = get_action_timeline(risk_level, primary_confidence)

                    doctor_info = get_demo_doctor_info(primary_disease, emergency_flag)
                    explanation_items = explain_prediction(primary_disease, selected_symptoms, disease_symptom_profile)

                    matched_location = "Not available"
                    nearby_pharmacies = []
                    nearby_hospitals = []

                    if location_query.strip():
                        try:
                            location_result = get_nearby_resources(
                                location_query,
                                radius_miles=search_radius_miles
                            )
                            matched_location = location_result.get("matched_location") or "Not available"
                            nearby_pharmacies = location_result.get("pharmacies", [])
                            nearby_hospitals = location_result.get("hospitals", [])

                            if location_result.get("error"):
                                risk_notes.append(location_result["error"])

                        except Exception as e:
                            risk_notes.append(f"Nearby facility lookup was unavailable: {str(e)}")

                    record = {
                        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "full_name": full_name or "Not provided",
                        "age": int(age),
                        "gender": gender,
                        "blood_group": blood_group,
                        "height_cm": float(height_cm),
                        "weight_kg": float(weight_kg),
                        "bmi": float(bmi) if bmi is not None else None,
                        "location_query": location_query or "Not provided",
                        "matched_location": matched_location,
                        "medical_history": medical_history or "Not provided",
                        "selected_symptoms": selected_symptoms,
                        "primary_disease": primary_disease,
                        "confidence": float(primary_confidence),
                        "severity_score": severity_score,
                        "action_timeline": action_timeline,
                        "top_3_predictions": top_predictions,
                        "medications": medications,
                        "emergency_flag": emergency_flag,
                        "risk_level": risk_level,
                        "risk_notes": risk_notes,
                        "nearby_pharmacies": nearby_pharmacies,
                        "nearby_hospitals": nearby_hospitals,
                        "doctor_name": doctor_info["name"],
                        "doctor_specialty": doctor_info["specialty"],
                        "doctor_phone": doctor_info["phone"],
                        "doctor_email": doctor_info["email"],
                        "doctor_address": doctor_info["address"],
                        "doctor_hours": doctor_info["hours"],
                        "doctor_mode": doctor_info["mode"],
                        "consultation_requested": 0,
                    }

                    ai_interpretation = generate_symptom_interpreter(record)
                    record["ai_interpretation"] = ai_interpretation

                    record_id = save_patient_record(record)
                    record["record_id"] = record_id
                    record["explanation_items"] = explanation_items

                    st.session_state.last_result = record

    with right_col:
        if st.session_state.last_result is None:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.subheader("Prediction Panel")
            st.info("Submit patient details and symptoms to generate results.")
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            result = st.session_state.last_result

            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.subheader("Prediction Panel")

            st.markdown('<div class="result-label">Most Likely Condition</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="result-value">{result["primary_disease"]}</div>', unsafe_allow_html=True)

            st.markdown('<div class="result-label">Confidence</div>', unsafe_allow_html=True)
            st.progress(float(result["confidence"]))
            st.write(f'{result["confidence"] * 100:.2f}%')

            st.markdown('<div class="result-label">Severity Score</div>', unsafe_allow_html=True)
            st.progress(float(result["severity_score"]))
            st.write(f'{result["severity_score"]:.2f}')

            if result["confidence"] < 0.60:
                st.warning("Low-confidence prediction — professional medical evaluation is strongly recommended.")

            st.markdown('<div class="result-label">Risk Level</div>', unsafe_allow_html=True)
            if result["risk_level"] == "high":
                st.error("⚠ High Risk — Immediate attention recommended.")
            elif result["risk_level"] == "medium":
                st.warning("⚡ Moderate Risk — Monitor closely and consult a doctor within 24 hours.")
            else:
                st.success("✓ Low Risk — Home care may be appropriate based on current inputs.")

            st.markdown('<div class="result-label">When to Act</div>', unsafe_allow_html=True)
            st.write(result["action_timeline"])

            st.markdown('<div class="result-label">Recommended Medications</div>', unsafe_allow_html=True)
            for med in result["medications"]:
                st.write(f"• {med}")

            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.markdown('<div class="result-label">Top 3 Predicted Conditions</div>', unsafe_allow_html=True)
            for i, (disease_name, score) in enumerate(result["top_3_predictions"], 1):
                st.write(f"**{i}. {disease_name}** — {score * 100:.2f}%")
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.markdown('<div class="result-label">Why This Prediction</div>', unsafe_allow_html=True)
            if result["explanation_items"]:
                for symptom_name, prevalence in result["explanation_items"]:
                    st.write(f"**{symptom_name}** — match score: {prevalence:.2f}")
            else:
                st.write("No explanation features available for this prediction.")
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.markdown('<div class="result-label">Additional Risk Insights</div>', unsafe_allow_html=True)
            if result["risk_notes"]:
                for note in result["risk_notes"]:
                    st.write(f"• {note}")
            else:
                st.write("No additional risk factors identified.")
            st.markdown("</div>", unsafe_allow_html=True)

            # ---- Nearby Pharmacies ----
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.markdown('<div class="result-label">Nearby Pharmacies</div>', unsafe_allow_html=True)
            if result["nearby_pharmacies"]:
                for place in result["nearby_pharmacies"]:
                    st.markdown(
                        f'<div class="place-row">'
                        f'<strong>{place["name"]}</strong> &nbsp;·&nbsp; {place.get("distance_miles", "N/A")} mi<br>'
                        f'<span style="color:#94a3b8;font-size:0.85rem;">{place.get("address", "Address not available")}</span>'
                        + (f'<br><span style="color:#64748b;font-size:0.82rem;">📞 {place["phone"]}</span>' if place.get("phone") else "")
                        + '</div>',
                        unsafe_allow_html=True
                    )
            else:
                st.write("No nearby pharmacies found within the search radius.")
            st.markdown("</div>", unsafe_allow_html=True)

            # ---- Nearby Hospitals ----
            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.markdown('<div class="result-label">Nearby Hospitals / Clinics</div>', unsafe_allow_html=True)
            if result["nearby_hospitals"]:
                for place in result["nearby_hospitals"]:
                    st.markdown(
                        f'<div class="place-row">'
                        f'<strong>{place["name"]}</strong> &nbsp;·&nbsp; {place.get("distance_miles", "N/A")} mi<br>'
                        f'<span style="color:#94a3b8;font-size:0.85rem;">{place.get("address", "Address not available")}</span>'
                        + (f'<br><span style="color:#64748b;font-size:0.82rem;">📞 {place["phone"]}</span>' if place.get("phone") else "")
                        + '</div>',
                        unsafe_allow_html=True
                    )
            else:
                st.write("No nearby hospitals or clinics found within the search radius.")
            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="doctor-card">', unsafe_allow_html=True)
            st.subheader("Consult a Doctor")
            st.write(f"**{result['doctor_name']}**")
            st.write(result["doctor_specialty"])
            st.markdown('<div class="contact-box">', unsafe_allow_html=True)
            st.write(f"**Phone:** {result['doctor_phone']}")
            st.write(f"**Email:** {result['doctor_email']}")
            st.write(f"**Address:** {result['doctor_address']}")
            st.write(f"**Hours:** {result['doctor_hours']}")
            st.write(f"**Mode:** {result['doctor_mode']}")
            st.markdown("</div>", unsafe_allow_html=True)

            if st.button("Request Consultation", use_container_width=True):
                update_consultation_request(result["record_id"])
                st.success("Consultation request saved to records.")

            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.subheader("Download Health Summary")
            report_text = generate_health_summary_report(result)
            st.download_button(
                "Download Summary Report (.txt)",
                data=report_text,
                file_name=f"health_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True
            )
            st.markdown("</div>", unsafe_allow_html=True)

with interpreter_tab:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Clinical Symptom Interpreter")
    st.write(
        "Generates a structured clinical report from the ML prediction and patient context. "
        "Uses local rule-based logic — no external API required."
    )

    if st.session_state.last_result is None:
        st.info("Run a diagnosis first to generate a clinical interpretation.")
    else:
        result = st.session_state.last_result
        st.markdown(
            f'<div class="ai-response-box">{result["ai_interpretation"]}</div>',
            unsafe_allow_html=True
        )

        st.download_button(
            "Download Clinical Interpretation (.txt)",
            data=result["ai_interpretation"],
            file_name=f"symptom_interpretation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True
        )

    st.markdown("</div>", unsafe_allow_html=True)


with vitals_tab:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Vitals Monitor")

    vit_patient = st.text_input("Patient Name", key="vit_name")

    col1, col2, col3 = st.columns(3)

    with col1:
        sys_bp = st.number_input("Systolic BP", min_value=0, max_value=300, value=120)
        dia_bp = st.number_input("Diastolic BP", min_value=0, max_value=200, value=80)

    with col2:
        pulse = st.number_input("Pulse", min_value=0, max_value=300, value=72)
        temp = st.number_input("Temperature (°F)", min_value=90.0, max_value=110.0, value=98.6, step=0.1)

    with col3:
        o2 = st.number_input("Oxygen Saturation (%)", min_value=50.0, max_value=100.0, value=98.0, step=0.1)
        glucose = st.number_input("Blood Glucose (mg/dL)", min_value=0, max_value=1000, value=95)

    vit_notes = st.text_area("Notes", key="vit_notes")

    if st.button("Log Vitals and Check Status", use_container_width=True):
        flags = interpret_vitals(sys_bp, dia_bp, pulse, temp, o2, glucose)

        for level, message in flags:
            if level == "high":
                st.error(f"⚠ {message}")
            elif level == "medium":
                st.warning(f"⚡ {message}")
            else:
                st.success(f"✓ {message}")

        if vit_patient:
            save_vitals(vit_patient, sys_bp, dia_bp, pulse, temp, o2, glucose, vit_notes)
            st.success("Vitals logged successfully.")

    st.markdown("---")
    view_patient = st.text_input("Enter patient name to view vitals history", key="view_vitals")

    if view_patient and st.button("Load Vitals History"):
        df_vitals = load_vitals(view_patient)

        if df_vitals.empty:
            st.info("No vitals found for this patient.")
        else:
            df_vitals["logged_at"] = pd.to_datetime(df_vitals["logged_at"])
            df_vitals = df_vitals.sort_values("logged_at")
            st.dataframe(df_vitals, use_container_width=True)

            chart_df = df_vitals[["logged_at", "pulse", "temperature_f", "oxygen_sat", "blood_glucose"]].set_index("logged_at")
            st.line_chart(chart_df)

    st.markdown("</div>", unsafe_allow_html=True)

with symptoms_tab:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Symptom Progression Tracker")

    sym_patient = st.text_input("Patient Name", key="sym_name")
    sym_symptoms = st.multiselect("Current Symptoms", symptom_cols, key="symptoms_tracker")
    sym_severity = st.slider("Overall Severity (1 = Mild, 10 = Severe)", min_value=1, max_value=10, value=5)
    sym_notes = st.text_area("Notes", key="sym_notes")

    if st.button("Log Symptoms", use_container_width=True):
        if not sym_patient:
            st.warning("Please enter a patient name.")
        elif not sym_symptoms:
            st.warning("Please select at least one symptom.")
        else:
            save_symptom_log(sym_patient, sym_symptoms, sym_severity, sym_notes)
            st.success("Symptoms logged successfully.")

    st.markdown("---")
    view_sym_patient = st.text_input("Enter patient name to view symptom history", key="view_symptoms")

    if view_sym_patient and st.button("Load Symptom History"):
        df_sym = load_symptom_log(view_sym_patient)

        if df_sym.empty:
            st.info("No symptom history found for this patient.")
        else:
            df_sym["logged_at"] = pd.to_datetime(df_sym["logged_at"])
            df_sym = df_sym.sort_values("logged_at")

            severity_df = df_sym[["logged_at", "severity"]].set_index("logged_at")
            st.line_chart(severity_df)

            df_display = df_sym.copy()
            df_display["symptoms"] = df_display["symptoms"].apply(
                lambda x: ", ".join(safe_json_loads(x, []))
            )
            st.dataframe(df_display, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)

with records_tab:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Saved Patient Records")

    records_df = load_patient_records(limit=100)

    if records_df.empty:
        st.info("No patient records found.")
    else:
        display_df = records_df.copy()

        if "selected_symptoms" in display_df.columns:
            display_df["selected_symptoms"] = display_df["selected_symptoms"].apply(
                lambda x: ", ".join(safe_json_loads(x, []))
            )

        if "top_3_predictions" in display_df.columns:
            display_df["top_3_predictions"] = display_df["top_3_predictions"].apply(
                lambda x: ", ".join([f"{d} ({p:.2f})" for d, p in safe_json_loads(x, [])])
            )

        if "medications" in display_df.columns:
            display_df["medications"] = display_df["medications"].apply(
                lambda x: ", ".join(safe_json_loads(x, []))
            )

        if "risk_notes" in display_df.columns:
            display_df["risk_notes"] = display_df["risk_notes"].apply(
                lambda x: "; ".join(safe_json_loads(x, []))
            )

        if "nearby_pharmacies" in display_df.columns:
            display_df["nearby_pharmacies"] = display_df["nearby_pharmacies"].apply(format_nearby_places)

        if "nearby_hospitals" in display_df.columns:
            display_df["nearby_hospitals"] = display_df["nearby_hospitals"].apply(format_nearby_places)

        cols_to_show = [
            "id", "created_at", "full_name", "age", "gender", "blood_group",
            "height_cm", "weight_kg", "bmi", "location_query", "matched_location",
            "primary_disease", "confidence", "severity_score", "risk_level",
            "emergency_flag", "consultation_requested",
        ]

        existing_cols = [c for c in cols_to_show if c in display_df.columns]
        st.dataframe(display_df[existing_cols], use_container_width=True)

        csv_data = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download All Records as CSV",
            data=csv_data,
            file_name="patient_records.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.markdown("</div>", unsafe_allow_html=True)

with model_tab:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Model Summary")

    st.write(
        "This system evaluates multiple classifiers via stratified cross-validation and selects the "
        "best-performing model based on macro F1 score. The selected model is then probability-calibrated "
        "using sigmoid calibration before deployment."
    )
    st.write(
        "**Note:** HistGradientBoosting was replaced with standard GradientBoostingClassifier, which handles "
        "sparse binary symptom feature matrices more effectively. HistGB builds feature histograms that collapse "
        "variance in binary-valued columns, leading to near-zero accuracy on this dataset type."
    )

    if isinstance(cv_results, pd.DataFrame) and not cv_results.empty:
        st.dataframe(cv_results, use_container_width=True)
    else:
        st.info("Cross-validation results are not available. Retrain the model to generate them.")

    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("---")
st.caption(
    "⚠ This tool provides preliminary decision support only and does not replace professional medical consultation, "
    "clinical diagnosis, or emergency care. Always consult a licensed healthcare provider for medical decisions."
)