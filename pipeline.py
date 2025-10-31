# ======================================
# FULL AI TRIAGE PIPELINE (using existing CSV)
# ======================================

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -------------------------------
# 1. Define ESI Rule-Based Function
# -------------------------------
def esi_rule_based(vitals):
    if vitals["avpu"] >= 2 or vitals["spo2_percent"] < 80 or vitals["heart_rate_bpm"] > 180:
        return 1
    if (
        vitals["spo2_percent"] < 90 or
        vitals["heart_rate_bpm"] > 140 or
        vitals["temperature_c"] > 39.5
    ):
        return 2
    if vitals["comorbidity_score"] >= 2 or vitals["temperature_c"] > 38.0:
        return 3
    return 4 if vitals["temperature_c"] > 37.5 else 5

# -------------------------------
# 2. Load Your Dataset
# -------------------------------
data = pd.read_csv("patients.csv")  # <-- replace with your CSV path
print("✅ Loaded dataset. Shape:", data.shape)

# Check if ESI labels exist, otherwise generate them
if "esi_level" not in data.columns:
    data["esi_level"] = data.apply(esi_rule_based, axis=1)
    print("ℹ️ ESI levels generated using rule-based function.")

print("Class distribution:\n", data["esi_level"].value_counts().sort_index())

# -------------------------------
# 3. Train ML Model
# -------------------------------
X = data.drop("esi_level", axis=1)
y = data["esi_level"].astype(int) - 1  # shift labels → [0–4]

# ⚠️ If some classes have <2 samples, remove stratify
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
except ValueError:
    print("⚠️ Stratify failed (some classes too small). Falling back to random split.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    objective="multi:softprob",
    num_class=5,
    use_label_encoder=False
)
model.fit(X_train, y_train)
print("✅ ML model trained successfully")

# -------------------------------
# 4. Evaluate Model Accuracy
# -------------------------------
y_pred = model.predict(X_test)

print("\n--- Model Evaluation ---")
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# -------------------------------
# 5. Hybrid Evaluation with Narrative Output
# -------------------------------
def hybrid_triage(vitals):
    esi_level = esi_rule_based(vitals)
    input_df = pd.DataFrame([vitals])
    ml_probs = model.predict_proba(input_df)[0]
    ml_pred = int(model.predict(input_df)[0]) + 1  # back to [1–5]
    ml_risk = round(float(max(ml_probs)) * 100, 1)

    final_level = min(esi_level, ml_pred)

    if final_level < esi_level:
        decision_note = f"ESI-{esi_level} → ML ICU risk {ml_risk}% → Escalated to ESI-{final_level} (urgent)."
    elif final_level > esi_level:
        decision_note = f"ESI-{esi_level} → ML ICU risk {ml_risk}% → Downgraded to ESI-{final_level} (stable)."
    else:
        decision_note = f"ESI-{esi_level} → ML ICU risk {ml_risk}% → Final ESI-{final_level} (confirmed)."

    return decision_note

# -------------------------------
# 6. Test Example Patient
# -------------------------------
new_patient = {
    "age": 22,
    "temperature_c": 36.5,
    "heart_rate_bpm": 85,
    "spo2_percent": 97,
    "avpu": 0,
    "comorbidity_score": 0
}

print("\n--- Hybrid Triage Decision ---")
print(hybrid_triage(new_patient))
