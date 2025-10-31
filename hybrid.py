import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split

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
# 2. Training Data (expanded to cover ALL classes 1–5)
# -------------------------------
data = pd.DataFrame({
    "age": [25, 60, 80, 45, 72, 30, 50],
    "temperature_c": [37.2, 39.1, 36.5, 38.5, 40.0, 37.8, 36.9],
    "heart_rate_bpm": [80, 140, 55, 110, 160, 100, 70],
    "spo2_percent": [98, 85, 92, 90, 78, 95, 99],
    "avpu": [0, 1, 2, 0, 1, 0, 0],
    "comorbidity_score": [0, 2, 3, 1, 2, 0, 1],
    "esi_level": [5, 2, 3, 4, 1, 4, 2]  # ensure all 1–5 are present
})

X = data.drop("esi_level", axis=1)
y = data["esi_level"] - 1   # shift → [0–4]

print("Unique classes in y:", sorted(y.unique()))  # debug check

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 3. Train ML Model
# -------------------------------
model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    objective="multi:softprob",
    num_class=5
)
model.fit(X_train, y_train)

# -------------------------------
# 4. Hybrid Evaluation with Narrative Output
# -------------------------------
def hybrid_triage(vitals):
    esi_level = esi_rule_based(vitals)

    input_df = pd.DataFrame([vitals])
    ml_probs = model.predict_proba(input_df)[0]
    ml_pred = int(model.predict(input_df)[0]) + 1  # shift back to 1–5
    ml_risk = round(float(max(ml_probs)) * 100, 1)  # highest confidence %

    # Safety-first: escalate to worst case (lower ESI number = more urgent)
    final_level = min(esi_level, ml_pred)

    # Narrative decision
    if final_level < esi_level:
        decision_note = f"ESI-{esi_level} → ML ICU risk {ml_risk}% → Escalated to ESI-{final_level} (urgent)."
    elif final_level > esi_level:
        decision_note = f"ESI-{esi_level} → ML ICU risk {ml_risk}% → Downgraded to ESI-{final_level} (stable)."
    else:
        decision_note = f"ESI-{esi_level} → ML ICU risk {ml_risk}% → Final ESI-{final_level} (confirmed)."

    return decision_note


# -------------------------------
# 5. Example Patient Case
# -------------------------------
new_patient = {
    "age": 22,
    "temperature_c": 38,
    "heart_rate_bpm": 90,
    "spo2_percent": 95,
    "avpu": 0,
    "comorbidity_score": 1
}

result = hybrid_triage(new_patient)
print("\n--- Hybrid Triage Decision ---")
print(result)
