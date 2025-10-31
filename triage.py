# ======================================
# RULE-BASED ESI TRIAGE PIPELINE (using existing CSV)
# ======================================

import pandas as pd

# -------------------------------
# 1. Define ESI Rule-Based Function
# -------------------------------
def esi_rule_based(vitals):
    if vitals["avpu"] >= 2 or vitals["spo2_percent"] < 80 or vitals["heart_rate_bpm"] > 180:
        return 1  # Immediate life threat
    if (
        vitals["spo2_percent"] < 90 or
        vitals["heart_rate_bpm"] > 140 or
        vitals["temperature_c"] > 39.5
    ):
        return 2  # Very urgent
    if vitals["comorbidity_score"] >= 2 or vitals["temperature_c"] > 38.0:
        return 3  # Urgent
    return 4 if vitals["temperature_c"] > 37.5 else 5  # Semi-urgent or non-urgent

# -------------------------------
# 2. Load Your Dataset
# -------------------------------
data = pd.read_csv("patients.csv")  # <-- replace with your CSV path
print("✅ Loaded dataset. Shape:", data.shape)

# -------------------------------
# 3. Compute ESI Level for Each Patient
# -------------------------------
if "esi_level" not in data.columns:
    data["esi_level"] = data.apply(esi_rule_based, axis=1)
    print("ℹ️ ESI levels generated using rule-based logic.")
else:
    print("ℹ️ Existing ESI levels found in dataset.")

print("\nClass distribution:")
print(data["esi_level"].value_counts().sort_index())

# -------------------------------
# 4. Save Updated Dataset
# -------------------------------
data.to_csv("patients_with_esi.csv", index=False)
print("\n✅ Updated dataset saved as 'patients_with_esi.csv'")

# -------------------------------
# 5. Test Example Patient
# -------------------------------
new_patient = {
    "age": 22,
    "temperature_c": 36.5,
    "heart_rate_bpm": 85,
    "spo2_percent": 97,
    "avpu": 0,
    "comorbidity_score": 0
}

esi_result = esi_rule_based(new_patient)
print(f"\n--- TRIAGE RESULT ---\nESI Level: {esi_result}")

# Optional: interpret the result
esi_description = {
    1: "Immediate (life-threatening condition)",
    2: "Emergent (high risk, needs quick attention)",
    3: "Urgent (serious but stable)",
    4: "Less urgent (minor issue)",
    5: "Non-urgent (can wait)"
}

print(f"Description: {esi_description[esi_result]}")
