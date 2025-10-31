import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from collections import Counter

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
# 2. Generate Synthetic Data (400 samples)
# -------------------------------
np.random.seed(42)
n_samples = 400
synthetic_data = pd.DataFrame({
    "age": np.random.randint(1, 90, n_samples),
    "temperature_c": np.round(np.random.uniform(35.5, 41.0, n_samples), 1),
    "heart_rate_bpm": np.random.randint(50, 190, n_samples),
    "spo2_percent": np.random.randint(70, 100, n_samples),
    "avpu": np.random.randint(0, 4, n_samples),  # A=0, V=1, P=2, U=3
    "comorbidity_score": np.random.randint(0, 4, n_samples)
})

# Auto-label with ESI rule-based system
synthetic_data["esi_level"] = synthetic_data.apply(esi_rule_based, axis=1)

# -------------------------------
