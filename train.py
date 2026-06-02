"""
train.py — Traffic Accident Severity Prediction
Capstone Project — Group 45 (TechCrush Cohort 5)

This script:
1. Loads the Cars93_miss.csv dataset
2. Cleans and preprocesses the data (mirrors the Colab notebook exactly)
3. Trains 3 ML models: Logistic Regression, Random Forest, MLP Neural Network
4. Evaluates and prints classification reports
5. Saves the best model (Random Forest) and all preprocessors to models/
"""

import os
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
print("=" * 60)
print("  TRAFFIC ACCIDENT SEVERITY PREDICTION — TRAINING")
print("  Capstone Project · Group 45 · TechCrush Cohort 5")
print("=" * 60)

file_path = "Cars93_miss.csv"
try:
    traffic_df = pd.read_csv(file_path)
    # Rename 'Type' to 'Severity' (as done in Colab)
    traffic_df.rename(columns={"Type": "Severity"}, inplace=True)
    print(f"\n✅ Dataset loaded. Shape: {traffic_df.shape}")
    print(f"   Columns: {list(traffic_df.columns)}")
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    raise

# ─────────────────────────────────────────────
# 2. DATA CLEANING (mirrors Colab notebook)
# ─────────────────────────────────────────────
print("\n📋 Cleaning data...")

# Drop irrelevant identifier columns
drop_cols = ["Manufacturer", "Model", "Make"]
traffic_df = traffic_df.drop(columns=[c for c in drop_cols if c in traffic_df.columns])

# Separate numeric and categorical columns
num_cols = traffic_df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = traffic_df.select_dtypes(include=["object"]).columns.tolist()
# Remove target from cat_cols if present
if "Severity" in cat_cols:
    cat_cols.remove("Severity")

print(f"   Numeric features:     {num_cols}")
print(f"   Categorical features: {cat_cols}")

# Fill missing values
traffic_df[num_cols] = traffic_df[num_cols].fillna(traffic_df[num_cols].median())
traffic_df[cat_cols] = traffic_df[cat_cols].ffill()

# Drop any remaining NaNs
traffic_df.dropna(inplace=True)
print(f"   Rows after cleaning:  {len(traffic_df)}")

# ─────────────────────────────────────────────
# 3. ENCODE CATEGORICAL FEATURES
# ─────────────────────────────────────────────
print("\n🔧 Encoding categorical features...")

# Encode each categorical column with its own LabelEncoder
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    traffic_df[col] = le.fit_transform(traffic_df[col].astype(str))
    encoders[col] = le
    print(f"   {col}: {list(le.classes_)}")

# Encode target
le_target = LabelEncoder()
traffic_df["Severity_encoded"] = le_target.fit_transform(traffic_df["Severity"])
severity_classes = list(le_target.classes_)
print(f"\n   Target classes: {severity_classes}")

# ─────────────────────────────────────────────
# 4. PREPARE FEATURES & TARGET
# ─────────────────────────────────────────────
feature_cols = num_cols + cat_cols
X = traffic_df[feature_cols].values
y = traffic_df["Severity_encoded"].values

# Scale numeric features
scaler = StandardScaler()
# Scale only the numeric columns (first len(num_cols) columns)
X_scaled = X.copy().astype(float)
X_scaled[:, :len(num_cols)] = scaler.fit_transform(X[:, :len(num_cols)])

# Train/test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n📊 Train size: {len(X_train)}, Test size: {len(X_test)}")

# ─────────────────────────────────────────────
# 5. TRAIN 3 MODELS
# ─────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":        RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    "MLP Neural Network":   MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42),
}

results = {}
print("\n" + "=" * 60)
print("  MODEL TRAINING & EVALUATION")
print("=" * 60)

for name, model in models.items():
    print(f"\n🤖 Training: {name}")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = {"model": model, "accuracy": acc, "predictions": y_pred}
    print(f"   Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"\n   Classification Report:\n")
    print(classification_report(y_test, y_pred, target_names=severity_classes))

# ─────────────────────────────────────────────
# 6. SELECT BEST MODEL
# ─────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["accuracy"])
best_model = results[best_name]["model"]
print(f"\n🏆 Best model: {best_name}  (Accuracy: {results[best_name]['accuracy']*100:.2f}%)")

# ─────────────────────────────────────────────
# 7. SAVE ARTEFACTS
# ─────────────────────────────────────────────
os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/severity_model.pkl")
joblib.dump(scaler,     "models/scaler.pkl")
joblib.dump(encoders,   "models/encoders.pkl")
joblib.dump(le_target,  "models/label_encoder_target.pkl")

# Save options for the UI dropdowns + metadata
options = {
    "feature_cols":      feature_cols,
    "num_cols":          num_cols,
    "cat_cols":          cat_cols,
    "severity_classes":  severity_classes,
    "cat_options":       {col: list(encoders[col].classes_) for col in cat_cols},
    "num_ranges": {
        col: {
            "min":    float(traffic_df[col].min()),
            "max":    float(traffic_df[col].max()),
            "mean":   float(traffic_df[col].mean()),
            "median": float(traffic_df[col].median()),
        }
        for col in num_cols
    },
    "model_results": {
        name: round(res["accuracy"], 4) for name, res in results.items()
    },
    "best_model_name": best_name,
}
joblib.dump(options, "models/options.pkl")

print("\n✅ Saved artefacts:")
print("   models/severity_model.pkl")
print("   models/scaler.pkl")
print("   models/encoders.pkl")
print("   models/label_encoder_target.pkl")
print("   models/options.pkl")
print("\n🚀 Training complete! Run:  python3 -m streamlit run app.py")
