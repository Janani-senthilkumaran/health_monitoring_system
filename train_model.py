import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from joblib import dump

# Load dataset
df = pd.read_csv("diabetes_012_health_indicators_BRFSS2015 (1).csv")

# Features and target
X = df.drop("Diabetes_012", axis=1)
y = df["Diabetes_012"]

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model and scaler
dump(model, "rf_model.pkl")
dump(scaler, "scaler.pkl")

print("✅ Model and scaler saved!")
