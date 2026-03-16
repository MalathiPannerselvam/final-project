print("Script started...")

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

print("Libraries loaded")

# Load dataset
data = pd.read_csv("dataset.csv")
print("Dataset loaded")

# Clean safety column
data['safety'] = data['safety'].astype(str).str.strip().str.upper()

# Map labels
data['safety'] = data['safety'].map({
    'SAFE': 0,
    'DANGER': 1,
    'UNSAFE': 1
})

# Remove invalid rows
data = data.dropna()
print("Data cleaned")

# Features and target
X = data[['latitude', 'longitude']]
y = data['safety']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("Data split completed")

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("Model trained")

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Save model
joblib.dump(model, "safety_model.pkl")
print("Model saved as safety_model.pkl")
