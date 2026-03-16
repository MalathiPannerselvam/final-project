import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# load dataset
df = pd.read_csv("dataset.csv")

X = df[["latitude", "longitude"]]
y = df["safety"]   # 1 = SAFE, 0 = UNSAFE

model = RandomForestClassifier()
model.fit(X, y)

joblib.dump(model, "model.pkl")

print("Model trained and saved successfully")