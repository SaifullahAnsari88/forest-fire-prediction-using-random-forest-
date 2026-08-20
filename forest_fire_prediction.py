import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ==============================
# Load Dataset
# ==============================

df = pd.read_csv("forest_fire.csv")

print("First 5 Rows")
print(df.head())

print("\nDataset Shape")
print(df.shape)

print("\nDataset Info")
print(df.info())

# ==============================
# Data Cleaning
# ==============================

df.columns = df.columns.str.strip()

# Remove blank rows if present
df = df.dropna()

# Remove unwanted rows (if dataset contains region names)
df = df[df['Classes'] != 'Classes']

# Remove extra spaces
df['Classes'] = df['Classes'].str.strip()

# Convert target column
df['Classes'] = df['Classes'].replace({
    'fire':1,
    'not fire':0
})

# Convert all columns except target to numeric
for col in df.columns:
    if col != "Classes":
        df[col] = pd.to_numeric(df[col], errors="coerce")

df.dropna(inplace=True)
df['Classes'] = df['Classes'].astype(int)

# ==============================
# Features & Target
# ==============================

X = df.drop("Classes", axis=1)
y = df["Classes"]

# ==============================
# Split Dataset
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==============================
# Train Model
# ==============================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ==============================
# Prediction
# ==============================

y_pred = model.predict(X_test)

# ==============================
# Evaluation
# ==============================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

# ==============================
# Feature Importance
# ==============================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(8,5))
sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)
plt.title("Feature Importance")
plt.show()

# ==============================
# Test Prediction
# ==============================

sample = X.iloc[[0]]

prediction = model.predict(sample)

if prediction[0] == 1:
    print("\nPrediction : FIRE")
else:
    print("\nPrediction : NOT FIRE")
