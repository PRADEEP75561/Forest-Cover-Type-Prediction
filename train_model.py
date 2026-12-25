
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
import time

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# Load dataset
print("Loading dataset...")
df = pd.read_csv("dataset/covtype.csv")

# Separate features and target
X = df.drop(columns=["Cover_Type"])
y = df["Cover_Type"]

# Handle missing values if present
X = X.fillna(X.median())

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])

# Create Random Forest Classifier
print("\nCreating Random Forest Model...")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=25,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

# Train model
print("\nTraining started...")
start_time = time.time()

model.fit(X_train, y_train)

end_time = time.time()

print("Training completed!")
print("Training time:", round(end_time - start_time, 2), "seconds")

# Make predictions
print("\nMaking predictions...")
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:")
print(round(accuracy * 100, 2), "%")

# Classification report
print("\nCLASSIFICATION REPORT:")

report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print(report)

with open("outputs/classification_report.txt", "w") as f:
    f.write(report)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig("outputs/confusion_matrix.png")
plt.show()

# Save model
# Create models folder
import os

os.makedirs("models", exist_ok=True)

# Save trained model
model_path = "models/random_forest_model.pkl"

joblib.dump(model, model_path)

print("\nModel saved successfully!")

# Verify saved model
if os.path.exists(model_path):
    print("Model file verified!")
    print("File location:", model_path)
else:
    print("Model saving failed!")
    # SAVE TRAINED MODEL

import os
import joblib

# Create models folder
os.makedirs("models", exist_ok=True)

# Save model
model_path = os.path.abspath(
    "models/random_forest_model.pkl"
)

joblib.dump(model, model_path)

print("\nMODEL SAVED SUCCESSFULLY!")
print("Saved location:", model_path)

# Verify
print("File exists:", os.path.exists(model_path))