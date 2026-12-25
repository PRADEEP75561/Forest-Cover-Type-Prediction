
import pandas as pd
import matplotlib.pyplot as plt
import os
import joblib

os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("dataset/covtype.csv")

# Separate features
X = df.drop(columns=["Cover_Type"])

# Load trained model
model = joblib.load("models/random_forest_model.pkl")

# Calculate feature importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

# Sort by importance
importance = importance.sort_values(
    by="Importance",
    ascending=False
)

# Display top 15 features
print("\nTOP 15 IMPORTANT FEATURES")
print(importance.head(15).to_string(index=False))

# Save results
importance.to_csv(
    "outputs/feature_importance.csv",
    index=False
)

# Plot graph
top_features = importance.head(15).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Top 15 Important Features")
plt.xlabel("Feature Importance")
plt.ylabel("Features")

plt.tight_layout()

plt.savefig("outputs/feature_importance.png")

plt.show()

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED!")
