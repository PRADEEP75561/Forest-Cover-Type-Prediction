
import pandas as pd
import joblib

# Load dataset
df = pd.read_csv("dataset/covtype.csv")

# Load trained model
model = joblib.load("models/random_forest_model.pkl")

# Select one real sample
sample = df.sample(n=1, random_state=42)

# Separate features and actual target
X_sample = sample.drop(columns=["Cover_Type"])
actual_type = sample["Cover_Type"].iloc[0]

# Predict
prediction = model.predict(X_sample)[0]

# Cover type names
cover_types = {
    1: "Spruce/Fir",
    2: "Lodgepole Pine",
    3: "Ponderosa Pine",
    4: "Cottonwood/Willow",
    5: "Aspen",
    6: "Douglas-fir",
    7: "Krummholz"
}

# Display results
print("\nFOREST COVER TYPE PREDICTION")
print("--------------------------------")

print("Predicted Cover Type:", prediction)
print("Predicted Forest Category:", cover_types[prediction])

print("\nACTUAL RESULT")
print("--------------------------------")

print("Actual Cover Type:", actual_type)
print("Actual Forest Category:", cover_types[actual_type])

if prediction == actual_type:
    print("\nPrediction is CORRECT!")
else:
    print("\nPrediction is DIFFERENT from actual result.")
