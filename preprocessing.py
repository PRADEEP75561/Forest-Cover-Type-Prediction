
import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("dataset/covtype.csv")

print("Original Dataset Shape:", df.shape)

# Identify target column
target = next(
    (col for col in ["Cover_Type", "CoverType", "cover_type"]
     if col in df.columns),
    None
)

if target is None:
    raise ValueError("Target column not found. Check column names.")

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# Check duplicates
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Separate features and target
X = df.drop(columns=[target])
y = df[target]

# Handle missing values in numerical features
X = X.fillna(X.median(numeric_only=True))

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nPREPROCESSING COMPLETED")

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting Target Distribution:")
print(y_test.value_counts().sort_index())
