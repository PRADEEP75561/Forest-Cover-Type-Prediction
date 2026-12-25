
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Load dataset
df = pd.read_csv("dataset/covtype.csv")

# Display first 5 records
print("\n----- FIRST FIVE RECORDS -----")
print(df.head())

# Dataset shape
print("\n----- DATASET SHAPE -----")
print(df.shape)

# Column information
print("\n----- DATASET INFORMATION -----")
print(df.info())

# Missing values
print("\n----- MISSING VALUES -----")
print(df.isnull().sum().sum())

# Duplicate records
print("\n----- DUPLICATE RECORDS -----")
print(df.duplicated().sum())

# Statistical information
print("\n----- STATISTICAL SUMMARY -----")
print(df.describe())

# Identify target column
target = next(
    (col for col in ["Cover_Type", "CoverType", "cover_type"]
     if col in df.columns),
    None
)

if target is None:
    raise ValueError("Target column not found!")

# Forest cover distribution
print("\n----- COVER TYPE DISTRIBUTION -----")
print(df[target].value_counts().sort_index())

# Graph 1: Forest cover distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x=target)
plt.title("Forest Cover Type Distribution")
plt.xlabel("Cover Type")
plt.ylabel("Number of Records")
plt.savefig("outputs/cover_type_distribution.png")
plt.show()

# Graph 2: Elevation distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="Elevation", bins=30, kde=True)
plt.title("Elevation Distribution")
plt.savefig("outputs/elevation_distribution.png")
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")
