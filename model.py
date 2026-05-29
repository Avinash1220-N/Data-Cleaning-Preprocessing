# =============================
# Task 1: Data Cleaning & Preprocessing
# AIML Internship - Elevate Labs
# =============================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler

DATASET_PATH = "archive/marketing_campaign.csv"
OUTPUT_PATH = "cleaned_dataset.csv"

# -------------------------------
# 1. Load Dataset
# -------------------------------

df = pd.read_csv(DATASET_PATH, sep="\t", encoding="latin1")

print("First 5 Rows of Dataset:")
print(df.head())

# -------------------------------
# 2. Explore Dataset
# -------------------------------

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe(include="all"))

# -------------------------------
# 3. Handle Missing Values
# -------------------------------

numerical_cols = df.select_dtypes(include=np.number).columns.tolist()
categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()

for col in numerical_cols:
    df[col] = df[col].fillna(df[col].median())

for col in categorical_cols:
    mode_values = df[col].mode(dropna=True)
    if not mode_values.empty:
        df[col] = df[col].fillna(mode_values.iloc[0])

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# -------------------------------
# 4. Encode Categorical Features
# -------------------------------

label_encoder = LabelEncoder()
encoded_columns = []

for col in categorical_cols:
    df[col] = label_encoder.fit_transform(df[col].astype(str))
    encoded_columns.append(col)

print("\nDataset After Encoding:")
print(df.head())

# -------------------------------
# 5. Normalize / Standardize Data
# -------------------------------

scaler = StandardScaler()

if numerical_cols:
    df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

print("\nDataset After Scaling:")
print(df.head())

# -------------------------------
# 6. Visualize Outliers
# -------------------------------

plt.figure(figsize=(15, 8))
for i, col in enumerate(numerical_cols[:6], 1):
    plt.subplot(2, 3, i)
    plt.boxplot(df[col].dropna(), vert=True)
    plt.title(col)
plt.tight_layout()
plt.show()

# -------------------------------
# 7. Remove Outliers Using IQR
# -------------------------------

for col in numerical_cols:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]

print("\nDataset Shape After Removing Outliers:")
print(df.shape)

# -------------------------------
# 8. Save Cleaned Dataset
# -------------------------------

df.to_csv(OUTPUT_PATH, index=False)

print("\nData Cleaning & Preprocessing Completed Successfully!")
print(f"Cleaned dataset saved as '{OUTPUT_PATH}'")
