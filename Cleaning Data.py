# =========================================
# STEP 1: Import Required Libraries
# =========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================================
# STEP 2: Load the Dataset
# =========================================
df = pd.read_csv("AB_NYC_2019.csv")

print("Initial Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

# =========================================
# STEP 3: Data Integrity Checks
# =========================================
print("\nDataset Info:")
df.info()

print("\nMissing Values Count:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# =========================================
# STEP 4: Missing Data Handling
# Strategy:
# - Numerical columns → Median
# - Categorical columns → Mode
# =========================================
for col in df.columns:
    if df[col].dtype in ['int64', 'float64']:
        df[col] = df[col].fillna(df[col].median())
    else:
        df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing Values After Handling:")
print(df.isnull().sum())

# =========================================
# STEP 5: Duplicate Removal
# =========================================
duplicates_before = df.duplicated().sum()
df = df.drop_duplicates()
duplicates_after = df.duplicated().sum()

print("\nDuplicates before removal:", duplicates_before)
print("Duplicates after removal:", duplicates_after)
print("Dataset Shape after Duplicate Removal:", df.shape)

# =========================================
# STEP 6: Standardization
# - Text columns → lowercase & strip
# - Numerical columns → non-negative
# =========================================
text_columns = df.select_dtypes(include='object').columns

for col in text_columns:
    df[col] = df[col].str.lower().str.strip()

df['price'] = df['price'].abs()
df['minimum_nights'] = df['minimum_nights'].abs()

print("\nStandardization completed.")

# =========================================
# STEP 7: Outlier Detection (IQR Method)
# Applied on 'price' column
# =========================================
Q1 = df['price'].quantile(0.25)
Q3 = df['price'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = df[(df['price'] < lower_bound) | (df['price'] > upper_bound)]
print("\nNumber of Price Outliers Detected:", outliers.shape[0])

# Remove outliers
df = df[(df['price'] >= lower_bound) & (df['price'] <= upper_bound)]

print("Dataset Shape after Outlier Removal:", df.shape)

# =========================================
# STEP 8: Visualization – Boxplot
# =========================================
plt.figure()
plt.boxplot(df['price'])
plt.title("Price Distribution After Outlier Removal")
plt.ylabel("Price")
plt.show()

# =========================================
# STEP 9: Final Clean Dataset Summary
# =========================================
print("\nFinal Clean Dataset Info:")
df.info()

print("\nFinal Statistical Summary:")
print(df.describe())

# =========================================
# STEP 10: Save Cleaned Dataset (Optional)
# =========================================
df.to_csv("AB_NYC_2019_CLEANED.csv", index=False)
print("\nCleaned dataset saved as 'AB_NYC_2019_CLEANED.csv'")
