import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# 1. Load the logistics dataset
df = pd.read_csv("logistics_data.csv")

print("Original Dataset:")
print(df)

# 2. Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 3. Check for duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 4. Handle missing values
numeric_columns = [
    "Distance_KM",
    "Delivery_Time_Min",
    "Delay_Min",
    "Fuel_Cost"
]

df[numeric_columns] = df[numeric_columns].fillna(
    df[numeric_columns].median()
)

# 5. Detect outliers using IQR
print("\nOutlier Detection:")

for column in numeric_columns:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    ]

    print(column, ":", len(outliers), "outliers")

# 6. Normalize numerical columns
scaler = MinMaxScaler()

df[numeric_columns] = scaler.fit_transform(
    df[numeric_columns]
)

print("\nCleaned and Normalized Dataset:")
print(df)

# 7. Save the cleaned dataset
df.to_csv("logistics_data_cleaned.csv", index=False)

print("\nCleaned dataset saved as logistics_data_cleaned.csv")