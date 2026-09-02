import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("logistics_data_cleaned.csv")

# Display dataset
print("Dataset:")
print(df)

# Basic information
print("\nDataset Information:")
print(df.info())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Correlation
print("\nCorrelation Matrix:")
print(df.corr(numeric_only=True))

# 1. Delivery Delay Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Delay_Min"], bins=5, kde=True)
plt.title("Distribution of Delivery Delays")
plt.xlabel("Delay (Minutes)")
plt.ylabel("Number of Deliveries")
plt.savefig("charts/week3_delay_distribution.png")
plt.show()

# 2. Distance vs Delivery Time
plt.figure(figsize=(8, 5))
sns.scatterplot(
    x=df["Distance_KM"],
    y=df["Delivery_Time_Min"]
)
plt.title("Distance vs Delivery Time")
plt.xlabel("Distance (KM)")
plt.ylabel("Delivery Time (Minutes)")
plt.savefig("charts/week3_distance_delivery.png")
plt.show()

# 3. Distance vs Fuel Cost
plt.figure(figsize=(8, 5))
sns.scatterplot(
    x=df["Distance_KM"],
    y=df["Fuel_Cost"]
)
plt.title("Distance vs Fuel Cost")
plt.xlabel("Distance (KM)")
plt.ylabel("Fuel Cost")
plt.savefig("charts/week3_distance_fuel.png")
plt.show()

# 4. Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm"
)
plt.title("Correlation Heatmap")
plt.savefig("charts/week3_correlation_heatmap.png")
plt.show()

print("\nWeek 3 analysis completed successfully!")