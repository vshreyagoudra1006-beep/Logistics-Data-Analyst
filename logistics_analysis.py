import pandas as pd

# Load the logistics dataset
data = pd.read_csv("logistics_data.csv")

# Display the data
print("Logistics Delivery Data:")
print(data)

# Calculate KPIs
average_delivery_time = data["Delivery_Time_Min"].mean()
average_delay = data["Delay_Min"].mean()
total_fuel_cost = data["Fuel_Cost"].sum()

# Find the longest delivery route
longest_route = data.loc[data["Distance_KM"].idxmax()]

# Display results
print("\n--- Logistics KPIs ---")

print("Average Delivery Time:",
      round(average_delivery_time, 2), "minutes")

print("Average Delay:",
      round(average_delay, 2), "minutes")

print("Total Fuel Cost:",
      total_fuel_cost)

print("Longest Delivery Route:",
      longest_route["Delivery_ID"],
      "-", longest_route["Distance_KM"], "KM")
import matplotlib.pyplot as plt

# Chart 1: Distance vs Delivery Time
plt.figure(figsize=(8, 5))
plt.scatter(data["Distance_KM"], data["Delivery_Time_Min"])
plt.xlabel("Distance (KM)")
plt.ylabel("Delivery Time (Minutes)")
plt.title("Distance vs Delivery Time")
plt.grid(True)
plt.savefig("charts/distance_vs_delivery_time.png")
plt.show()

# Chart 2: Delivery Delay
plt.figure(figsize=(8, 5))
plt.bar(data["Delivery_ID"], data["Delay_Min"])
plt.xlabel("Delivery ID")
plt.ylabel("Delay (Minutes)")
plt.title("Delivery Delay by Delivery")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("charts/delivery_delays.png")
plt.show()

# Chart 3: Fuel Cost
plt.figure(figsize=(8, 5))
plt.bar(data["Delivery_ID"], data["Fuel_Cost"])
plt.xlabel("Delivery ID")
plt.ylabel("Fuel Cost")
plt.title("Fuel Cost by Delivery")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("charts/fuel_cost.png")
plt.show()  