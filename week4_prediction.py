import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Create output folders
os.makedirs("charts", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Load original dataset
data = pd.read_csv("logistics_data.csv")

print("Dataset:")
print(data)

print("\nDataset shape:")
print(data.shape)

# Features and target
features = [
    "Distance_KM",
    "Delay_Min",
    "Fuel_Cost"
]

target = "Delivery_Time_Min"

X = data[features]
y = data[target]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Linear Regression
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

linear_predictions = linear_model.predict(X_test)

# Random Forest
random_forest = RandomForestRegressor(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

random_forest.fit(X_train, y_train)

rf_predictions = random_forest.predict(X_test)

# Evaluation function
def evaluate_model(actual, predicted, model_name):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    print("\n" + model_name)
    print("-" * 40)
    print("MAE :", mae)
    print("RMSE:", rmse)
    print("R²  :", r2)

    return mae, rmse, r2


# Evaluate models
lr_mae, lr_rmse, lr_r2 = evaluate_model(
    y_test,
    linear_predictions,
    "Linear Regression"
)

rf_mae, rf_rmse, rf_r2 = evaluate_model(
    y_test,
    rf_predictions,
    "Random Forest"
)

# Model comparison
comparison = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Random Forest"
    ],
    "MAE": [
        lr_mae,
        rf_mae
    ],
    "RMSE": [
        lr_rmse,
        rf_rmse
    ],
    "R2_Score": [
        lr_r2,
        rf_r2
    ]
})

print("\nMODEL COMPARISON")
print(comparison)

comparison.to_csv(
    "results/model_comparison.csv",
    index=False
)

# Select best model
if rf_rmse < lr_rmse:
    best_model = random_forest
    best_predictions = rf_predictions
    best_model_name = "Random Forest"
    best_mae = rf_mae
    best_rmse = rf_rmse
    best_r2 = rf_r2
else:
    best_model = linear_model
    best_predictions = linear_predictions
    best_model_name = "Linear Regression"
    best_mae = lr_mae
    best_rmse = lr_rmse
    best_r2 = lr_r2

print("\nBEST MODEL")
print("Model:", best_model_name)
print("MAE:", best_mae)
print("RMSE:", best_rmse)
print("R²:", best_r2)

# Cross-validation
if len(data) >= 5:

    cv = min(5, len(data))

    cv_scores = cross_val_score(
        linear_model,
        X,
        y,
        cv=cv,
        scoring="neg_mean_squared_error"
    )

    cv_rmse = np.sqrt(-cv_scores)

    print("\nCross-Validation RMSE:")
    print(cv_rmse)

    print(
        "Average CV RMSE:",
        cv_rmse.mean()
    )

# Prediction results
prediction_results = pd.DataFrame({
    "Actual_Delivery_Time": y_test.values,
    "Predicted_Delivery_Time": best_predictions,
    "Prediction_Error":
        y_test.values - best_predictions
})

print("\nACTUAL VS PREDICTED")
print(prediction_results)

prediction_results.to_csv(
    "results/prediction_results.csv",
    index=False
)

# Actual vs predicted graph
plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    best_predictions,
    s=70
)

minimum = min(
    y_test.min(),
    best_predictions.min()
)

maximum = max(
    y_test.max(),
    best_predictions.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual Delivery Time (Minutes)")
plt.ylabel("Predicted Delivery Time (Minutes)")
plt.title(
    "Actual vs Predicted Delivery Time - "
    + best_model_name
)

plt.tight_layout()

plt.savefig(
    "charts/week4_actual_vs_predicted.png",
    dpi=300
)

plt.show()

# Prediction error graph
errors = y_test.values - best_predictions

plt.figure(figsize=(8, 5))

plt.scatter(
    best_predictions,
    errors,
    s=70
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel("Predicted Delivery Time (Minutes)")
plt.ylabel("Prediction Error")
plt.title("Prediction Error Analysis")

plt.tight_layout()

plt.savefig(
    "charts/week4_prediction_error.png",
    dpi=300
)

plt.show()

# Linear regression coefficients
coefficients = pd.DataFrame({
    "Feature": features,
    "Coefficient": linear_model.coef_
})

print("\nLINEAR REGRESSION COEFFICIENTS")
print(coefficients)

coefficients.to_csv(
    "results/feature_coefficients.csv",
    index=False
)

plt.figure(figsize=(8, 5))

plt.bar(
    coefficients["Feature"],
    coefficients["Coefficient"]
)

plt.xlabel("Features")
plt.ylabel("Regression Coefficient")
plt.title("Feature Coefficients")

plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig(
    "charts/week4_feature_coefficients.png",
    dpi=300
)

plt.show()

# Random Forest feature importance
importance = pd.DataFrame({
    "Feature": features,
    "Importance": random_forest.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nRANDOM FOREST FEATURE IMPORTANCE")
print(importance)

importance.to_csv(
    "results/feature_importance.csv",
    index=False
)

plt.figure(figsize=(8, 5))

plt.bar(
    importance["Feature"],
    importance["Importance"]
)

plt.xlabel("Features")
plt.ylabel("Importance")
plt.title("Feature Importance")

plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig(
    "charts/week4_feature_importance.png",
    dpi=300
)

plt.show()

# Optimization scenarios
baseline = pd.DataFrame({
    "Distance_KM": [data["Distance_KM"].mean()],
    "Delay_Min": [data["Delay_Min"].mean()],
    "Fuel_Cost": [data["Fuel_Cost"].mean()]
})

distance_reduction = baseline.copy()
distance_reduction["Distance_KM"] *= 0.90

delay_reduction = baseline.copy()
delay_reduction["Delay_Min"] *= 0.80

combined_improvement = baseline.copy()
combined_improvement["Distance_KM"] *= 0.90
combined_improvement["Delay_Min"] *= 0.80

baseline_prediction = best_model.predict(baseline)[0]
distance_prediction = best_model.predict(distance_reduction)[0]
delay_prediction = best_model.predict(delay_reduction)[0]
combined_prediction = best_model.predict(combined_improvement)[0]

optimization_results = pd.DataFrame({
    "Scenario": [
        "Baseline",
        "10% Distance Reduction",
        "20% Delay Reduction",
        "10% Distance + 20% Delay Reduction"
    ],
    "Predicted_Delivery_Time": [
        baseline_prediction,
        distance_prediction,
        delay_prediction,
        combined_prediction
    ]
})

print("\nOPTIMIZATION SCENARIOS")
print(optimization_results)

optimization_results.to_csv(
    "results/optimization_scenarios.csv",
    index=False
)

plt.figure(figsize=(10, 5))

plt.bar(
    optimization_results["Scenario"],
    optimization_results["Predicted_Delivery_Time"]
)

plt.xlabel("Optimization Scenario")
plt.ylabel("Predicted Delivery Time (Minutes)")
plt.title("Logistics Optimization Scenario Analysis")

plt.xticks(
    rotation=20,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    "charts/week4_optimization_scenarios.png",
    dpi=300
)

plt.show()

print("\nWEEK 4 COMPLETED SUCCESSFULLY")