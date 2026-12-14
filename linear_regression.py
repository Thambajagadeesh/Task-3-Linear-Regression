import pandas as pd

df = pd.read_csv("dataset/Housing.csv")

print("\nFirst Five Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())
print("\n========== DATA PREPROCESSING ==========")

print("Shape Before Cleaning:", df.shape)

df = df.drop_duplicates()

df = df.dropna()

df = df[
    (df["price"] > 0) &
    (df["area"] > 0)
].copy()

print("\nShape After Cleaning:", df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum())

print("\nRemaining Duplicate Records:")
print(df.duplicated().sum())

print("\nCategorical Columns:")
print(df.select_dtypes(include=["object", "string"]).columns)

print("\nData Preprocessing Completed Successfully!")
print("\n========== CATEGORICAL ENCODING ==========")

binary_columns = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea"
]

for column in binary_columns:
    df[column] = df[column].map({
        "yes": 1,
        "no": 0
    })

df = pd.get_dummies(
    df,
    columns=["furnishingstatus"],
    drop_first=True,
    dtype=int
)

print("\nEncoded Dataset:")
print(df.head())

print("\nDataset Shape After Encoding:")
print(df.shape)

print("\nData Types After Encoding:")
print(df.dtypes)

print("\nMissing Values After Encoding:")
print(df.isnull().sum())

print("\nCategorical Encoding Completed Successfully!")
print("\n========== FEATURE AND TARGET SELECTION ==========")

X_simple = df[["area"]]

X_multiple = df.drop(columns=["price"])

y = df["price"]

print("\nSimple Regression Features:")
print(X_simple.head())

print("\nMultiple Regression Features:")
print(X_multiple.head())

print("\nTarget Variable:")
print(y.head())

print("\nSimple Regression Feature Shape:")
print(X_simple.shape)

print("\nMultiple Regression Feature Shape:")
print(X_multiple.shape)

print("\nTarget Variable Shape:")
print(y.shape)

print("\nFeature and Target Selection Completed!")
from sklearn.model_selection import train_test_split

from sklearn.model_selection import train_test_split

print("\n========== TRAIN-TEST SPLIT ==========")

X_multiple_train, X_multiple_test, y_train, y_test = train_test_split(
    X_multiple,
    y,
    test_size=0.2,
    random_state=42
)

X_simple_train = X_multiple_train[["area"]]
X_simple_test = X_multiple_test[["area"]]

print("\nSimple Linear Regression:")
print("Training Features:", X_simple_train.shape)
print("Testing Features:", X_simple_test.shape)

print("\nMultiple Linear Regression:")
print("Training Features:", X_multiple_train.shape)
print("Testing Features:", X_multiple_test.shape)

print("\nTarget Variables:")
print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

print("\nTrain-Test Split Completed Successfully!")
from sklearn.linear_model import LinearRegression

print("\n========== SIMPLE LINEAR REGRESSION ==========")

simple_model = LinearRegression()

simple_model.fit(X_simple_train, y_train)

y_pred_simple = simple_model.predict(X_simple_test)

print("\nModel Coefficient:")
print(simple_model.coef_)

print("\nModel Intercept:")
print(simple_model.intercept_)

simple_results = pd.DataFrame({
    "Area": X_simple_test["area"].values,
    "Actual Price": y_test.values,
    "Predicted Price": y_pred_simple
})

print("\nActual vs Predicted Prices:")
print(simple_results.head(10))

print("\nSimple Linear Regression Completed Successfully!")
print("\n========== MULTIPLE LINEAR REGRESSION ==========")

multiple_model = LinearRegression()

multiple_model.fit(X_multiple_train, y_train)

y_pred_multiple = multiple_model.predict(X_multiple_test)

print("\nModel Intercept:")
print(multiple_model.intercept_)

coefficients = pd.DataFrame({
    "Feature": X_multiple_train.columns,
    "Coefficient": multiple_model.coef_
})

print("\nFeature Coefficients:")
print(coefficients)

multiple_results = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred_multiple
})

print("\nActual vs Predicted Prices:")
print(multiple_results.head(10))

print("\nMultiple Linear Regression Completed Successfully!")
import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

print("\n========== MODEL EVALUATION ==========")

simple_mae = mean_absolute_error(y_test, y_pred_simple)
simple_mse = mean_squared_error(y_test, y_pred_simple)
simple_rmse = np.sqrt(simple_mse)
simple_r2 = r2_score(y_test, y_pred_simple)

multiple_mae = mean_absolute_error(y_test, y_pred_multiple)
multiple_mse = mean_squared_error(y_test, y_pred_multiple)
multiple_rmse = np.sqrt(multiple_mse)
multiple_r2 = r2_score(y_test, y_pred_multiple)

evaluation_results = pd.DataFrame({
    "Metric": ["MAE", "MSE", "RMSE", "R2 Score"],
    "Simple Regression": [
        simple_mae,
        simple_mse,
        simple_rmse,
        simple_r2
    ],
    "Multiple Regression": [
        multiple_mae,
        multiple_mse,
        multiple_rmse,
        multiple_r2
    ]
})

print("\nModel Performance Comparison:")

print(evaluation_results.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

print("\nModel Evaluation Completed Successfully!")
import matplotlib.pyplot as plt
import os

print("\n========== REGRESSION VISUALIZATION ==========")

os.makedirs("visualizations", exist_ok=True)

# 1. Simple Linear Regression Line

plt.figure(figsize=(10, 6))

plt.scatter(
    X_simple_test["area"],
    y_test,
    color="royalblue",
    alpha=0.6,
    label="Actual Prices"
)

plt.plot(
    X_simple_test["area"],
    y_pred_simple,
    color="red",
    linewidth=2,
    label="Regression Line"
)

plt.xlabel("House Area")
plt.ylabel("House Price")
plt.title("Simple Linear Regression")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("visualizations/simple_regression.png", dpi=300)
plt.close()


# 2. Actual vs Predicted Prices

plt.figure(figsize=(10, 6))

plt.scatter(
    y_test,
    y_pred_multiple,
    color="royalblue",
    alpha=0.6
)

minimum = min(y_test.min(), y_pred_multiple.min())
maximum = max(y_test.max(), y_pred_multiple.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    color="red",
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Multiple Regression: Actual vs Predicted")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("visualizations/actual_vs_predicted.png", dpi=300)
plt.close()


# 3. Residual Plot

residuals = y_test - y_pred_multiple

plt.figure(figsize=(10, 6))

plt.scatter(
    y_pred_multiple,
    residuals,
    color="purple",
    alpha=0.6
)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.xlabel("Predicted Price")
plt.ylabel("Residuals")
plt.title("Multiple Linear Regression Residual Plot")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("visualizations/residual_plot.png", dpi=300)
plt.close()


# 4. Model Performance Comparison

plt.figure(figsize=(8, 6))

bars = plt.bar(
    ["Simple Regression", "Multiple Regression"],
    [simple_r2, multiple_r2],
    color=["royalblue", "seagreen"]
)

plt.bar_label(bars, fmt="%.4f", padding=3)
plt.axhline(0, color="black", linewidth=0.8)
plt.ylabel("R2 Score")
plt.title("Linear Regression Model Comparison")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("visualizations/model_comparison.png", dpi=300)
plt.close()

print("\nAll Visualizations Saved Successfully!")
print("\n========== COEFFICIENT INTERPRETATION ==========")

print("\nSimple Linear Regression Equation:")

print(
    f"Price = {simple_model.intercept_:.2f} "
    f"+ ({simple_model.coef_[0]:.2f} * Area)"
)

print("\nMultiple Linear Regression Coefficients:")

for feature, coefficient in zip(
    X_multiple_train.columns,
    multiple_model.coef_
):
    print(f"{feature}: {coefficient:.2f}")

print("\n========== FINAL MODEL COMPARISON ==========")

print(f"Simple Regression R2: {simple_r2:.4f}")
print(f"Multiple Regression R2: {multiple_r2:.4f}")

if multiple_r2 > simple_r2:
    best_model = "Multiple Linear Regression"
elif simple_r2 > multiple_r2:
    best_model = "Simple Linear Regression"
else:
    best_model = "Both models have equal R2 scores"

print(f"\nBest Model Based on R2: {best_model}")

os.makedirs("results", exist_ok=True)

evaluation_results.to_csv(
    "results/model_evaluation.csv",
    index=False
)

coefficients.to_csv(
    "results/feature_coefficients.csv",
    index=False
)

simple_results.to_csv(
    "results/simple_predictions.csv",
    index=False
)

multiple_results.to_csv(
    "results/multiple_predictions.csv",
    index=False
)

print("\nAll Results Exported Successfully!")
print("\nLINEAR REGRESSION PROJECT EXECUTION COMPLETED!")