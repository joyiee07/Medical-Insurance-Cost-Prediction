import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =====================================
# 1. Load Dataset
# =====================================

df = pd.read_csv("insurance.csv")

print("========== FIRST 5 ROWS ==========")
print(df.head())

print("\n========== DATA INFORMATION ==========")
print(df.info())

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# =====================================
# 2. Handle Missing Values
# =====================================

df = df.fillna(df.mode().iloc[0])

# =====================================
# 3. Encode Categorical Columns
# =====================================

encoder = LabelEncoder()

df["sex"] = encoder.fit_transform(df["sex"])
df["smoker"] = encoder.fit_transform(df["smoker"])
df["region"] = encoder.fit_transform(df["region"])

# =====================================
# 4. Feature Selection
# =====================================

X = df.drop("charges", axis=1)
y = df["charges"]

print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget:")
print("charges")

# =====================================
# 5. Train-Test Split
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples :", len(X_test))

# =====================================
# 6. Train Model
# =====================================

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# =====================================
# 7. Prediction
# =====================================

y_pred = model.predict(X_test)

# =====================================
# 8. Evaluation
# =====================================

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n===================================")
print("MODEL PERFORMANCE")
print("===================================")

print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.4f}")

# =====================================
# 9. Save Model
# =====================================

joblib.dump(model, "insurance_model.pkl")

print("\nModel saved successfully as insurance_model.pkl")