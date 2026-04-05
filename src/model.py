import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
print("Script started...")
# -------------------------
# Load Dataset
# -------------------------
with open('data/data_source.txt', 'r') as file:
    url = file.read().strip()

print("Loading data from:", url)

df = pd.read_csv(url)
print("Data loaded:", df.shape)
# -------------------------
# Data Preprocessing
# -------------------------
df = df.dropna()

df['CTR'] = df['clicks'] / df['impressions']
df['Conversion_Rate'] = df['conversions'] / df['clicks']

df = df.replace([np.inf, -np.inf], np.nan).dropna()

# -------------------------
# Feature Selection
# -------------------------
features = ['spend', 'impressions', 'clicks']
target = 'conversions'

X = df[features]
y = df[target]

# -------------------------
# Train-Test Split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# Linear Regression
# -------------------------
lr = LinearRegression()
lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

lr_r2 = r2_score(y_test, lr_pred)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))

print("\nLinear Regression Results")
print("R2:", lr_r2)
print("RMSE:", lr_rmse)

# -------------------------
# Random Forest
# -------------------------
rf = RandomForestRegressor(random_state=42)
rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_r2 = r2_score(y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))

print("\nRandom Forest Results")
print("R2:", rf_r2)
print("RMSE:", rf_rmse)

# -------------------------
# Model Comparison Graph
# -------------------------
models = ['Linear Regression', 'Random Forest']
r2_scores = [lr_r2, rf_r2]

import os

# Create folder if not exists
os.makedirs("outputs/figures", exist_ok=True)

plt.figure()
plt.bar(models, r2_scores)
plt.xlabel('Models')
plt.ylabel('R2 Score')
plt.title('Model Comparison')

plt.savefig("outputs/figures/model_comparison.png")  
plt.close()