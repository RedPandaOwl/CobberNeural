
#This code visualizes the predictions of a neural network model for the next temperature based on the previous 10 days of data.
#This is version 2, which is based on the now outdated version 1.


import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ==========================
# SETTINGS
# ==========================

DATA_FILE = r"C:\Users\Tommy\CobberNeural\CobberNeural\Data Sets\Daily\Cleaned Sets\indonesia_data_cleaned.csv"
MODEL_FILE = r"C:\Users\Tommy\CobberNeural\Models\weather_model_early_stopping_70_50_1.pth"

# ==========================
# LOAD DATA
# ==========================

df = pd.read_csv(DATA_FILE)

# Current timestep
X = df.iloc[:-1].values

# Next timestep temperature
y = df["Temperature"].iloc[1:].values

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32)

# ==========================
# REBUILD MODEL
# ==========================

model = nn.Sequential(
    nn.Linear(7, 50),
    nn.ReLU(),
    nn.Linear(50, 1)
)

model.load_state_dict(
    torch.load(MODEL_FILE)
)

model.eval()

# ==========================
# MAKE PREDICTIONS
# ==========================

with torch.no_grad():

    predictions = model(
        torch.tensor(X)
    )

predictions = (
    predictions.numpy()
    .flatten()
)

# ==========================
# PLOT ACTUAL VS PREDICTED
# ==========================

plt.figure(figsize=(14, 6))

plt.plot(
    y[:500],
    label="Actual Temperature",
    linewidth=2
)

plt.plot(
    predictions[:500],
    label="Predicted Temperature",
    linewidth=2
)

plt.title(
    "Actual vs Predicted Temperature"
)

plt.xlabel("Time Step")
plt.ylabel("Normalized Temperature")

plt.legend()
plt.grid(True)

plt.show()

# ==========================
# ERROR PLOT
# ==========================

errors = y - predictions

plt.figure(figsize=(14, 6))

plt.plot(errors)

plt.title(
    "Prediction Error"
)

plt.xlabel("Time Step")
plt.ylabel("Actual - Predicted")

plt.grid(True)

plt.show()

# ==========================
# SCATTER PLOT
# ==========================

plt.figure(figsize=(8, 8))

plt.scatter(
    y,
    predictions,
    alpha=0.3
)

minimum = min(
    y.min(),
    predictions.min()
)

maximum = max(
    y.max(),
    predictions.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "r--"
)

plt.xlabel("Actual")
plt.ylabel("Predicted")

plt.title(
    "Prediction Quality"
)

plt.grid(True)

plt.show()

# ==========================
# RMSE
# ==========================

rmse = np.sqrt(
    np.mean(
        (y - predictions) ** 2
    )
)

print()
print("RMSE:", rmse)
print()