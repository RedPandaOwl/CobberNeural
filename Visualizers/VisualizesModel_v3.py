
#This code visualizes the predictions of a neural network model.
#Version 3 was modified to support all of the different architectures that were used
#for this project.

import pandas as pd
import numpy as np
import torch

import torch.nn as nn
import matplotlib.pyplot as plt

# ===================================
# SETTINGS
# ===================================

DATA_FILE = r"C:\Users\Tommy\CobberNeural\CobberNeural\Data Sets\Daily\Cleaned Sets\minnesota_data_cleaned.csv"
MODEL_FILE = r"C:\Users\Tommy\CobberNeural\Models\weather_model_70_20_1.pth"

WINDOW_SIZE = 10

# ===================================
# LOAD DATA
# ===================================

df = pd.read_csv(DATA_FILE)

# ===================================
# BUILD SEQUENCES
# ===================================

X = []
y = []

for i in range(len(df) - WINDOW_SIZE):

    window = df.iloc[
        i:i + WINDOW_SIZE
    ].values

    target = df.iloc[
        i + WINDOW_SIZE
    ]["Temperature"]

    X.append(
        window.flatten()
    )

    y.append(target)

X = np.array(
    X,
    dtype=np.float32
)

y = np.array(
    y,
    dtype=np.float32
)

print("X Shape:", X.shape)
print("y Shape:", y.shape)

# ===================================
# REBUILD MODEL
# ===================================

model = nn.Sequential(

    nn.Linear(70, 20),
    nn.ReLU(),
    nn.Linear(20, 1),

)

# ===================================
# LOAD WEIGHTS
# ===================================

model.load_state_dict(
    torch.load(MODEL_FILE)
)

model.eval()

# ===================================
# PREDICT
# ===================================

with torch.no_grad():

    predictions = model(
        torch.tensor(X)
    )

predictions = (
    predictions
    .numpy()
    .flatten()
)

# ===================================
# DEBUG INFO
# ===================================

print("\nFirst 10 Actual:")
print(y[:10])

print("\nFirst 10 Predicted:")
print(predictions[:10])

rmse = np.sqrt(
    np.mean(
        (y - predictions)**2
    )
)

print("\nRMSE:")
print(rmse)

# ===================================
# PLOT 1
# ACTUAL VS PREDICTED
# ===================================

plt.figure(figsize=(14,6))

plt.plot(
    y[:500],
    color="blue",
    linewidth=3,
    label="Actual"
)

plt.plot(
    predictions[:500],
    color="red",
    linestyle="--",
    linewidth=2,
    label="Predicted"
)

plt.title(
    "70-50-50-1 Model\nActual vs Predicted Temperature"
)

plt.xlabel("Time Step")
plt.ylabel("Temperature")

plt.legend()

plt.grid(True)

# ===================================
# PLOT 2
# ERROR
# ===================================

errors = y - predictions

plt.figure(figsize=(14,6))

plt.plot(
    errors
)

plt.title(
    "Prediction Error"
)

plt.xlabel("Time Step")
plt.ylabel("Actual - Predicted")

plt.grid(True)

# ===================================
# PLOT 3
# SCATTER
# ===================================

plt.figure(figsize=(8,8))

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

plt.xlabel("Actual Temperature")
plt.ylabel("Predicted Temperature")

plt.title(
    "Prediction Quality"
)

plt.grid(True)

# ===================================
# PLOT 4
# PREDICTIONS ONLY
# ===================================

plt.figure(figsize=(14,6))

plt.plot(
    predictions[:500],
    color="red"
)

plt.title(
    "Predictions Only"
)

plt.xlabel("Time Step")
plt.ylabel("Predicted Temperature")

plt.grid(True)

plt.show()