#This code generates a neural network model to predict the next temperature based on the previous 10 days of data.
#This is version 3, which is the current version used for all subsequent models.
#for all subsequent models, the comments will be called out with the format seen below:



#for each model, a new program file was only created if the architecture differed from the previous models.
#In cases where the architecture remained the same, the existing program file was reused while changing
#relevant parameters and settings.
#For example, the same program file was reused while adjusting for early stopping, rather than have a 
# different program for each possible combination.



#This model uses a 60-50-1 architecture for the neural network.
#It is based on the previous 10 time steps of data, of which we are using
#the 7 inputs outlined in our project, except for the time input to determine how that 
#changes the results

# ==========================
# Version 3 comment style
# ==========================

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

# ==========================
# SETTINGS
# ==========================

DATA_FILE = r"C:\Users\Tommy\CobberNeural\CobberNeural\Data Sets\Daily\Cleaned Sets\weather_cleaned_indonesia_no_temp.csv"

WINDOW_SIZE = 10

BATCH_SIZE = 32
EPOCHS = 7
LEARNING_RATE = 0.001

# ==========================
# LOAD DATA
# ==========================

df = pd.read_csv(DATA_FILE)

# ==========================
# BUILD SEQUENCES
# ==========================

X = []
y = []

for i in range(len(df) - WINDOW_SIZE):

    # Previous 10 timesteps
    window = df.iloc[
        i:i + WINDOW_SIZE
    ].values

    # Target = next temperature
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

# ==========================
# DATASET
# ==========================

X_tensor = torch.tensor(X)

y_tensor = torch.tensor(
    y
).view(-1, 1)

dataset = TensorDataset(
    X_tensor,
    y_tensor
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# ==========================
# MODEL
# 60 -> 50 -> 1
# ==========================

model = nn.Sequential(

    nn.Linear(60, 50),

    nn.ReLU(),

    nn.Linear(50, 1)

)

print(model)

# ==========================
# TRAINING SETUP
# ==========================

loss_fn = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

loss_history = []

# ==========================
# TRAIN
# ==========================

for epoch in range(EPOCHS):

    running_loss = 0

    for batch_X, batch_y in loader:

        predictions = model(
            batch_X
        )

        loss = loss_fn(
            predictions,
            batch_y
        )

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    avg_loss = (
        running_loss /
        len(loader)
    )

    loss_history.append(
        avg_loss
    )

    print(
        f"Epoch {epoch+1:3d}"
        f" | Loss = {avg_loss:.6f}"
    )

# ==========================
# SAVE MODEL
# ==========================

torch.save(
    model.state_dict(),
    "weather_model_60_50_1.pth"
)

print("\nModel Saved.")

# ==========================
# LOSS CURVE
# ==========================

plt.figure(figsize=(10,5))

plt.plot(
    loss_history
)

plt.title(
    "Training Loss"
)

plt.xlabel(
    "Epoch"
)

plt.ylabel(
    "MSE Loss"
)

plt.grid(True)

plt.show()