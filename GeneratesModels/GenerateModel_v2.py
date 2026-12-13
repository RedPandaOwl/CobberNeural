#This code generates a neural network model to predict the next temperature based on the previous data time steps.
#This is version 2, which is an updated version of the now outdated version 1.
#All subsequent models were based on version 3.

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

# Grabbing the csv file containing the cleaned daily temperature data for Indonesia.

CSV_FILE = r"C:\Users\Tommy\CobberNeural\CobberNeural\Data Sets\Daily\Cleaned Sets\indonesia_data_cleaned.csv"

BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.001

#loading the CSV file into a DataFrame

df = pd.read_csv(CSV_FILE)

#defining the inputs

X = df.iloc[:-1].values

# getting the target values (next day's temperature)

y = df["Temperature"].iloc[1:].values

# Match lengths
X = X[:len(y)]

# Convert to float32
X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.float32)

print("Input shape:", X.shape)
print("Target shape:", y.shape)

# loading out data into tensors to be used with the neural network

X_tensor = torch.tensor(X)
y_tensor = torch.tensor(y).view(-1, 1)

dataset = TensorDataset(
    X_tensor,
    y_tensor
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# defining the neural network model

model = nn.Sequential(

    nn.Linear(7, 50),

    nn.ReLU(),

    nn.Linear(50, 1)

)

# setting up the loss function and optimizer

loss_fn = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

loss_history = []

# training the neural network model

for epoch in range(EPOCHS):

    running_loss = 0.0

    for batch_X, batch_y in loader:

        prediction = model(batch_X)

        loss = loss_fn(
            prediction,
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

    loss_history.append(avg_loss)

    print(
        f"Epoch {epoch+1:3d} "
        f"Loss = {avg_loss:.6f}"
    )

# saving the trained model

torch.save(
    model.state_dict(),
    "weather_model.pth"
)

print("\nModel Saved")

# creating a plot of the training loss over epochs

plt.plot(loss_history)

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