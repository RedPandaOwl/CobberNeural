#This code generates a neural network model to predict the next hour's precipitation based on 7 inputs in the previous time step.
#This code was originally accessed and run in Jupyter Notebook.
#This code generates a 7-25-25-1 MLP model for precipitation prediction.

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset
 
# ---- Settings: change these ----
# Use the Minnesota file or the Indonesian file:
CSV_PATH = "C:\\Users\\minht\\Documents\\Downloads\\minnesota_model_ready.csv"
# CSV_PATH = "C:\\Users\\minht\\Documents\\Downloads\\indonesiandatamodelready.csv"
THRESHOLD = 0.5          # predict "rain" when probability >= THRESHOLD
OUTPUT_PNG = "model_A_probability_vs_time.png"
 
FEATURES = [
    "Time",
    "Temperature_F",
    "Humidity_pct",
    "DewPoint_F",
    "Pressure_inHg",
    "WindSpeed_mph",
    "Precip_in_hr",
]
TARGET = "Rain_Next_Hour"
EPOCHS = 25
BATCH_SIZE = 64
LR = 1e-3
 
torch.manual_seed(42)
np.random.seed(42)
 
# 1. Load data (one row = one hour = one input, no 5-hour window)
df = pd.read_csv(CSV_PATH)
df["Timestamp"] = pd.to_datetime(df["Timestamp"])
 
 
def get_split(name):
    sub = df[df["Split"] == name].sort_values("Timestamp").reset_index(drop=True)
    X = torch.tensor(sub[FEATURES].values.astype(np.float32))              # (N, 7)
    y = torch.tensor(sub[TARGET].values.astype(np.float32)).unsqueeze(-1)  # (N, 1)
    return X, y, sub["Timestamp"].values
 
 
X_train, y_train, _ = get_split("train")
X_val, y_val, _ = get_split("val")
X_test, y_test, t_test = get_split("test")
print(f"Train: {tuple(X_train.shape)} | Val: {tuple(X_val.shape)} | Test: {tuple(X_test.shape)}")
 
# 2. Model A: 7 inputs -> 50 hidden units -> 1 output  (451 parameters)
model = nn.Sequential(
    nn.Linear(7, 50),
    nn.ReLU(),
    nn.Linear(50, 1),  # raw logit; sigmoid is applied later to get a probability
)
print(f"Parameters: {sum(p.numel() for p in model.parameters())}")
 
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
 
# 3. Train (keep the weights with the lowest validation loss)
best_val_loss = float("inf")
best_state = None
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    for bx, by in loader:
        optimizer.zero_grad()
        loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * len(bx)
    train_loss /= len(X_train)
 
    model.eval()
    with torch.no_grad():
        val_loss = criterion(model(X_val), y_val).item()
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if (epoch + 1) % 5 == 0:
        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
 
# 4. Test
model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    probs = torch.sigmoid(model(X_test)).numpy().ravel()
y_true = y_test.numpy().ravel()
preds = (probs >= THRESHOLD).astype(int)
 
print(f"\n--- Test Set Evaluation (threshold = {THRESHOLD}) ---")
print(f"ROC-AUC:     {roc_auc_score(y_true, probs):.4f}")
print(f"PR-AUC:      {average_precision_score(y_true, probs):.4f}")
print(f"Brier Score: {brier_score_loss(y_true, probs):.4f}")
print(f"Accuracy:    {accuracy_score(y_true, preds):.4f}")
print(f"Precision:   {precision_score(y_true, preds, zero_division=0):.4f}")
print(f"Recall:      {recall_score(y_true, preds):.4f}")
print(f"F1 Score:    {f1_score(y_true, preds):.4f}")
print("Confusion matrix [[TN FP] [FN TP]]:")
print(confusion_matrix(y_true, preds))
 
# 5. Graph: predicted probability vs time, with actual rain marked
d = pd.DataFrame({"Timestamp": t_test, "Actual": y_true, "Prob": probs, "Pred": preds})
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(d.Timestamp, d.Prob, color="#4C72B0", lw=0.8, label="Predicted rain probability")
ax.axhline(THRESHOLD, color="gray", ls="--", lw=1, label=f"{THRESHOLD} threshold")
act = d[d.Actual == 1]
ax.scatter(act.Timestamp, np.full(len(act), 1.04), color="#C44E52", s=18, marker="|",
           label=f"Actual rain next hour ({len(act)})")
hit = d[(d.Actual == 1) & (d.Pred == 1)]
miss = d[(d.Actual == 1) & (d.Pred == 0)]
fa = d[(d.Actual == 0) & (d.Pred == 1)]
ax.scatter(hit.Timestamp, hit.Prob, color="#2CA02C", s=30, label=f"Hit ({len(hit)})", zorder=3)
ax.scatter(miss.Timestamp, miss.Prob, color="#FF7F0E", s=18, marker="x", label=f"Missed ({len(miss)})", zorder=3)
ax.scatter(fa.Timestamp, fa.Prob, color="black", s=30, marker="s", label=f"False alarm ({len(fa)})", zorder=3)
ax.set_ylim(-0.03, 1.1)
ax.set_ylabel("Probability")
ax.set_xlabel("Time")
ax.set_title("Model A (MLP 7-50-1): predicted probability vs actual rain (test set)")
ax.legend(loc="upper right", ncol=3, fontsize=8, framealpha=0.9)
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(OUTPUT_PNG, dpi=150)
print(f"\nSaved graph to {OUTPUT_PNG}")
plt.show()