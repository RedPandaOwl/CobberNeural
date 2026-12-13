#This code generates a 5-hour sequence for LSTM-based precipitation prediction.
#This code was originally accessed and run in Jupyter Notebook.


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)

# 1. Load dataset
df = pd.read_csv("C:\\Users\\minht\\Documents\\Downloads\\indonesiandatamodelready.csv")
# df = pd.read_csv("C:\\Users\\minht\\Documents\\Downloads\\minnesota_model_ready.csv")  # use this line for Minnesota
df["Timestamp"] = pd.to_datetime(df["Timestamp"])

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
SEQ_LEN = 5  # 5 consecutive hours per input sequence
THRESHOLD = 0.5  # predict "rain" when probability >= THRESHOLD
OUTPUT_PNG = "lstm_probability_vs_time.png"


# 2. Create 5-hour sequences without crossing timestamp gaps or splits
def create_sequences(sub_df, seq_len=5):
    sub_df = sub_df.sort_values("Timestamp").reset_index(drop=True)
    feat_vals = sub_df[FEATURES].values.astype(np.float32)
    target_vals = sub_df[TARGET].values.astype(np.float32)
    timestamps = sub_df["Timestamp"].values

    X_list, y_list, t_list = [], [], []
    expected_span = np.timedelta64(seq_len - 1, "h")  # 4 hours across 5 consecutive readings

    for i in range(len(sub_df) - seq_len + 1):
        end_idx = i + seq_len - 1
        if timestamps[end_idx] - timestamps[i] == expected_span:
            X_list.append(feat_vals[i : end_idx + 1])     # Shape: (5, 7)
            y_list.append(target_vals[end_idx])           # Rain_Next_Hour at the 5th hour
            t_list.append(timestamps[end_idx])            # Time of the 5th hour (used for the graph)

    X = torch.tensor(np.array(X_list), dtype=torch.float32)              # (N, 5, 7)
    y = torch.tensor(np.array(y_list), dtype=torch.float32).unsqueeze(-1)  # (N, 1)
    return X, y, np.array(t_list)


X_train, y_train, _ = create_sequences(df[df["Split"] == "train"], SEQ_LEN)
X_val, y_val, _ = create_sequences(df[df["Split"] == "val"], SEQ_LEN)
X_test, y_test, t_test = create_sequences(df[df["Split"] == "test"], SEQ_LEN)

print(f"Train: {tuple(X_train.shape)} | Val: {tuple(X_val.shape)} | Test: {tuple(X_test.shape)}")

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)


# 3. Define the LSTM model
class RainLSTM(nn.Module):
    def __init__(self, input_size=7, hidden_size=32, num_layers=1, dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Outputs a single raw logit (converted to probability via torch.sigmoid)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x shape: (batch, seq_len=5, input_size=7)
        out, _ = self.lstm(x)            # (batch, 5, hidden_size)
        last_step_out = out[:, -1, :]    # Summary after reading all 5 hours
        logits = self.fc(last_step_out)  # (batch, 1)
        return logits


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RainLSTM(input_size=len(FEATURES), hidden_size=32, num_layers=2, dropout=0.2).to(device)

# BCEWithLogitsLoss combines sigmoid + binary cross-entropy for numerical stability
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


# 4. Training loop (saves the weights with the lowest validation loss)
epochs = 50
best_val_loss = float("inf")
best_state = None

for epoch in range(epochs):
    model.train()
    train_loss = 0.0
    for bx, by in train_loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        logits = model(bx)
        loss = criterion(logits, by)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * len(bx)
    train_loss /= len(X_train)

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val.to(device))
        val_loss = criterion(val_logits, y_val.to(device)).item()

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if (epoch + 1) % 5 == 0:
        print(f"Epoch [{epoch+1:02d}/{epochs}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")


# 5. Evaluate on the test split and output rain probabilities
model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    test_logits = model(X_test.to(device))
    test_probs = torch.sigmoid(test_logits).cpu().numpy().ravel()  # Probabilities in [0, 1]
    y_true = y_test.numpy().ravel()

preds = (test_probs >= THRESHOLD).astype(int)

print(f"\n--- Test Set Evaluation (threshold = {THRESHOLD}) ---")
print(f"ROC-AUC:     {roc_auc_score(y_true, test_probs):.4f}")
print(f"PR-AUC:      {average_precision_score(y_true, test_probs):.4f}")
print(f"Brier Score: {brier_score_loss(y_true, test_probs):.4f}")
print(f"Precision:   {precision_score(y_true, preds, zero_division=0):.4f}")
print(f"Recall:      {recall_score(y_true, preds):.4f}")
print(f"F1 Score:    {f1_score(y_true, preds):.4f}")


# 6. Graph: predicted probability vs time, with actual rain marked
d = pd.DataFrame({"Timestamp": t_test, "Actual": y_true, "Prob": test_probs, "Pred": preds})

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(d.Timestamp, d.Prob, color="#4C72B0", lw=0.8, label="Predicted rain probability")
ax.axhline(THRESHOLD, color="gray", ls="--", lw=1, label=f"{THRESHOLD} threshold")

actual_rain = d[d.Actual == 1]
ax.scatter(actual_rain.Timestamp, np.full(len(actual_rain), 1.04), color="#C44E52", s=18,
           marker="|", label=f"Actual rain next hour ({len(actual_rain)})")

hits = d[(d.Actual == 1) & (d.Pred == 1)]
missed = d[(d.Actual == 1) & (d.Pred == 0)]
false_alarms = d[(d.Actual == 0) & (d.Pred == 1)]
ax.scatter(hits.Timestamp, hits.Prob, color="#2CA02C", s=30, label=f"Hit ({len(hits)})", zorder=3)
ax.scatter(missed.Timestamp, missed.Prob, color="#FF7F0E", s=18, marker="x",
           label=f"Missed ({len(missed)})", zorder=3)
ax.scatter(false_alarms.Timestamp, false_alarms.Prob, color="black", s=30, marker="s",
           label=f"False alarm ({len(false_alarms)})", zorder=3)

ax.set_ylim(-0.03, 1.1)
ax.set_ylabel("Probability")
ax.set_xlabel("Time")
ax.set_title("LSTM 2x32 (5-hr window): predicted probability vs actual rain (test set)")
ax.legend(loc="upper right", ncol=3, fontsize=8, framealpha=0.9)
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(OUTPUT_PNG, dpi=150)
print(f"\nSaved graph to {OUTPUT_PNG}")
plt.show()
