"""
VIRIBIOTECH -- LSTM Training Script (SageMaker GPU)
Run this on a SageMaker notebook with GPU instance (ml.g4dn.xlarge or ml.g5.xlarge).

Steps:
  1. Upload data/training_data.csv to S3
  2. Open this script in SageMaker notebook (or convert to .ipynb)
  3. Run all cells
  4. Model artifacts saved to s3://viribiotech-hackathon/models/lstm_best.pt
"""

# ============================================================
# CELL 1 -- Setup
# ============================================================
import subprocess
subprocess.run(["pip", "install", "torch", "scikit-learn", "joblib", "pandas", "numpy", "-q"])

import os, json, sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import joblib
import boto3
from pathlib import Path

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")

S3_BUCKET = "viribiotech-hackathon"
S3_DATA_KEY = "data/training_data.csv"
S3_MODEL_KEY = "models/"
LOCAL_DATA = "/tmp/training_data.csv"
MODEL_DIR  = Path("/tmp/models")
MODEL_DIR.mkdir(exist_ok=True)

# ============================================================
# CELL 2 -- Download data from S3
# ============================================================
s3 = boto3.client("s3", region_name="us-west-2")

# Upload local data if not already in S3
# Uncomment to upload from local:
# s3.upload_file("data/training_data.csv", S3_BUCKET, S3_DATA_KEY)

s3.download_file(S3_BUCKET, S3_DATA_KEY, LOCAL_DATA)
df = pd.read_csv(LOCAL_DATA, index_col=0, parse_dates=True)
print(f"Loaded: {df.shape}")
print(f"Runs: {df['run_id'].nunique() if 'run_id' in df.columns else 'N/A'}")

# ============================================================
# CELL 3 -- Feature / target definitions (must match predictor.py)
# ============================================================
LSTM_FEATURES = [
    "temperature", "ph", "orp",
    "vfa_alkalinity_ratio", "alkalinity", "vfa",
    "nh4", "nh3_free_mg_l", "inhibition_index",
    "biogas_flow", "ch4_pct", "h2_ppm",
    "methanogen_activity", "ch4_production_rate",
    "feed_flow_rate", "hrt_days", "olr",
]
LSTM_TARGETS = ["ch4_target_1h", "ch4_target_24h"]
SEQ_LEN = 120   # 1h at 30s sampling

# ============================================================
# CELL 4 -- Build sequences per run (no cross-run contamination)
# ============================================================
scaler = StandardScaler()
run_col = "run_id" if "run_id" in df.columns else None
runs    = df[run_col].unique() if run_col else [None]

X_all, y_all = [], []
for i, run in enumerate(runs):
    sub   = df[df[run_col] == run] if run_col else df
    feats = sub[[f for f in LSTM_FEATURES if f in sub.columns]].fillna(0).values.astype(np.float32)
    tgts  = sub[[t for t in LSTM_TARGETS  if t in sub.columns]].fillna(0).values.astype(np.float32)

    if i == 0:
        scaler.fit(feats)
    scaled = scaler.transform(feats)

    stride = 5   # stride 5 on GPU -- more sequences than CPU training
    for j in range(0, len(scaled) - SEQ_LEN - 1, stride):
        X_all.append(scaled[j: j + SEQ_LEN])
        y_all.append(tgts[j + SEQ_LEN])

X = np.array(X_all, dtype=np.float32)
y = np.array(y_all, dtype=np.float32)
print(f"Sequences: {len(X)}  shape={X.shape}  targets={y.shape}")

# Train/val split
split = int(0.8 * len(X))
tr_dl = DataLoader(TensorDataset(torch.tensor(X[:split]), torch.tensor(y[:split])),
                   batch_size=512, shuffle=True, num_workers=2, pin_memory=True)
va_dl = DataLoader(TensorDataset(torch.tensor(X[split:]), torch.tensor(y[split:])),
                   batch_size=512, num_workers=2, pin_memory=True)

# ============================================================
# CELL 5 -- LSTM architecture
# ============================================================
class BioreactorLSTM(nn.Module):
    def __init__(self, n_features, hidden_size=256, n_layers=3, n_outputs=2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, n_layers,
                            dropout=0.2, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64),          nn.ReLU(),
            nn.Linear(64, n_outputs),    nn.ReLU(),
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])

n_feat = X.shape[2]
model  = BioreactorLSTM(n_features=n_feat, hidden_size=256, n_layers=3).to(DEVICE)
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

# ============================================================
# CELL 6 -- Training loop
# ============================================================
EPOCHS     = 50
LR         = 1e-3
BEST_PATH  = MODEL_DIR / "lstm_best.pt"
HISTORY    = []

opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
loss_fn = nn.HuberLoss()  # more robust than MSE

best_val = float("inf")
for ep in range(EPOCHS):
    model.train()
    tr_loss = 0.0
    for xb, yb in tr_dl:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        loss = loss_fn(model(xb), yb)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tr_loss += loss.item() * len(xb)
    tr_loss /= split

    model.eval()
    va_loss = 0.0
    with torch.no_grad():
        for xb, yb in va_dl:
            va_loss += loss_fn(model(xb.to(DEVICE)), yb.to(DEVICE)).item() * len(xb)
    va_loss /= len(X) - split
    sched.step()

    HISTORY.append({"ep": ep+1, "train": tr_loss, "val": va_loss})
    if va_loss < best_val:
        best_val = va_loss
        torch.save(model.state_dict(), BEST_PATH)

    if (ep + 1) % 5 == 0:
        print(f"ep {ep+1:3d}/{EPOCHS}  train={tr_loss:.4f}  val={va_loss:.4f}  best={best_val:.4f}")

model.load_state_dict(torch.load(BEST_PATH, map_location=DEVICE))

# ============================================================
# CELL 7 -- Validation metrics
# ============================================================
model.eval()
preds, acts = [], []
with torch.no_grad():
    for xb, yb in va_dl:
        preds.append(model(xb.to(DEVICE)).cpu().numpy())
        acts.append(yb.numpy())
P = np.concatenate(preds); A = np.concatenate(acts)

for i, name in enumerate(["ch4_1h", "ch4_24h"]):
    rmse  = np.sqrt(np.mean((P[:, i] - A[:, i]) ** 2))
    nrmse = rmse / max(A[:, i].mean(), 1) * 100
    r2    = 1 - np.sum((P[:, i] - A[:, i])**2) / np.sum((A[:, i] - A[:, i].mean())**2)
    print(f"{name}: RMSE={rmse:.2f} L/h  NRMSE={nrmse:.1f}%  R2={r2:.4f}")

# ============================================================
# CELL 8 -- Save artifacts and upload to S3
# ============================================================
# Save scaler alongside model
joblib.dump(scaler, MODEL_DIR / "scaler_lstm.pkl")

meta = {
    "lstm_available": True,
    "lstm_n_features": n_feat,
    "lstm_hidden_size": 256,
    "lstm_n_layers": 3,
    "lstm_n_outputs": 2,
    "seq_len": SEQ_LEN,
    "lstm_features": LSTM_FEATURES,
}
with open(MODEL_DIR / "meta_lstm.json", "w") as f:
    json.dump(meta, f, indent=2)

# Upload to S3
for fname in ["lstm_best.pt", "scaler_lstm.pkl", "meta_lstm.json"]:
    s3.upload_file(str(MODEL_DIR / fname), S3_BUCKET, f"{S3_MODEL_KEY}{fname}")
    print(f"Uploaded s3://{S3_BUCKET}/{S3_MODEL_KEY}{fname}")

print("\nDone. Download models/ from S3 to run full inference locally.")
print(f"Training history saved: {len(HISTORY)} epochs")
