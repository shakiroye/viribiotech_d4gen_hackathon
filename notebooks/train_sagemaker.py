"""
VIRIBIOTECH -- SageMaker Training Job entry point.
SageMaker mounts data at /opt/ml/input/data/train/
and expects model artifacts in /opt/ml/model/
"""
import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
LSTM_FEATURES = [
    "temperature", "ph", "orp",
    "vfa_alkalinity_ratio", "alkalinity", "vfa",
    "nh4", "nh3_free_mg_l", "inhibition_index",
    "biogas_flow", "ch4_pct", "h2_ppm",
    "methanogen_activity", "ch4_production_rate",
    "feed_flow_rate", "hrt_days", "olr",
]
LSTM_TARGETS = ["ch4_target_1h", "ch4_target_24h"]
SEQ_LEN = 120


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class BioreactorLSTM(nn.Module):
    def __init__(self, n_features, hidden_size=256, n_layers=3, n_outputs=2):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features, hidden_size, n_layers,
            dropout=0.2, batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64),          nn.ReLU(),
            nn.Linear(64, n_outputs),    nn.ReLU(),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def build_sequences(df, scaler, fit=False, stride=5):
    feats = df[[f for f in LSTM_FEATURES if f in df.columns]].fillna(0).values.astype(np.float32)
    tgts  = df[[t for t in LSTM_TARGETS  if t in df.columns]].fillna(0).values.astype(np.float32)
    if fit:
        scaler.fit(feats)
    scaled = scaler.transform(feats)
    X, y = [], []
    for i in range(0, len(scaled) - SEQ_LEN - 1, stride):
        X.append(scaled[i: i + SEQ_LEN])
        y.append(tgts[i + SEQ_LEN])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Load data
    data_path = os.path.join(args.data_dir, "training_data.csv")
    print(f"Loading {data_path}...")
    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    print(f"Loaded: {df.shape}")

    # Build sequences per run
    scaler = StandardScaler()
    run_col = "run_id" if "run_id" in df.columns else None
    runs = df[run_col].unique() if run_col else [None]

    X_all, y_all = [], []
    for i, run in enumerate(runs):
        sub = df[df[run_col] == run] if run_col else df
        Xr, yr = build_sequences(sub, scaler, fit=(i == 0), stride=5)
        X_all.append(Xr); y_all.append(yr)

    X = np.concatenate(X_all); y = np.concatenate(y_all)
    print(f"Sequences: {len(X)}  shape={X.shape}")

    split = int(0.8 * len(X))
    tr_dl = DataLoader(TensorDataset(torch.tensor(X[:split]), torch.tensor(y[:split])),
                       batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    va_dl = DataLoader(TensorDataset(torch.tensor(X[split:]), torch.tensor(y[split:])),
                       batch_size=args.batch_size, num_workers=4, pin_memory=True)

    # Model
    n_feat = X.shape[2]
    model  = BioreactorLSTM(n_features=n_feat, hidden_size=256, n_layers=3).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    opt     = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.HuberLoss()
    best_pt = Path(args.model_dir) / "lstm_best.pt"
    best_val = float("inf")

    for ep in range(args.epochs):
        model.train()
        tr_loss = 0.0
        for xb, yb in tr_dl:
            xb, yb = xb.to(device), yb.to(device)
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
                va_loss += loss_fn(model(xb.to(device)), yb.to(device)).item() * len(xb)
        va_loss /= len(X) - split
        sched.step()

        if va_loss < best_val:
            best_val = va_loss
            torch.save(model.state_dict(), best_pt)

        if (ep + 1) % 5 == 0:
            print(f"ep {ep+1:3d}/{args.epochs}  train={tr_loss:.4f}  val={va_loss:.4f}")

    # Load best & evaluate
    model.load_state_dict(torch.load(best_pt, map_location=device, weights_only=True))
    model.eval()
    preds, acts = [], []
    with torch.no_grad():
        for xb, yb in va_dl:
            preds.append(model(xb.to(device)).cpu().numpy())
            acts.append(yb.numpy())
    P = np.concatenate(preds); A = np.concatenate(acts)

    metrics = {}
    for i, name in enumerate(["ch4_1h", "ch4_24h"]):
        rmse  = float(np.sqrt(np.mean((P[:, i] - A[:, i]) ** 2)))
        nrmse = rmse / max(float(A[:, i].mean()), 1) * 100
        r2    = float(1 - np.sum((P[:, i] - A[:, i])**2) / np.sum((A[:, i] - A[:, i].mean())**2))
        print(f"{name}: RMSE={rmse:.2f} L/h  NRMSE={nrmse:.1f}%  R2={r2:.4f}")
        metrics[f"rmse_{name}"] = rmse
        metrics[f"nrmse_{name}_pct"] = nrmse
        metrics[f"r2_{name}"] = r2

    # Save artifacts
    out = Path(args.model_dir)
    joblib.dump(scaler, out / "scaler_lstm.pkl")
    meta = {
        "lstm_available": True,
        "lstm_n_features": n_feat,
        "lstm_hidden_size": 256,
        "lstm_n_layers": 3,
        "lstm_n_outputs": 2,
        "seq_len": SEQ_LEN,
        "lstm_features": LSTM_FEATURES,
        "metrics": metrics,
    }
    with open(out / "meta_lstm.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nArtifacts saved to {args.model_dir}")
    print(f"Metrics: {metrics}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int,   default=50)
    parser.add_argument("--batch-size", type=int,   default=512)
    parser.add_argument("--lr",         type=float, default=1e-3)
    # SageMaker injects these automatically
    parser.add_argument("--data-dir",   type=str,   default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    parser.add_argument("--model-dir",  type=str,   default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    args = parser.parse_args()
    train(args)
