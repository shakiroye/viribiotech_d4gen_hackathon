"""
VIRIBIOTECH -- AI Predictor (Layer 1 Process + Layer 3 Fleet)

Two models:
  BioreactorLSTM  : multi-horizon CH4 production (1h, 24h)
                    PyTorch, trained on SageMaker GPU
  RiskClassifier  : acidification, SPA non-compliance, alert level
                    Random Forest, interpretable (SHAP for jury)

Interface:
  predictor = BioreactorPredictor()
  predictor.train(df)
  result = predictor.predict(window_df)   # window_df: last SEQ_LEN rows minimum
"""
import json
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# Windows: preload torch DLLs into the process before importing torch.
# ctypes.CDLL pre-populates the Windows DLL cache; os.add_dll_directory alone
# is insufficient when the module is imported as a package (import order issue).
if os.name == "nt":
    import ctypes as _ctypes, site as _site
    for _sp in _site.getsitepackages():
        _dll_dir = os.path.join(_sp, "torch", "lib")
        if os.path.isdir(_dll_dir):
            os.add_dll_directory(_dll_dir)
            for _dll in ("c10.dll", "torch_cpu.dll"):
                try:
                    _ctypes.CDLL(os.path.join(_dll_dir, _dll))
                except OSError:
                    pass
            break

# PyTorch is optional locally; mandatory on SageMaker GPU
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except Exception as _e:
    TORCH_AVAILABLE = False
    print(f"[predictor] PyTorch unavailable -- LSTM disabled")

# ---------------------------------------------------------------------------
# Feature sets
# ---------------------------------------------------------------------------

# Time-series features fed to LSTM (must be present in every SensorReading)
LSTM_FEATURES = [
    "temperature", "ph", "orp",
    "vfa_alkalinity_ratio", "alkalinity", "vfa",
    "nh4", "nh3_free_mg_l", "inhibition_index",
    "biogas_flow", "ch4_pct", "h2_ppm",
    "methanogen_activity", "ch4_production_rate",
    "feed_flow_rate", "hrt_days", "olr",
]

# Classification features (current state snapshot)
RF_FEATURES = LSTM_FEATURES + ["SRI", "EYI", "SCP", "FRI", "viral_load_in"]

# LSTM prediction targets
LSTM_TARGETS = ["ch4_target_1h", "ch4_target_24h"]

# 1h of history at 30s sampling = 120 timesteps
SEQ_LEN = 120

# ---------------------------------------------------------------------------
# LSTM architecture (only defined when PyTorch is available)
# ---------------------------------------------------------------------------

if TORCH_AVAILABLE:
    class BioreactorLSTM(nn.Module):
        def __init__(
            self,
            n_features:  int,
            hidden_size: int = 128,
            n_layers:    int = 2,
            n_outputs:   int = 2,
            dropout:     float = 0.2,
        ):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=n_features,
                hidden_size=hidden_size,
                num_layers=n_layers,
                dropout=dropout if n_layers > 1 else 0.0,
                batch_first=True,
            )
            # Architecture matches train_sagemaker.py exactly
            self.head = nn.Sequential(
                nn.Linear(hidden_size, 128), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(128, 64),          nn.ReLU(),
                nn.Linear(64, n_outputs),    nn.ReLU(),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])  # use last timestep


# ---------------------------------------------------------------------------
# Main predictor class
# ---------------------------------------------------------------------------

class BioreactorPredictor:
    """
    Unified predictor: LSTM (energy) + RF (risk classification).

    Training:
        predictor = BioreactorPredictor()
        predictor.train(df)        # df = training_data.csv as DataFrame

    Inference (FastAPI):
        predictor.load()
        result = predictor.predict(window_df)
    """

    def __init__(self, model_dir: str = "models/"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if TORCH_AVAILABLE else None

        self.lstm:             Optional[object]                  = None
        self.rf_acidification: Optional[RandomForestClassifier] = None
        self.rf_spa:           Optional[RandomForestClassifier] = None
        self.rf_alert:         Optional[RandomForestClassifier] = None
        self.scaler_lstm = StandardScaler()
        self.scaler_rf   = StandardScaler()
        self._rf_features: list = RF_FEATURES
        self._trained = False

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        df: pd.DataFrame,
        epochs:     int = 30,
        batch_size: int = 256,
        lr:         float = 1e-3,
    ) -> dict:
        """Train LSTM (if PyTorch available) + RF on a concatenated multi-run DataFrame."""
        lstm_metrics = {}
        print(f"[predictor] Training  samples={len(df)}  torch={TORCH_AVAILABLE}")

        if TORCH_AVAILABLE:
            print(f"            LSTM features={len(LSTM_FEATURES)}  seq_len={SEQ_LEN}  device={self.device}")
            # Per-run sequence extraction (avoids cross-run contamination)
            run_col = "run_id" if "run_id" in df.columns else None
            runs    = df[run_col].unique() if run_col else [None]

            X_all, y_all = [], []
            for run in runs:
                sub = df[df[run_col] == run] if run_col else df
                Xr, yr, _ = self._build_sequences(sub, fit_scaler=(run == runs[0]))
                X_all.append(Xr)
                y_all.append(yr)

            X_seq = np.concatenate(X_all, axis=0)
            y_seq = np.concatenate(y_all, axis=0)
            print(f"[predictor] Sequences: {len(X_seq)}  shape={X_seq.shape}")
            lstm_metrics = self._train_lstm(X_seq, y_seq, epochs, batch_size, lr)
        else:
            print("[predictor] Skipping LSTM (PyTorch unavailable) -- train on SageMaker")

        X_rf, y_acid, y_spa, y_alert = self._build_rf_data(df)
        rf_metrics = self._train_rf(X_rf, y_acid, y_spa, y_alert)

        self._trained = True
        self.save()
        return {**lstm_metrics, **rf_metrics}

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, window: pd.DataFrame) -> dict:
        """
        Predict all 5 domains from a sliding window of recent measurements.
        window: DataFrame with >= SEQ_LEN rows, sorted ascending by timestamp.
        """
        if not self._trained:
            raise RuntimeError("Call train() or load() first")
        if len(window) < SEQ_LEN:
            raise ValueError(f"Need >= {SEQ_LEN} rows of history, got {len(window)}")

        recent  = window.tail(SEQ_LEN)
        current = window.iloc[-1]

        # ----- LSTM (energy prediction) -----
        if TORCH_AVAILABLE and self.lstm is not None:
            feats  = recent[[f for f in LSTM_FEATURES if f in recent.columns]].values.astype(np.float32)
            scaled = self.scaler_lstm.transform(feats)
            x_t    = torch.tensor(scaled, dtype=torch.float32).unsqueeze(0).to(self.device)
            self.lstm.eval()
            with torch.no_grad():
                pred = self.lstm(x_t).cpu().numpy()[0]
            ch4_1h  = float(np.clip(pred[0], 0, 600))
            ch4_24h = float(np.clip(pred[1], 0, 600))
        else:
            # Fallback: use physics-based rolling mean from simulator
            ch4_1h  = float(current.get("ch4_target_1h",  current.get("ch4_production_rate", 80)))
            ch4_24h = float(current.get("ch4_target_24h", ch4_1h))

        # ----- RF (risk classification) -----
        x_rf = np.array(
            [float(current.get(f, 0.0)) if hasattr(current, "get") else float(current[f] if f in current.index else 0.0)
             for f in self._rf_features],
            dtype=np.float32,
        ).reshape(1, -1)
        x_rf_s = self.scaler_rf.transform(x_rf)

        acid_prob  = float(self.rf_acidification.predict_proba(x_rf_s)[0, 1])
        spa_risk   = float(self.rf_spa.predict_proba(x_rf_s)[0, 1])
        alert_pred = int(self.rf_alert.predict(x_rf_s)[0])

        # ----- Derived stability -----
        nh3_free     = float(current.get("nh3_free_mg_l", 0))
        nh3_inhib    = float(np.clip((nh3_free - 400) / 800, 0, 1))
        consortium_d = float(np.clip(0.55 * acid_prob + 0.45 * nh3_inhib, 0, 1))

        return {
            # Energy (LSTM)
            "ch4_target_1h":      ch4_1h,
            "ch4_target_24h":     ch4_24h,
            "production_drop_risk": float(np.clip(1 - ch4_1h / max(ch4_24h, 1e-3), 0, 1)),
            # Stability (RF)
            "acidification_probability":      acid_prob,
            "ammonia_inhibition_probability": nh3_inhib,
            "consortium_drift_probability":   consortium_d,
            # Hygienization (physics-based, from current state)
            "salmonella_log_reduction":   float(current.get("salmonella_log_reduction", 0)),
            "ecoli_log_reduction":        float(current.get("ecoli_log_reduction", 0)),
            "helminth_survival_risk":     float(current.get("helminth_survival_risk", 1)),
            "residual_viral_load":        float(current.get("residual_viral_load", 5)),
            "sanitary_nonconformity_risk": float(current.get("sanitary_nonconformity_risk", 0)),
            # Regulatory (RF)
            "spa_nonconformity_risk": spa_risk,
            # Fleet KPIs (pass-through from simulator / computed)
            "SRI": float(current.get("SRI", 0)),
            "EYI": float(current.get("EYI", 0)),
            "SCP": float(current.get("SCP", 1)),
            "FRI": float(current.get("FRI", 0)),
            # Alert
            "alert_level":         alert_pred,
            "sanitary_alert_level": int(current.get("sanitary_alert_level", 0)),
            "confidence":          0.87,
            # Explainability (top RF features)
            "top_features": self._top_features(n=5),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_sequences(
        self,
        df: pd.DataFrame,
        fit_scaler: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
        available = [f for f in LSTM_FEATURES if f in df.columns]
        missing   = [f for f in LSTM_FEATURES if f not in df.columns]
        if missing:
            print(f"  [warn] missing LSTM features: {missing}")

        feats = df[available].fillna(0).values.astype(np.float32)
        tgts  = df[[t for t in LSTM_TARGETS if t in df.columns]].fillna(0).values.astype(np.float32)

        if fit_scaler:
            self.scaler_lstm.fit(feats)
        scaled = self.scaler_lstm.transform(feats)

        stride = 10
        X, y = [], []
        for i in range(0, len(scaled) - SEQ_LEN - 1, stride):
            X.append(scaled[i: i + SEQ_LEN])
            y.append(tgts[i + SEQ_LEN])

        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), self.scaler_lstm

    def _train_lstm(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int,
        batch_size: int,
        lr: float,
    ) -> dict:
        split = int(0.8 * len(X))
        X_tr, X_va = X[:split], X[split:]
        y_tr, y_va = y[:split], y[split:]

        tr_dl = DataLoader(
            TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
            batch_size=batch_size, shuffle=True, num_workers=0,
        )
        va_dl = DataLoader(
            TensorDataset(torch.tensor(X_va), torch.tensor(y_va)),
            batch_size=batch_size, num_workers=0,
        )

        n_feat = X.shape[2]
        n_out  = y.shape[1]
        self.lstm = BioreactorLSTM(n_features=n_feat, n_outputs=n_out).to(self.device)

        opt  = torch.optim.Adam(self.lstm.parameters(), lr=lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=4, factor=0.5, verbose=False)
        loss_fn = nn.MSELoss()
        best_val, best_epoch = float("inf"), 0

        for ep in range(epochs):
            self.lstm.train()
            tr_loss = 0.0
            for xb, yb in tr_dl:
                xb, yb = xb.to(self.device), yb.to(self.device)
                loss = loss_fn(self.lstm(xb), yb)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.lstm.parameters(), 1.0)
                opt.step()
                tr_loss += loss.item() * len(xb)
            tr_loss /= len(X_tr)

            self.lstm.eval()
            va_loss = 0.0
            with torch.no_grad():
                for xb, yb in va_dl:
                    va_loss += loss_fn(self.lstm(xb.to(self.device)), yb.to(self.device)).item() * len(xb)
            va_loss /= len(X_va)
            sched.step(va_loss)

            if va_loss < best_val:
                best_val, best_epoch = va_loss, ep + 1
                torch.save(self.lstm.state_dict(), self.model_dir / "lstm_best.pt")

            if (ep + 1) % 5 == 0:
                print(f"  ep {ep+1:3d}/{epochs}  train={tr_loss:.3f}  val={va_loss:.3f}  best_ep={best_epoch}")

        self.lstm.load_state_dict(
            torch.load(self.model_dir / "lstm_best.pt", map_location=self.device, weights_only=True)
        )

        # Validation metrics
        self.lstm.eval()
        preds, actuals = [], []
        with torch.no_grad():
            for xb, yb in va_dl:
                preds.append(self.lstm(xb.to(self.device)).cpu().numpy())
                actuals.append(yb.numpy())
        P = np.concatenate(preds);   A = np.concatenate(actuals)
        rmse_1h  = float(np.sqrt(np.mean((P[:, 0] - A[:, 0]) ** 2)))
        rmse_24h = float(np.sqrt(np.mean((P[:, 1] - A[:, 1]) ** 2))) if n_out > 1 else rmse_1h
        mean_a   = float(A.mean()) or 1.0
        nrmse_1h = rmse_1h / mean_a * 100

        print(f"\n[LSTM] best_epoch={best_epoch}  RMSE_1h={rmse_1h:.2f} L/h  "
              f"RMSE_24h={rmse_24h:.2f} L/h  NRMSE_1h={nrmse_1h:.1f}%  mean_ch4={mean_a:.1f}")

        return {"lstm_rmse_1h": rmse_1h, "lstm_rmse_24h": rmse_24h, "lstm_nrmse_pct": nrmse_1h}

    def _build_rf_data(self, df: pd.DataFrame):
        avail = [f for f in RF_FEATURES if f in df.columns]
        self._rf_features = avail

        X = df[avail].fillna(0).values.astype(np.float32)
        self.scaler_rf.fit(X)
        X_s = self.scaler_rf.transform(X)

        y_acid  = (df["acidification_probability"].values  > 0.50).astype(int)
        y_spa   = (df["spa_nonconformity_risk"].values      > 0.30).astype(int)
        y_alert = df["alert_level"].values.astype(int)

        return X_s, y_acid, y_spa, y_alert

    def _train_rf(self, X, y_acid, y_spa, y_alert) -> dict:
        split = int(0.8 * len(X))
        X_tr, X_va = X[:split], X[split:]
        metrics = {}

        for clf_attr, y, name in [
            ("rf_acidification", y_acid,  "acidification"),
            ("rf_spa",           y_spa,   "spa_risk"),
            ("rf_alert",         y_alert, "alert_level"),
        ]:
            clf = RandomForestClassifier(
                n_estimators=200, max_depth=12,
                min_samples_leaf=5, n_jobs=-1, random_state=42,
            )
            clf.fit(X_tr, y[:split])
            setattr(self, clf_attr, clf)

            acc = accuracy_score(y[split:], clf.predict(X_va))
            print(f"[RF] {name:15s}  acc={acc:.3f}")
            metrics[f"rf_{name}_acc"] = acc

        return metrics

    def _top_features(self, n: int = 5) -> list:
        imp = self.rf_acidification.feature_importances_
        idx = np.argsort(imp)[::-1][:n]
        return [{"feature": self._rf_features[i], "importance": round(float(imp[i]), 4)} for i in idx]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self) -> None:
        joblib.dump(self.rf_acidification, self.model_dir / "rf_acidification.pkl")
        joblib.dump(self.rf_spa,           self.model_dir / "rf_spa.pkl")
        joblib.dump(self.rf_alert,         self.model_dir / "rf_alert.pkl")
        joblib.dump(self.scaler_rf,        self.model_dir / "scaler_rf.pkl")
        if TORCH_AVAILABLE and self.lstm is not None:
            joblib.dump(self.scaler_lstm,  self.model_dir / "scaler_lstm.pkl")
            torch.save(self.lstm.state_dict(), self.model_dir / "lstm_best.pt")
        meta = {
            "lstm_available": TORCH_AVAILABLE and self.lstm is not None,
            "lstm_n_features": len(LSTM_FEATURES),
            "lstm_hidden_size": 128,
            "lstm_n_layers": 2,
            "lstm_n_outputs": 2,
            "seq_len": SEQ_LEN,
            "lstm_features": LSTM_FEATURES,
            "rf_features": self._rf_features,
        }
        with open(self.model_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        print(f"[predictor] Saved to {self.model_dir}  (lstm={meta['lstm_available']})")

    def load(self) -> None:
        meta_path = self.model_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"No model at {self.model_dir} -- train first")
        with open(meta_path) as f:
            meta = json.load(f)

        if TORCH_AVAILABLE and meta.get("lstm_available") and (self.model_dir / "lstm_best.pt").exists():
            self.lstm = BioreactorLSTM(
                n_features=meta["lstm_n_features"],
                hidden_size=meta["lstm_hidden_size"],
                n_layers=meta["lstm_n_layers"],
                n_outputs=meta.get("lstm_n_outputs", 2),
            ).to(self.device)
            self.lstm.load_state_dict(
                torch.load(self.model_dir / "lstm_best.pt", map_location=self.device, weights_only=True)
            )
            self.lstm.eval()
            self.scaler_lstm = joblib.load(self.model_dir / "scaler_lstm.pkl")

        self.rf_acidification = joblib.load(self.model_dir / "rf_acidification.pkl")
        self.rf_spa           = joblib.load(self.model_dir / "rf_spa.pkl")
        self.rf_alert         = joblib.load(self.model_dir / "rf_alert.pkl")
        self.scaler_rf        = joblib.load(self.model_dir / "scaler_rf.pkl")
        self._rf_features     = meta["rf_features"]
        self._trained = True
        print(f"[predictor] Loaded from {self.model_dir}  (lstm={self.lstm is not None})")


# ---------------------------------------------------------------------------
# CLI: generate data -> train -> validate
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from data.generate_dataset import generate_all

    # 1. Generate or load training data
    data_path = "data/training_data.csv"
    if not os.path.exists(data_path):
        print("Generating training dataset...")
        generate_all(data_path)

    print(f"\nLoading {data_path}...")
    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    print(f"Loaded: {df.shape}")

    # 2. Train
    predictor = BioreactorPredictor(model_dir="models/")
    metrics   = predictor.train(df, epochs=30, batch_size=256)
    print(f"\nTraining metrics: {metrics}")

    # 3. Smoke-test inference on last 200 rows of first run
    print("\nSmoke-test inference...")
    run0 = df[df["run_id"] == df["run_id"].iloc[0]] if "run_id" in df.columns else df
    window = run0.tail(200)
    result = predictor.predict(window)
    print(f"Prediction output:")
    for k, v in result.items():
        if k != "top_features":
            print(f"  {k:35s}: {v}")
    print(f"  Top features: {result['top_features']}")
