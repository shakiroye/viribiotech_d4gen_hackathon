"""
VIRIBIOTECH -- Anomaly Detector (Layer 1 Process)

Three detection methods, combined into one score:
  1. Isolation Forest : multivariate anomaly on sliding window (trained on normal data)
  2. Z-score          : univariate per-sensor deviation (no training needed)
  3. Domain rules     : physicochemical invariants from Note technique

Anomaly categories:
  sensor_fault      : single sensor flat/spike (instrument issue)
  process_drift     : slow multivariate drift (biological consortium destabilizing)
  vfa_precursor     : H2 rising before VFA/Alk alarm (earliest detectable signal)
  nh3_stress        : free NH3 approaching inhibition threshold
  thermal_deviation : temperature out of thermophilic window
  cross_contamination: sudden jump in multiple variables simultaneously
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Features used for Isolation Forest
# ---------------------------------------------------------------------------
ANOMALY_FEATURES = [
    "temperature", "ph", "orp",
    "vfa_alkalinity_ratio", "vfa", "alkalinity",
    "nh4", "nh3_free_mg_l",
    "biogas_flow", "ch4_pct", "h2_ppm",
    "methanogen_activity", "inhibition_index",
    "conductivity", "turbidity",
]

# Z-score thresholds per sensor (sigma multiples)
ZSCORE_THRESHOLDS: Dict[str, float] = {
    "temperature":         3.0,
    "ph":                  3.5,
    "orp":                 3.0,
    "vfa_alkalinity_ratio":3.0,
    "h2_ppm":              2.5,   # more sensitive (early warning)
    "nh3_free_mg_l":       2.5,
    "ch4_pct":             3.0,
    "methanogen_activity": 3.0,
    "inhibition_index":    2.5,
}

# Domain rule thresholds
DOMAIN_RULES = {
    "vfa_alk_h2_precursor": {
        "h2_ppm_min": 100,
        "vfa_alkalinity_ratio_max": 0.25,   # H2 high but VFA/Alk still ok -> early warning
    },
    "nh3_stress": {
        "nh3_free_mg_l_min": 380,
    },
    "thermal_deviation": {
        "temp_min": 51.0,
        "temp_max": 56.0,
    },
    "anaerobic_loss": {
        "orp_max": -200,
    },
    "sensor_flatline": {
        "std_window": 5,
        "std_min": 1e-6,   # absolute zero std => likely sensor fault
    },
}


# ---------------------------------------------------------------------------
# Anomaly result dataclass
# ---------------------------------------------------------------------------

class AnomalyResult:
    def __init__(
        self,
        score: float,
        is_anomaly: bool,
        category: str,
        affected_vars: List[str],
        details: str,
        z_scores: Dict[str, float],
    ):
        self.score         = score          # 0-1 (1 = most anomalous)
        self.is_anomaly    = is_anomaly
        self.category      = category
        self.affected_vars = affected_vars
        self.details       = details
        self.z_scores      = z_scores

    def to_dict(self) -> dict:
        return {
            "anomaly_score":  round(self.score, 4),
            "is_anomaly":     self.is_anomaly,
            "category":       self.category,
            "affected_vars":  self.affected_vars,
            "details":        self.details,
        }

    def __repr__(self) -> str:
        return f"AnomalyResult(score={self.score:.3f}, category={self.category}, vars={self.affected_vars})"


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class AnomalyDetector:
    """
    Multivariate anomaly detector for bioreactor process data.

    Training:
        detector = AnomalyDetector(window_size=10, contamination=0.05)
        detector.fit(df_normal)    # df_normal: rows where alert_level == 0
        detector.save("models/")

    Inference:
        result = detector.detect(window_df)  # window_df: last window_size rows
    """

    def __init__(self, window_size: int = 10, contamination: float = 0.03, threshold: float = 0.65):
        self.window_size   = window_size
        self.contamination = contamination
        self.threshold     = threshold
        self.iforest:  Optional[IsolationForest] = None
        self.scaler:   StandardScaler = StandardScaler()
        self._stats:   Dict[str, Tuple[float, float]] = {}  # {col: (mean, std)} for z-score
        self._trained  = False

    # ------------------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> None:
        """Train on normal operation data (pass only alert_level==0 rows)."""
        normal = df[df["alert_level"] == 0] if "alert_level" in df.columns else df
        print(f"[anomaly] Training on {len(normal)} normal samples")

        avail = [f for f in ANOMALY_FEATURES if f in normal.columns]
        X = normal[avail].fillna(0).values.astype(np.float32)

        self.scaler.fit(X)
        X_s = self.scaler.transform(X)

        self.iforest = IsolationForest(
            n_estimators=200,
            contamination=self.contamination,
            random_state=42,
            n_jobs=-1,
        )
        self.iforest.fit(X_s)

        # Compute per-variable stats for z-score
        for col in avail:
            col_data = normal[col].dropna().values
            self._stats[col] = (float(col_data.mean()), float(col_data.std()) + 1e-8)

        self._avail_features = avail
        self._trained = True
        print(f"[anomaly] Trained  features={len(avail)}  contamination={self.contamination}")

    # ------------------------------------------------------------------
    def detect(self, window: pd.DataFrame) -> AnomalyResult:
        """
        Detect anomalies in the most recent window of measurements.
        window: DataFrame of shape (window_size, n_cols), sorted ascending.
        """
        if not self._trained:
            raise RuntimeError("Call fit() or load() first")

        window = window.tail(self.window_size)
        current = window.iloc[-1]

        # 1. Isolation Forest score on the window aggregate
        avail = [f for f in self._avail_features if f in window.columns]
        X = window[avail].fillna(0).values.astype(np.float32)
        X_s = self.scaler.transform(X)
        # Isolation Forest: -1=anomaly, 1=normal; score_samples=-mean path length
        raw_scores  = -self.iforest.score_samples(X_s)   # higher = more anomalous
        if_score    = float(np.clip((raw_scores.mean() - 0.3) / 0.4, 0, 1))

        # 2. Z-score on current row
        z_scores: Dict[str, float] = {}
        zscore_alerts: List[str] = []
        for col, threshold in ZSCORE_THRESHOLDS.items():
            if col in self._stats and col in current.index:
                mu, sigma = self._stats[col]
                z = abs((float(current[col]) - mu) / sigma)
                z_scores[col] = round(z, 2)
                if z > threshold:
                    zscore_alerts.append(col)

        zscore_score = float(np.clip(max(z_scores.values(), default=0) / 5.0, 0, 1))

        # 3. Domain rules
        domain_flags = self._domain_rules(current, window)

        # Composite score (weighted)
        score = float(np.clip(
            0.45 * if_score
            + 0.30 * zscore_score
            + 0.25 * (1.0 if domain_flags else 0.0),
            0, 1,
        ))

        is_anomaly = score > self.threshold
        category, affected = self._classify(current, zscore_alerts, domain_flags, if_score)
        details = self._build_details(current, zscore_alerts, domain_flags, if_score, z_scores)

        return AnomalyResult(
            score=score,
            is_anomaly=is_anomaly,
            category=category,
            affected_vars=affected,
            details=details,
            z_scores=z_scores,
        )

    # ------------------------------------------------------------------
    def _domain_rules(self, current, window: pd.DataFrame) -> List[str]:
        flags = []

        # VFA precursor: H2 high but VFA/Alk still OK (earliest warning)
        h2   = float(current.get("h2_ppm", 0))
        ratio = float(current.get("vfa_alkalinity_ratio", 0))
        if h2 > DOMAIN_RULES["vfa_alk_h2_precursor"]["h2_ppm_min"] and \
           ratio < DOMAIN_RULES["vfa_alk_h2_precursor"]["vfa_alkalinity_ratio_max"]:
            flags.append("vfa_precursor")

        # NH3 stress
        nh3 = float(current.get("nh3_free_mg_l", 0))
        if nh3 > DOMAIN_RULES["nh3_stress"]["nh3_free_mg_l_min"]:
            flags.append("nh3_stress")

        # Thermal deviation
        temp = float(current.get("temperature", 53))
        if temp < DOMAIN_RULES["thermal_deviation"]["temp_min"] or \
           temp > DOMAIN_RULES["thermal_deviation"]["temp_max"]:
            flags.append("thermal_deviation")

        # Anaerobic condition loss
        orp = float(current.get("orp", -350))
        if orp > DOMAIN_RULES["anaerobic_loss"]["orp_max"]:
            flags.append("anaerobic_loss")

        # Sensor flatline (std ~ 0 over window)
        for col in ["temperature", "ph", "biogas_flow"]:
            if col in window.columns:
                col_std = window[col].std()
                if col_std < DOMAIN_RULES["sensor_flatline"]["std_min"]:
                    flags.append(f"sensor_fault:{col}")

        return flags

    def _classify(
        self,
        current,
        zscore_alerts: List[str],
        domain_flags: List[str],
        if_score: float,
    ) -> Tuple[str, List[str]]:
        if any("sensor_fault" in f for f in domain_flags):
            affected = [f.split(":")[1] for f in domain_flags if "sensor_fault" in f]
            return "sensor_fault", affected

        if "vfa_precursor" in domain_flags:
            return "vfa_precursor", ["h2_ppm", "vfa_alkalinity_ratio"]

        if "nh3_stress" in domain_flags:
            return "nh3_stress", ["nh3_free_mg_l", "nh4"]

        if "thermal_deviation" in domain_flags:
            return "thermal_deviation", ["temperature"]

        if "anaerobic_loss" in domain_flags:
            return "anaerobic_loss", ["orp", "ch4_pct"]

        if len(zscore_alerts) >= 3:
            return "cross_contamination", zscore_alerts[:5]

        if zscore_alerts:
            return "process_drift", zscore_alerts

        if if_score > 0.5:
            return "process_drift", list(self._avail_features[:3])

        return "normal", []

    def _build_details(
        self, current, zscore_alerts, domain_flags, if_score, z_scores
    ) -> str:
        parts = [f"IF={if_score:.3f}"]
        if zscore_alerts:
            parts.append("z_alerts=" + ",".join(
                f"{c}:{z_scores[c]:.1f}s" for c in zscore_alerts[:3]
            ))
        if domain_flags:
            parts.append("rules=" + ",".join(domain_flags))
        return " | ".join(parts)

    # ------------------------------------------------------------------
    def save(self, model_dir: str = "models/") -> None:
        import os
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(self.iforest, os.path.join(model_dir, "iforest.pkl"))
        joblib.dump(self.scaler,  os.path.join(model_dir, "scaler_anomaly.pkl"))
        joblib.dump({
            "stats":          self._stats,
            "avail_features": self._avail_features,
            "window_size":    self.window_size,
            "threshold":      self.threshold,
        }, os.path.join(model_dir, "anomaly_meta.pkl"))
        print(f"[anomaly] Saved to {model_dir}")

    def load(self, model_dir: str = "models/") -> None:
        import os
        self.iforest = joblib.load(os.path.join(model_dir, "iforest.pkl"))
        self.scaler  = joblib.load(os.path.join(model_dir, "scaler_anomaly.pkl"))
        meta = joblib.load(os.path.join(model_dir, "anomaly_meta.pkl"))
        self._stats           = meta["stats"]
        self._avail_features  = meta["avail_features"]
        self.window_size      = meta["window_size"]
        self.threshold        = meta["threshold"]
        self._trained = True
        print(f"[anomaly] Loaded from {model_dir}")


# ---------------------------------------------------------------------------
# CLI: train on dataset + validate on event scenarios
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    print("Loading training data...")
    df = pd.read_csv("data/training_data.csv", index_col=0, parse_dates=True)

    detector = AnomalyDetector(window_size=10, contamination=0.03, threshold=0.50)
    detector.fit(df)
    detector.save("models/")

    print("\n=== Detection on event scenarios ===\n")
    from data.sensor_simulator import BioReactorSimulator, SubstrateType

    sim = BioReactorSimulator(duration_hours=48, sampling_interval_seconds=30,
                               substrate_type=SubstrateType.LISIER_PORCIN,
                               include_anomalies=True, seed=42)
    df_demo = sim.generate()
    df_demo["hour"] = (df_demo.index - df_demo.index[0]).total_seconds() / 3600

    test_windows = {
        "h04 (stable)":         df_demo[df_demo.hour <= 4].tail(10),
        "h07 (H2 rising)":      df_demo[(df_demo.hour >= 6) & (df_demo.hour <= 7)].tail(10),
        "h11 (acidification)":  df_demo[(df_demo.hour >= 10) & (df_demo.hour <= 11)].tail(10),
        "h28 (temp drift)":     df_demo[(df_demo.hour >= 27) & (df_demo.hour <= 28)].tail(10),
        "h43 (viral peak)":     df_demo[(df_demo.hour >= 42) & (df_demo.hour <= 43)].tail(10),
    }

    for label, window in test_windows.items():
        if len(window) < 5:
            continue
        result = detector.detect(window)
        flag = "ANOMALY" if result.is_anomaly else "ok"
        print(f"  [{flag}] {label:25s} score={result.score:.3f}  "
              f"cat={result.category:20s}  {result.details}")
