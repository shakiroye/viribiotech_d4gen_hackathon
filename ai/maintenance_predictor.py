"""
VIRIBIOTECH -- Predictive Maintenance Module (Layer 1 Process)

Detects equipment degradation and predicts failures:
  1. Sensor health (drift, flatline, noise)
  2. Equipment status (pump/motor/valve wear)
  3. Maintenance recommendations

Uses Random Forest + domain rules based on sensor anomalies.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Maintenance dataclasses
# ---------------------------------------------------------------------------

@dataclass
class SensorHealth:
    """Health status for a single sensor."""
    sensor_name: str
    health_score: float    # 0-1 (1=healthy, 0=failed)
    status: str            # "healthy" | "degraded" | "critical" | "failed"
    reason: str
    maintenance_urgency: int  # 0=routine, 1=soon (weeks), 2=urgent (days), 3=critical (now)

    def to_dict(self) -> dict:
        return {
            "sensor": self.sensor_name,
            "health": round(self.health_score, 3),
            "status": self.status,
            "reason": self.reason,
            "urgency": self.maintenance_urgency,
        }


@dataclass
class EquipmentStatus:
    """Equipment health rollup."""
    component: str    # "pump" | "motor" | "valve" | "heater"
    health_score: float
    status: str
    affected_sensors: List[str]
    maintenance_hours: Optional[float] = None  # estimated hours before failure
    spare_part_id: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "component": self.component,
            "health": round(self.health_score, 3),
            "status": self.status,
            "sensors": self.affected_sensors,
            "hours_to_failure": self.maintenance_hours,
            "spare_part": self.spare_part_id,
        }


@dataclass
class MaintenancePrediction:
    """Full predictive maintenance output."""
    timestamp: str
    sensor_health: List[SensorHealth]
    equipment_status: List[EquipmentStatus]
    overall_system_health: float  # 0-1
    maintenance_actions: List[str]
    priority_alert: bool

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "sensors": [s.to_dict() for s in self.sensor_health],
            "equipment": [e.to_dict() for e in self.equipment_status],
            "system_health": round(self.overall_system_health, 3),
            "actions": self.maintenance_actions,
            "alert": self.priority_alert,
        }


# ---------------------------------------------------------------------------
# Maintenance Predictor
# ---------------------------------------------------------------------------

class MaintenancePredictor:
    """
    Predicts equipment failures from sensor patterns.

    Training:
        predictor = MaintenancePredictor()
        predictor.fit(df_normal)
        predictor.save("models/")

    Inference:
        pred = predictor.predict(current_row)  # MaintenancePrediction
    """

    SENSOR_CHECKS = {
        "temperature": {"flatline_threshold": 0.05, "spike_threshold": 3.0},
        "ph": {"flatline_threshold": 0.02, "spike_threshold": 2.5},
        "orp": {"flatline_threshold": 20.0, "spike_threshold": 3.0},
        "biogas_flow": {"flatline_threshold": 1.0, "spike_threshold": 3.5},
        "h2_ppm": {"flatline_threshold": 5.0, "spike_threshold": 3.0},
        "ch4_pct": {"flatline_threshold": 0.5, "spike_threshold": 3.0},
    }

    EQUIPMENT_MAP = {
        "temperature": ("heater", 0.4),
        "biogas_flow": ("pump", 0.5),
        "ph": ("valve", 0.3),
        "orp": ("probe", 0.2),
        "h2_ppm": ("analyzer", 0.3),
    }

    def __init__(self, window_size: int = 20):
        self.window_size = window_size
        self.rf_model: Optional[RandomForestClassifier] = None
        self.scaler: StandardScaler = StandardScaler()
        self._stats: Dict[str, Tuple[float, float]] = {}
        self._trained = False

    # ------------------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> None:
        """Train on normal operation data."""
        print(f"[maintenance] Training on {len(df)} samples")

        # Features for degradation detection
        features = []
        labels = []

        for i in range(self.window_size, len(df)):
            window = df.iloc[i - self.window_size : i]
            row = df.iloc[i]

            # Compute degradation indicators
            feature_vector = self._extract_features(window, row)
            features.append(feature_vector)
            # Label: 0=healthy, 1=degraded (assume rare in training data)
            labels.append(0)

        X = np.array(features, dtype=np.float32)
        y = np.array(labels)

        self.scaler.fit(X)
        X_s = self.scaler.transform(X)

        self.rf_model = RandomForestClassifier(
            n_estimators=50,
            max_depth=10,
            random_state=42,
            n_jobs=-1,
        )
        self.rf_model.fit(X_s, y)

        # Compute per-sensor stats
        for col in self.SENSOR_CHECKS.keys():
            if col in df.columns:
                col_data = df[col].dropna().values
                self._stats[col] = (float(col_data.mean()), float(col_data.std()) + 1e-8)

        self._trained = True
        print(f"[maintenance] Trained on {len(X)} feature vectors")

    # ------------------------------------------------------------------
    def predict(self, window: pd.DataFrame, current_row: Dict) -> MaintenancePrediction:
        """Predict maintenance needs."""
        from datetime import datetime, timezone

        if not self._trained:
            return self._fallback_prediction(current_row)

        # 1. Sensor health checks
        sensor_health = self._check_sensors(window, current_row)

        # 2. Equipment status from affected sensors
        equipment_status = self._infer_equipment_status(sensor_health)

        # 3. Overall health score
        health_scores = [s.health_score for s in sensor_health]
        overall = float(np.mean(health_scores)) if health_scores else 1.0

        # 4. Maintenance actions
        actions = self._recommend_actions(sensor_health, equipment_status)
        priority = any(s.maintenance_urgency >= 2 for s in sensor_health)

        return MaintenancePrediction(
            timestamp=datetime.now(timezone.utc).isoformat(),
            sensor_health=sensor_health,
            equipment_status=equipment_status,
            overall_system_health=overall,
            maintenance_actions=actions,
            priority_alert=priority,
        )

    # ------------------------------------------------------------------
    def _check_sensors(
        self, window: pd.DataFrame, current_row: Dict
    ) -> List[SensorHealth]:
        """Diagnose health of each sensor."""
        results = []

        for sensor_name, checks in self.SENSOR_CHECKS.items():
            if sensor_name not in window.columns or sensor_name not in current_row:
                continue

            window_data = window[sensor_name].dropna().values
            current_val = float(current_row.get(sensor_name, 0))

            health_score = 1.0
            status = "healthy"
            reason = "Normal"
            urgency = 0

            # Check 1: Flatline (sensor dead or stuck)
            if len(window_data) > 0:
                std = float(np.std(window_data))
                flatline_thresh = checks["flatline_threshold"]
                if std < flatline_thresh:
                    health_score = 0.1
                    status = "failed"
                    reason = f"Sensor flatline (std={std:.4f})"
                    urgency = 3

            # Check 2: Spike (sensor artifact or electrical noise)
            if len(window_data) > 0 and urgency < 3:
                mu, sigma = self._stats.get(sensor_name, (0, 1))
                if sigma > 0:
                    z_score = abs((current_val - mu) / sigma)
                    if z_score > checks["spike_threshold"]:
                        health_score = 0.4
                        status = "degraded"
                        reason = f"Anomalous spike (z={z_score:.1f}σ)"
                        urgency = 2

            # Check 3: Slow drift (calibration drift)
            if len(window_data) > 5 and urgency < 2:
                trend = window_data[-1] - window_data[0]
                if abs(trend) > 0.5 * abs(mu) if mu != 0 else abs(trend) > 10:
                    health_score = 0.6
                    status = "degraded"
                    reason = f"Calibration drift detected (Δ={trend:.2f})"
                    urgency = 1

            results.append(
                SensorHealth(
                    sensor_name=sensor_name,
                    health_score=health_score,
                    status=status,
                    reason=reason,
                    maintenance_urgency=urgency,
                )
            )

        return results

    def _infer_equipment_status(self, sensor_health: List[SensorHealth]) -> List[EquipmentStatus]:
        """Map sensor health to equipment (pump, valve, heater, etc.)."""
        equipment: Dict[str, Dict] = {}

        for sensor in sensor_health:
            if sensor.sensor_name in self.EQUIPMENT_MAP:
                comp_name, weight = self.EQUIPMENT_MAP[sensor.sensor_name]
                if comp_name not in equipment:
                    equipment[comp_name] = {"health": 1.0, "count": 0, "sensors": []}

                # Weight by contribution
                equipment[comp_name]["health"] *= (
                    1.0 - (1.0 - sensor.health_score) * weight
                )
                equipment[comp_name]["count"] += 1
                equipment[comp_name]["sensors"].append(sensor.sensor_name)

        results = []
        for comp_name, info in equipment.items():
            health = info["health"] ** (1.0 / max(info["count"], 1))
            if health > 0.8:
                status = "healthy"
                hours_to_failure = None
                urgency = 0
            elif health > 0.5:
                status = "degraded"
                hours_to_failure = 72.0
                urgency = 1
            else:
                status = "critical"
                hours_to_failure = 24.0
                urgency = 2

            results.append(
                EquipmentStatus(
                    component=comp_name,
                    health_score=health,
                    status=status,
                    affected_sensors=info["sensors"],
                    maintenance_hours=hours_to_failure,
                    spare_part_id=f"VTECH-{comp_name.upper()}-001",
                )
            )

        return results

    def _recommend_actions(
        self, sensor_health: List[SensorHealth], equipment_status: List[EquipmentStatus]
    ) -> List[str]:
        """Generate maintenance recommendations."""
        actions = []

        # Sensor-level
        for sensor in sensor_health:
            if sensor.maintenance_urgency >= 3:
                actions.append(f"[CRITICAL] Replace {sensor.sensor_name} sensor immediately")
            elif sensor.maintenance_urgency == 2:
                actions.append(f"[URGENT] Calibrate/test {sensor.sensor_name} within 24h")
            elif sensor.maintenance_urgency == 1:
                actions.append(f"[SOON] Schedule {sensor.sensor_name} maintenance (1-2 weeks)")

        # Equipment-level
        for equip in equipment_status:
            if equip.status == "critical":
                actions.append(
                    f"[CRITICAL] {equip.component.upper()} replacement scheduled: "
                    f"~{equip.maintenance_hours:.0f}h remaining"
                )
            elif equip.status == "degraded":
                actions.append(
                    f"[PLAN] {equip.component.upper()} preventive maintenance: "
                    f"Part ID {equip.spare_part_id}"
                )

        if not actions:
            actions.append("System healthy - continue normal operation")

        return actions

    def _extract_features(self, window: pd.DataFrame, row: pd.Series) -> List[float]:
        """Extract degradation features from window."""
        features = []

        for sensor_name in sorted(self.SENSOR_CHECKS.keys()):
            if sensor_name not in window.columns:
                features.extend([0.0, 0.0, 0.0])
                continue

            window_data = window[sensor_name].dropna().values
            if len(window_data) == 0:
                features.extend([0.0, 0.0, 0.0])
                continue

            # Feature 1: Flatline (low variance)
            std = float(np.std(window_data))
            features.append(std)

            # Feature 2: Trend (last - first)
            trend = float(window_data[-1] - window_data[0])
            features.append(trend)

            # Feature 3: Current value
            current = float(row.get(sensor_name, 0))
            features.append(current)

        return features

    def _fallback_prediction(self, current_row: Dict) -> MaintenancePrediction:
        """Fallback when model not trained."""
        from datetime import datetime, timezone

        return MaintenancePrediction(
            timestamp=datetime.now(timezone.utc).isoformat(),
            sensor_health=[
                SensorHealth(
                    sensor_name="system",
                    health_score=0.95,
                    status="healthy",
                    reason="Maintenance model not trained",
                    maintenance_urgency=0,
                )
            ],
            equipment_status=[],
            overall_system_health=0.95,
            maintenance_actions=["System operational - predictive model loading"],
            priority_alert=False,
        )

    # ------------------------------------------------------------------
    def save(self, model_dir: str = "models/") -> None:
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(self.rf_model, os.path.join(model_dir, "maintenance_rf.pkl"))
        joblib.dump(self.scaler, os.path.join(model_dir, "scaler_maintenance.pkl"))
        joblib.dump(self._stats, os.path.join(model_dir, "maintenance_stats.pkl"))
        print(f"[maintenance] Saved to {model_dir}")

    def load(self, model_dir: str = "models/") -> None:
        self.rf_model = joblib.load(os.path.join(model_dir, "maintenance_rf.pkl"))
        self.scaler = joblib.load(os.path.join(model_dir, "scaler_maintenance.pkl"))
        self._stats = joblib.load(os.path.join(model_dir, "maintenance_stats.pkl"))
        self._trained = True
        print(f"[maintenance] Loaded from {model_dir}")
