"""
VIRIBIOTECH -- Shared application state (singleton pattern).
Holds the sensor buffer, loaded models, and current alert state.
"""
from __future__ import annotations

import sys
import os
import ctypes
from collections import deque

# Windows: preload torch DLLs before any ai.* import to avoid DLL init failure
# (Python 3.13 + PyTorch on Windows requires this when loading as a package)
if os.name == "nt":
    import site as _site
    for _sp in _site.getsitepackages():
        _dll_dir = os.path.join(_sp, "torch", "lib")
        if os.path.isdir(_dll_dir):
            for _dll in ("c10.dll", "torch_cpu.dll"):
                try:
                    ctypes.CDLL(os.path.join(_dll_dir, _dll))
                except OSError:
                    pass
            break
from datetime import datetime, timezone
from typing import Deque, Dict, Any, Optional, List

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai.predictor       import BioreactorPredictor
from ai.anomaly_detector import AnomalyDetector
from ai.controller      import BioReactorController, ControlAction
from ai.maintenance_predictor import MaintenancePredictor
from data.sensor_simulator import BioReactorSimulator, SubstrateType

# ---------------------------------------------------------------------------
# PLC State: tracks actuator setpoints
# ---------------------------------------------------------------------------

class PLCState:
    """Tracks current setpoints for all controllable actuators."""
    def __init__(self):
        self.feed_pump_adjustment = 0.0           # % adjustment
        self.temperature_setpoint = 53.0           # °C
        self.recirculation_ratio = 0.0             # 0-1
        self.enzyme_dose_adjustment = 0.0          # % adjustment


# ---------------------------------------------------------------------------
# Buffer: holds last 2h of readings (240 samples @ 30s)
# ---------------------------------------------------------------------------
BUFFER_SIZE = 240   # 2h @ 30s

class AppState:
    def __init__(self):
        self.buffer: Deque[Dict[str, Any]] = deque(maxlen=BUFFER_SIZE)
        self.alerts:  List[Dict[str, Any]] = []   # active alert log (last 100)
        self.last_action: Optional[ControlAction] = None
        self.last_prediction: Optional[Dict] = None
        self.last_anomaly: Optional[Dict] = None
        
        # PLC Actuators state (NEW)
        self.plc_state: PLCState = PLCState()

        # Models (loaded in lifespan)
        self.predictor:  Optional[BioreactorPredictor] = None
        self.detector:   Optional[AnomalyDetector]     = None
        self.controller: Optional[BioReactorController] = None
        self.maintenance_predictor: Optional[MaintenancePredictor] = None

        # Simulator (background data source)
        self.simulator: Optional[BioReactorSimulator] = None
        self._sim_df:   Optional[pd.DataFrame] = None
        self._sim_idx:  int = 0

    # ------------------------------------------------------------------
    def load_models(self, model_dir: str = "models/") -> None:
        self.predictor = BioreactorPredictor(model_dir=model_dir)
        try:
            self.predictor.load()
            print("[state] Predictor loaded")
        except FileNotFoundError:
            print("[state] No trained predictor found -- predictions will use physics fallback")
            self.predictor._trained = True   # allow fallback path

        self.detector = AnomalyDetector()
        try:
            self.detector.load(model_dir=model_dir)
            print("[state] Anomaly detector loaded")
        except Exception:
            print("[state] No anomaly detector found -- training inline on first 500 samples")

        self.controller = BioReactorController(self.predictor)

        self.maintenance_predictor = MaintenancePredictor()
        try:
            self.maintenance_predictor.load(model_dir=model_dir)
            print("[state] Maintenance predictor loaded")
        except Exception:
            print("[state] No maintenance predictor found -- using fallback predictions")

    def init_simulator(
        self,
        substrate: SubstrateType = SubstrateType.LISIER_PORCIN,
        duration_hours: int = 48,
        seed: int = 42,
    ) -> None:
        self.simulator = BioReactorSimulator(
            duration_hours=duration_hours,
            sampling_interval_seconds=30,
            substrate_type=substrate,
            include_anomalies=True,
            seed=seed,
        )
        self._sim_df  = self.simulator.generate()
        self._sim_idx = 0
        print(f"[state] Simulator ready: {len(self._sim_df)} samples, substrate={substrate.value}")

    # ------------------------------------------------------------------
    def next_reading(self) -> Optional[Dict[str, Any]]:
        """Return the next simulated reading (loops at end)."""
        if self._sim_df is None:
            return None
        if self._sim_idx >= len(self._sim_df):
            self._sim_idx = 0   # loop
        row = self._sim_df.iloc[self._sim_idx].to_dict()
        row["timestamp"] = datetime.now(timezone.utc).isoformat()
        row["sim_hour"]  = float(self._sim_idx * 30 / 3600)
        self._sim_idx += 1
        return row

    def push(self, reading: Dict[str, Any]) -> None:
        self.buffer.append(reading)

    def buffer_df(self) -> pd.DataFrame:
        if not self.buffer:
            return pd.DataFrame()
        return pd.DataFrame(list(self.buffer))

    def add_alert(self, alert: Dict[str, Any]) -> None:
        self.alerts.append(alert)
        if len(self.alerts) > 100:
            self.alerts.pop(0)

    def active_alerts(self) -> List[Dict]:
        """Return alerts from last 30 minutes."""
        return [a for a in self.alerts[-50:] if a.get("alert_level", 0) > 0]


# Singleton
state = AppState()
