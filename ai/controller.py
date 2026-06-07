"""
VIRIBIOTECH -- BioReactor Controller (Layer 1 AI supervisory)

Two priority levels:
  Level 0  PLC rules  : hard-wired thresholds, executed ALWAYS, independent of AI.
                        The AI NEVER overrides these. (Note technique: mode dégradé obligatoire)
  Level 1  AI actions : proactive corrections based on predictor output.
                        Executed only when predictions are available and Level 0 is not critical.

Interface:
    controller = BioReactorController(predictor)
    action = controller.compute_actions(current_row, prediction)
    # ControlAction: temp_setpoint_adjust, feed_flow_adjust, alert_level, reason, ...
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Action dataclass (mirrors schemas.ControlAction)
# ---------------------------------------------------------------------------

@dataclass
class ControlAction:
    timestamp:            datetime
    alert_level:          int    # 0=OK 1=Warning 2=Critical 3=Quarantine
    sanitary_alert_level: int    # 0=OK 1=Warning 2=Critical
    reason:               str
    source:               str    # "PLC_RULE" | "AI_SUPERVISORY"

    # Thermal
    temp_setpoint_adjust:   Optional[float] = None
    hygienization_trigger:  bool = False
    hygienization_hold_min: Optional[float] = None

    # Hydraulic
    feed_flow_adjust:   Optional[float] = None
    dilution_ratio:     Optional[float] = None

    # Biological
    enzyme_dose_adjust: Optional[float] = None
    inoculum_injection: Optional[float] = None

    # Sanitary
    quarantine_lot:  bool = False
    block_output:    bool = False

    # Maintenance
    equipment_maintenance_alert: bool = False
    sensor_health_score:         Optional[float] = None
    maintenance_reason:          Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None and v is not False}

    def __str__(self) -> str:
        active = {k: v for k, v in self.__dict__.items()
                  if v not in (None, False) and k not in ("timestamp", "reason", "source")}
        return f"[{self.source}] alert={self.alert_level} | {self.reason} | {active}"


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------

class BioReactorController:
    """
    Two-layer control logic.

    Level 0 (PLC-equivalent): hard rules on current sensor values.
              Always runs. AI CANNOT override these.
    Level 1 (AI supervisory): proactive actions from predictions.
              Only fires when Level 0 is non-critical (alert < 2).
    """

    # ---- Level 0 thresholds (from Note technique + domain expertise) ----
    VFA_ALK_WARN     = 0.25   # start watching
    VFA_ALK_CRITICAL = 0.35   # reduce OLR
    VFA_ALK_QUARANT  = 0.60   # stop feed
    PH_WARN          = 6.8
    PH_CRITICAL      = 6.5
    PH_QUARANTINE    = 6.0
    H2_WARN_PPM      = 100    # early warning
    H2_CRITICAL_PPM  = 200    # precursor confirmed
    TEMP_SANIT_MIN   = 52.0   # thermophilic threshold
    TEMP_SANIT_CRIT  = 50.0   # SPA non-conformance
    ORP_AEROBIC      = -150   # mV -- anaerobic condition lost
    INHIBITION_CRIT  = 0.65

    # ---- Level 1 thresholds (AI proactive) ----
    ACID_PROB_WARN       = 0.30
    ACID_PROB_CRIT       = 0.55
    NH3_INHIB_WARN       = 0.25
    SPA_RISK_WARN        = 0.30
    PROD_DROP_RISK_WARN  = 0.35

    def __init__(self, predictor=None):
        self.predictor = predictor
        self._action_history: List[ControlAction] = []

    # ------------------------------------------------------------------
    def compute_actions(
        self,
        sensors: Dict[str, float],
        prediction: Optional[Dict[str, Any]] = None,
    ) -> ControlAction:
        """
        Main entry point. Returns the highest-priority action.

        sensors    : current SensorReading as dict
        prediction : output of BioreactorPredictor.predict() (optional)
        """
        ts = datetime.now(timezone.utc)

        # Level 0 always runs first
        action = self._plc_rules(sensors, ts)

        # Level 1 only when process is not already critical/quarantine
        if action.alert_level < 2 and prediction is not None:
            ai_action = self._ai_supervisory(sensors, prediction, ts)
            # Escalate alert if AI detects emerging risk
            if ai_action.alert_level > action.alert_level:
                action = ai_action
            else:
                # Merge non-conflicting AI adjustments onto PLC baseline
                action = self._merge(action, ai_action)

        self._action_history.append(action)
        return action

    # ------------------------------------------------------------------
    # Level 0 -- PLC rules
    # ------------------------------------------------------------------

    def _plc_rules(self, s: Dict[str, float], ts: datetime) -> ControlAction:
        ratio   = s.get("vfa_alkalinity_ratio", 0)
        ph      = s.get("ph", 7.2)
        h2      = s.get("h2_ppm", 0)
        temp    = s.get("temperature", 53)
        orp     = s.get("orp", -350)
        inhib   = s.get("inhibition_index", 0)

        reasons = []
        alert   = 0
        san_alert = 0

        # ---- Sanitary first (temperature) ----
        if temp < self.TEMP_SANIT_CRIT:
            san_alert = 2
            reasons.append(f"T={temp:.1f}C < {self.TEMP_SANIT_CRIT}C (SPA non-conformance)")
        elif temp < self.TEMP_SANIT_MIN:
            san_alert = 1
            reasons.append(f"T={temp:.1f}C < {self.TEMP_SANIT_MIN}C (hygienization risk)")

        # ---- Quarantine conditions ----
        if ph < self.PH_QUARANTINE or ratio > self.VFA_ALK_QUARANT or inhib > 0.80:
            alert = 3
            reasons.insert(0, f"QUARANTINE: pH={ph:.2f} VFA/Alk={ratio:.3f} inhib={inhib:.2f}")
            return ControlAction(
                timestamp=ts, alert_level=3, sanitary_alert_level=san_alert,
                reason=" | ".join(reasons), source="PLC_RULE",
                feed_flow_adjust=-999,   # stop feed
                block_output=True,
                quarantine_lot=True,
            )

        # ---- Critical conditions ----
        if ph < self.PH_CRITICAL or ratio > self.VFA_ALK_CRITICAL:
            alert = 2
            reasons.insert(0, f"CRITICAL: pH={ph:.2f} VFA/Alk={ratio:.3f}")
            return ControlAction(
                timestamp=ts, alert_level=2, sanitary_alert_level=san_alert,
                reason=" | ".join(reasons), source="PLC_RULE",
                feed_flow_adjust=-0.30,  # -30% feed
                temp_setpoint_adjust=0,  # hold temperature
            )

        # ---- Warning conditions ----
        if (ph < self.PH_WARN or ratio > self.VFA_ALK_WARN
                or h2 > self.H2_CRITICAL_PPM or orp > self.ORP_AEROBIC):
            alert = 1
            if ratio > self.VFA_ALK_WARN:
                reasons.append(f"VFA/Alk={ratio:.3f}>{self.VFA_ALK_WARN}")
            if ph < self.PH_WARN:
                reasons.append(f"pH={ph:.2f}<{self.PH_WARN}")
            if h2 > self.H2_CRITICAL_PPM:
                reasons.append(f"H2={h2:.0f}ppm (precursor)")
            if orp > self.ORP_AEROBIC:
                reasons.append(f"ORP={orp:.0f}mV (anaerobic loss risk)")

        # ---- H2 early warning (level 1 but flagged) ----
        if h2 > self.H2_WARN_PPM and alert == 0:
            alert = 1
            reasons.append(f"H2={h2:.0f}ppm early warning (VFA build-up in ~2h)")

        if not reasons:
            reasons.append("Normal operation")

        return ControlAction(
            timestamp=ts,
            alert_level=alert,
            sanitary_alert_level=san_alert,
            reason=" | ".join(reasons),
            source="PLC_RULE",
        )

    # ------------------------------------------------------------------
    # Level 1 -- AI supervisory
    # ------------------------------------------------------------------

    def _ai_supervisory(
        self,
        s: Dict[str, float],
        pred: Dict[str, Any],
        ts: datetime,
    ) -> ControlAction:
        actions: Dict[str, Any] = {}
        reasons = []
        alert   = 0
        san_alert = 0

        acid_prob = pred.get("acidification_probability", 0)
        nh3_inhib = pred.get("ammonia_inhibition_probability", 0)
        spa_risk  = pred.get("spa_nonconformity_risk", 0)
        prod_drop = pred.get("production_drop_risk", 0)
        ch4_1h    = pred.get("ch4_target_1h", 0)
        ch4_24h   = pred.get("ch4_target_24h", 0)
        temp      = s.get("temperature", 53)

        # ---- Predicted acidification ----
        if acid_prob > self.ACID_PROB_CRIT:
            alert = 2
            reasons.append(f"Acid.risk={acid_prob:.2f} -> reduce OLR + increase recirculation")
            actions["feed_flow_adjust"]   = -0.20   # -20% feed
            actions["dilution_ratio"]     = 0.15    # dilute 15%
            actions["enzyme_dose_adjust"] = +0.3    # boost cellulases
        elif acid_prob > self.ACID_PROB_WARN:
            alert = 1
            reasons.append(f"Acid.risk={acid_prob:.2f} -> watch VFA/Alk")
            actions["feed_flow_adjust"] = -0.10

        # ---- NH3 inhibition risk ----
        if nh3_inhib > self.NH3_INHIB_WARN:
            alert = max(alert, 1)
            reasons.append(f"NH3 inhib={nh3_inhib:.2f} -> dilute + reduce protein load")
            actions["feed_flow_adjust"] = min(actions.get("feed_flow_adjust", 0), -0.15)
            actions["dilution_ratio"]   = max(actions.get("dilution_ratio", 0), 0.20)

        # ---- SPA / sanitary risk ----
        if spa_risk > self.SPA_RISK_WARN:
            san_alert = max(san_alert, 1)
            reasons.append(f"SPA risk={spa_risk:.2f} -> extend hygienization hold")
            actions["hygienization_trigger"]  = True
            actions["hygienization_hold_min"] = 90.0  # extend to 90 min

        # ---- Temperature compensation for sanitary ----
        if temp < self.TEMP_SANIT_MIN + 1.0 and san_alert == 0:
            san_alert = 1
            delta = self.TEMP_SANIT_MIN + 1.5 - temp
            reasons.append(f"T={temp:.1f}C near threshold -> raise setpoint +{delta:.1f}C")
            actions["temp_setpoint_adjust"] = round(delta, 1)

        # ---- CH4 production drop ----
        if prod_drop > self.PROD_DROP_RISK_WARN:
            if "feed_flow_adjust" not in actions:
                actions["feed_flow_adjust"] = -0.10
            reasons.append(f"CH4 drop risk={prod_drop:.2f} (1h={ch4_1h:.0f} vs 24h={ch4_24h:.0f} L/h)")
            actions["inoculum_injection"] = 0.3

        if not reasons:
            reasons.append("No AI corrective action needed")

        return ControlAction(
            timestamp=ts,
            alert_level=alert,
            sanitary_alert_level=san_alert,
            reason=" | ".join(reasons),
            source="AI_SUPERVISORY",
            **{k: v for k, v in actions.items() if v not in (None, False)},
        )

    # ------------------------------------------------------------------
    def _merge(self, base: ControlAction, ai: ControlAction) -> ControlAction:
        """Overlay non-None AI fields onto the PLC base action."""
        for attr in ["temp_setpoint_adjust", "feed_flow_adjust", "dilution_ratio",
                     "enzyme_dose_adjust", "inoculum_injection",
                     "hygienization_trigger", "hygienization_hold_min"]:
            ai_val = getattr(ai, attr, None)
            if ai_val not in (None, False):
                setattr(base, attr, ai_val)

        if ai.sanitary_alert_level > base.sanitary_alert_level:
            base.sanitary_alert_level = ai.sanitary_alert_level

        if ai.reason != "No AI corrective action needed":
            base.reason += " | AI: " + ai.reason

        return base

    # ------------------------------------------------------------------
    def recent_actions(self, n: int = 10) -> List[Dict]:
        return [a.to_dict() for a in self._action_history[-n:]]


# ---------------------------------------------------------------------------
# CLI smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import pandas as pd, sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    ctrl = BioReactorController()

    scenarios = [
        ("Normal",       {"vfa_alkalinity_ratio": 0.18, "ph": 7.4, "h2_ppm": 22,  "temperature": 53.2, "orp": -340, "inhibition_index": 0.05}),
        ("H2 warning",   {"vfa_alkalinity_ratio": 0.22, "ph": 7.3, "h2_ppm": 130, "temperature": 52.8, "orp": -320, "inhibition_index": 0.08}),
        ("Acidification",{"vfa_alkalinity_ratio": 0.42, "ph": 6.4, "h2_ppm": 195, "temperature": 52.5, "orp": -280, "inhibition_index": 0.45}),
        ("Temp drift",   {"vfa_alkalinity_ratio": 0.15, "ph": 7.5, "h2_ppm": 25,  "temperature": 48.5, "orp": -350, "inhibition_index": 0.02}),
        ("Quarantine",   {"vfa_alkalinity_ratio": 0.70, "ph": 5.8, "h2_ppm": 350, "temperature": 52.0, "orp": -200, "inhibition_index": 0.85}),
    ]

    print("=== Controller smoke-test ===\n")
    for name, s in scenarios:
        action = ctrl.compute_actions(s)
        print(f"[{name:15s}] {action}")
