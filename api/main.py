"""
VIRIBIOTECH -- FastAPI backend (Layer 1-5)

Endpoints:
  GET  /status       -- reactor state (5 layers)
  GET  /metrics      -- last N readings
  POST /ingest       -- push a sensor reading
  GET  /prediction   -- multi-domain multi-horizon predictions
  GET  /actions      -- current corrective actions
  GET  /alerts       -- active alert log
  GET  /compliance   -- Layer 4 regulatory status
  GET  /fleet        -- Layer 3 Fleet KPIs
  GET  /economics    -- Layer 5 economic metrics
  POST /report       -- trigger Bedrock biosecurity report
  WS   /stream       -- WebSocket real-time feed

Background task: pulls from simulator at configurable speed and broadcasts.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys

# Load .env credentials before any AWS imports
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
except ImportError:
    pass
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.state     import state
from api.websocket import manager
from data.sensor_simulator import SubstrateType

# ---------------------------------------------------------------------------
# Lifespan: load models + init simulator
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    state.load_models(model_dir="models/")
    state.init_simulator(
        substrate=SubstrateType(os.getenv("SUBSTRATE", "lisier_porcin")),
        duration_hours=48,
        seed=42,
    )
    # Pre-fill buffer with first 120 samples (1h of history for LSTM)
    for _ in range(120):
        r = state.next_reading()
        if r:
            state.push(r)

    # Start background streaming task
    asyncio.create_task(_stream_loop())
    print("[api] Ready -- http://localhost:8000/docs")
    yield
    # Shutdown (nothing to clean up)


app = FastAPI(
    title="VIRIBIOTECH API",
    description="Smart bioreactor AI -- 5-layer architecture",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Background streaming loop
# ---------------------------------------------------------------------------

STREAM_INTERVAL = float(os.getenv("STREAM_INTERVAL_S", "2.0"))  # real seconds per sample

async def _stream_loop():
    """
    Pull one simulated reading every STREAM_INTERVAL seconds,
    run the full AI pipeline, and broadcast to WebSocket clients.
    """
    while True:
        await asyncio.sleep(STREAM_INTERVAL)
        reading = state.next_reading()
        if reading is None:
            continue

        state.push(reading)
        df = state.buffer_df()

        # Predictor (if enough history)
        prediction = None
        if state.predictor and state.predictor._trained and len(df) >= 120:
            try:
                prediction = state.predictor.predict(df.tail(200))
                state.last_prediction = prediction
            except Exception as e:
                pass

        # Controller
        action = state.controller.compute_actions(
            reading,
            prediction=prediction,
        )
        state.last_action = action

        # Anomaly detector
        anomaly = None
        if state.detector and state.detector._trained and len(df) >= 10:
            try:
                result = state.detector.detect(df.tail(10))
                anomaly = result.to_dict()
                state.last_anomaly = anomaly
            except Exception:
                pass

        # Log alert if any
        if action.alert_level > 0 or action.sanitary_alert_level > 0:
            state.add_alert({
                "timestamp":           reading["timestamp"],
                "alert_level":         action.alert_level,
                "sanitary_alert_level": action.sanitary_alert_level,
                "reason":              action.reason,
                "source":              action.source,
                "sim_hour":            reading.get("sim_hour", 0),
            })

        # Build broadcast payload
        payload = {
            "type":       "reading",
            "timestamp":  reading["timestamp"],
            "sim_hour":   reading.get("sim_hour", 0),
            # Key process indicators
            "ph":                   reading.get("ph"),
            "temperature":          reading.get("temperature"),
            "vfa_alkalinity_ratio": reading.get("vfa_alkalinity_ratio"),
            "h2_ppm":               reading.get("h2_ppm"),
            "ch4_production_rate":  reading.get("ch4_production_rate"),
            "nh3_free_mg_l":        reading.get("nh3_free_mg_l"),
            "alert_level":          action.alert_level,
            "sanitary_alert_level": action.sanitary_alert_level,
            # Fleet KPIs
            "SRI": reading.get("SRI"),
            "EYI": reading.get("EYI"),
            "SCP": reading.get("SCP"),
            "FRI": reading.get("FRI"),
            # Prediction summary
            "acidification_probability": prediction.get("acidification_probability") if prediction else None,
            "ch4_target_1h":             prediction.get("ch4_target_1h")             if prediction else None,
            # Anomaly
            "anomaly_score":   anomaly.get("anomaly_score")   if anomaly else None,
            "anomaly_category":anomaly.get("category")        if anomaly else None,
            "n_ws_clients":    manager.n_clients,
        }
        await manager.broadcast(payload)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", tags=["meta"])
def root():
    return {"service": "VIRIBIOTECH API", "version": "0.1.0", "docs": "/docs"}


@app.get("/status", tags=["process"])
def status():
    """Current reactor state across all 5 layers."""
    reading    = state.buffer[-1] if state.buffer else {}
    prediction = state.last_prediction or {}
    action     = state.last_action
    anomaly    = state.last_anomaly or {}

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "sim_hour":  reading.get("sim_hour", 0),
        # Layer 1 - Process
        "process": {
            "temperature":          reading.get("temperature"),
            "ph":                   reading.get("ph"),
            "orp":                  reading.get("orp"),
            "vfa_alkalinity_ratio": reading.get("vfa_alkalinity_ratio"),
            "h2_ppm":               reading.get("h2_ppm"),
            "ch4_pct":              reading.get("ch4_pct"),
            "ch4_production_rate":  reading.get("ch4_production_rate"),
            "methanogen_activity":  reading.get("methanogen_activity"),
            "inhibition_index":     reading.get("inhibition_index"),
            "nh3_free_mg_l":        reading.get("nh3_free_mg_l"),
            "alert_level":          reading.get("alert_level"),
            "sanitary_alert_level": reading.get("sanitary_alert_level"),
        },
        # Layer 2 - Asset (static for demo)
        "asset": {
            "serial_number": "VBIO-DEMO-001",
            "model":         "VIRIBIOTECH-MK1",
            "volume_m3":     50,
            "scale":         "pilot",
            "substrate_type": reading.get("substrate_type"),
        },
        # Layer 3 - Fleet KPIs
        "fleet": {
            "SRI": reading.get("SRI"),
            "EYI": reading.get("EYI"),
            "SCP": reading.get("SCP"),
            "FRI": reading.get("FRI"),
        },
        # Layer 4 - Regulatory
        "regulatory": {
            "spa_nonconformity_risk":      prediction.get("spa_nonconformity_risk"),
            "sanitary_nonconformity_risk": reading.get("sanitary_nonconformity_risk"),
            "helminth_survival_risk":      reading.get("helminth_survival_risk"),
            "salmonella_log_reduction":    reading.get("salmonella_log_reduction"),
            "ecoli_log_reduction":         reading.get("ecoli_log_reduction"),
            "residual_viral_load":         reading.get("residual_viral_load"),
            "traceability_score":          0.95,
            "digestate_status":            "by_product",
        },
        # Layer 5 - Economics
        "economics": {
            "revenue_eur_h": reading.get("revenue_eur_h"),
            "cost_eur_h":    reading.get("cost_eur_h"),
            "margin_eur_h":  reading.get("margin_eur_h"),
        },
        # AI outputs
        "controller": action.to_dict() if action else {},
        "anomaly":    anomaly,
    }


@app.get("/metrics", tags=["process"])
def metrics(n: int = Query(default=120, ge=1, le=240)):
    """Last N sensor readings."""
    data = list(state.buffer)[-n:]
    return {"count": len(data), "readings": data}


class SensorPayload(BaseModel):
    data: Dict[str, Any]


@app.post("/ingest", tags=["process"])
async def ingest(payload: SensorPayload):
    """Push an external sensor reading into the buffer."""
    reading = payload.data
    reading.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
    state.push(reading)
    return {"status": "ok", "buffer_size": len(state.buffer)}


@app.get("/prediction", tags=["ai"])
def prediction():
    """Latest multi-domain multi-horizon prediction."""
    if not state.last_prediction:
        raise HTTPException(status_code=503, detail="No prediction available yet (buffer warming up)")
    return state.last_prediction


@app.get("/actions", tags=["ai"])
def actions():
    """Current corrective action recommended by the AI controller."""
    if not state.last_action:
        raise HTTPException(status_code=503, detail="No action computed yet")
    return state.last_action.to_dict()


@app.get("/alerts", tags=["ai"])
def alerts(active_only: bool = Query(default=False)):
    """Alert log. Pass active_only=true for current alerts only."""
    items = state.active_alerts() if active_only else list(reversed(state.alerts[-50:]))
    return {"count": len(items), "alerts": items}


@app.get("/compliance", tags=["regulatory"])
def compliance():
    """Layer 4 regulatory compliance status."""
    reading    = state.buffer[-1] if state.buffer else {}
    prediction = state.last_prediction or {}
    temp       = reading.get("temperature", 53)

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        # SPA CE 1069/2009
        "spa_category":                    "CAT2",
        "process_method_validated":        True,
        "current_temp_compliant":          temp >= 52.0,
        "temperature_c":                   temp,
        "hygienization_threshold_c":       52.0,
        # Pathogen reduction
        "salmonella_log_reduction":        reading.get("salmonella_log_reduction"),
        "ecoli_log_reduction":             reading.get("ecoli_log_reduction"),
        "helminth_survival_risk":          reading.get("helminth_survival_risk"),
        "residual_viral_load_log":         reading.get("residual_viral_load"),
        "sanitary_nonconformity_risk":     reading.get("sanitary_nonconformity_risk"),
        "spa_nonconformity_risk":          prediction.get("spa_nonconformity_risk"),
        # Digestate
        "digestate_status":                "by_product" if reading.get("sanitary_nonconformity_risk", 1) < 0.3 else "quarantine",
        "phytotoxicity_risk":              0.08,
        # Traceability
        "traceability_complete":           True,
        "traceability_score":              0.95,
        "last_audit_date":                 "2026-05-15",
        # Alerts
        "sanitary_alert_level":            reading.get("sanitary_alert_level", 0),
    }


@app.get("/fleet", tags=["fleet"])
def fleet():
    """Layer 3 Fleet normalized KPIs."""
    reading = state.buffer[-1] if state.buffer else {}
    history = list(state.buffer)

    sri_vals = [r.get("SRI", 0) for r in history if r.get("SRI") is not None]
    eyi_vals = [r.get("EYI", 0) for r in history if r.get("EYI") is not None]
    scp_vals = [r.get("SCP", 1) for r in history if r.get("SCP") is not None]
    fri_vals = [r.get("FRI", 0) for r in history if r.get("FRI") is not None]

    def safe_avg(lst): return round(sum(lst) / len(lst), 4) if lst else None

    return {
        "timestamp":     datetime.now(timezone.utc).isoformat(),
        "reactor_id":    "VBIO-DEMO-001",
        "substrate_type": reading.get("substrate_type"),
        # Current KPIs
        "current": {
            "SRI": reading.get("SRI"),
            "EYI": reading.get("EYI"),
            "SCP": reading.get("SCP"),
            "FRI": reading.get("FRI"),
        },
        # Buffer averages (last 2h)
        "buffer_avg": {
            "SRI": safe_avg(sri_vals),
            "EYI": safe_avg(eyi_vals),
            "SCP": safe_avg(scp_vals),
            "FRI": safe_avg(fri_vals),
        },
        # Fleet context (mock for demo -- would come from central AI)
        "fleet_benchmark": {
            "fleet_scp_mean":  0.94,
            "fleet_sri_p95":   0.48,
            "fleet_eyi_mean":  0.07,
            "benchmarking_rank": 3,
            "total_reactors":  12,
        },
    }


@app.get("/economics", tags=["economics"])
def economics():
    """Layer 5 economic metrics."""
    history = [r for r in state.buffer if r.get("revenue_eur_h") is not None]
    if not history:
        raise HTTPException(status_code=503, detail="No economic data yet")

    rev  = [r["revenue_eur_h"] for r in history]
    cost = [r["cost_eur_h"]    for r in history]
    mar  = [r["margin_eur_h"]  for r in history]
    n    = len(history)

    return {
        "timestamp":          datetime.now(timezone.utc).isoformat(),
        "period_hours":       round(n * 30 / 3600, 2),
        "n_samples":          n,
        # Per-hour averages
        "avg_revenue_eur_h":  round(sum(rev)  / n, 4),
        "avg_cost_eur_h":     round(sum(cost) / n, 4),
        "avg_margin_eur_h":   round(sum(mar)  / n, 4),
        # Extrapolated daily
        "daily_revenue_eur":  round(sum(rev)  / n * 24, 2),
        "daily_cost_eur":     round(sum(cost) / n * 24, 2),
        "daily_margin_eur":   round(sum(mar)  / n * 24, 2),
        # Current snapshot
        "current_margin_eur_h": round(history[-1]["margin_eur_h"], 4),
        "current_ch4_rate_l_h": history[-1].get("ch4_production_rate"),
    }


@app.post("/demo/jump", tags=["demo"])
async def demo_jump(scenario: str = "acidification"):
    """
    Jump the simulator to a specific demo scenario instantly.
    scenario: 'stable' | 'h2_warning' | 'acidification' | 'temp_drift' | 'recovery'
    """
    targets = {
        "stable":        0,
        "h2_warning":    int(6.0  * 3600 / state.simulator.sampling_interval_seconds),
        "acidification": int(11.0 * 3600 / state.simulator.sampling_interval_seconds),
        "temp_drift":    int(27.0 * 3600 / state.simulator.sampling_interval_seconds),
        "nh3_spike":     int(34.0 * 3600 / state.simulator.sampling_interval_seconds),
        "recovery":      int(22.0 * 3600 / state.simulator.sampling_interval_seconds),
    }
    if scenario not in targets:
        raise HTTPException(status_code=400, detail=f"Unknown scenario. Choose: {list(targets)}")

    # Jump simulator index
    state._sim_idx = targets[scenario]
    # Pre-fill buffer with 120 readings (1h of context for LSTM)
    state.buffer.clear()
    for _ in range(120):
        r = state.next_reading()
        if r:
            state.push(r)

    sim_hour = state._sim_idx * state.simulator.sampling_interval_seconds / 3600
    return {
        "status":    "jumped",
        "scenario":  scenario,
        "sim_hour":  round(sim_hour, 1),
        "buffer":    len(state.buffer),
    }


@app.post("/report", tags=["ai"])
async def generate_report(background_tasks: BackgroundTasks):
    """Trigger AWS Bedrock biosecurity report generation (async)."""
    background_tasks.add_task(_run_bedrock_report)
    return {"status": "generating", "message": "Report generation started -- GET /report/latest"}


_latest_report: Dict[str, Any] = {}

@app.get("/report/latest", tags=["ai"])
def latest_report():
    if not _latest_report:
        raise HTTPException(status_code=404, detail="No report generated yet -- POST /report first")
    return _latest_report


def _build_report_metrics() -> Dict[str, Any]:
    reading    = state.buffer[-1] if state.buffer else {}
    prediction = state.last_prediction or {}
    return {
        "timestamp":      datetime.now(timezone.utc).isoformat(),
        "substrate_type": reading.get("substrate_type"),
        "sim_hour":       reading.get("sim_hour", 0),
        "process": {
            "temperature":          reading.get("temperature"),
            "ph":                   reading.get("ph"),
            "vfa_alkalinity_ratio": reading.get("vfa_alkalinity_ratio"),
            "h2_ppm":               reading.get("h2_ppm"),
            "ch4_production_rate":  reading.get("ch4_production_rate"),
            "nh3_free_mg_l":        reading.get("nh3_free_mg_l"),
            "methanogen_activity":  reading.get("methanogen_activity"),
            "inhibition_index":     reading.get("inhibition_index"),
            "alert_level":          reading.get("alert_level"),
            "sanitary_alert_level": reading.get("sanitary_alert_level"),
        },
        "hygienization": {
            "salmonella_log_reduction": reading.get("salmonella_log_reduction"),
            "ecoli_log_reduction":      reading.get("ecoli_log_reduction"),
            "helminth_survival_risk":   reading.get("helminth_survival_risk"),
            "residual_viral_load":      reading.get("residual_viral_load"),
            "spa_nonconformity_risk":   prediction.get("spa_nonconformity_risk"),
        },
        "fleet": {
            "SRI": reading.get("SRI"),
            "EYI": reading.get("EYI"),
            "SCP": reading.get("SCP"),
            "FRI": reading.get("FRI"),
        },
        "economics": {
            "margin_eur_h":  reading.get("margin_eur_h"),
            "revenue_eur_h": reading.get("revenue_eur_h"),
        },
        "recent_alerts": state.active_alerts()[-5:],
    }


def _sync_generate_report(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Blocking Bedrock call -- must run in thread pool, not event loop."""
    from ai.report_generator import ReportGenerator
    rpt = ReportGenerator().generate(metrics)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "report":       rpt.text,
        "bedrock_ok":   rpt.bedrock_ok,
        "model_used":   rpt.model_used,
        "sections":     rpt.sections,
        "metrics_used": metrics,
    }


async def _run_bedrock_report():
    global _latest_report
    metrics = _build_report_metrics()
    # asyncio.to_thread offloads the synchronous boto3 call to the thread pool
    # so the event loop stays free and the POST /report response is sent immediately
    _latest_report = await asyncio.to_thread(_sync_generate_report, metrics)


# ---------------------------------------------------------------------------
# Maintenance Predictive (NEW)
# ---------------------------------------------------------------------------

@app.get("/predictive/maintenance", tags=["maintenance"])
def get_maintenance_prediction():
    """Get predictive maintenance status for all equipment."""
    if not state.maintenance_predictor or len(state.buffer) < 20:
        return {
            "status": "initializing",
            "message": "Maintenance predictor loading...",
        }

    window = state.buffer_df().tail(20)
    current = state.buffer[-1] if state.buffer else {}

    try:
        pred = state.maintenance_predictor.predict(window, current)
        return pred.to_dict()
    except Exception as e:
        return {
            "error": str(e),
            "status": "prediction_failed",
        }


@app.post("/maintenance/log", tags=["maintenance"])
def log_maintenance_event(event_type: str, notes: str = ""):
    """Log manual maintenance event (e.g., sensor replaced, pump serviced)."""
    return {
        "logged": True,
        "event": event_type,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Batch Traceability (NEW)
# ---------------------------------------------------------------------------

@app.post("/batch/create", tags=["traceability"])
def create_batch(
    substrate_type: str,
    volume_liters: float,
    pathogen_load_salmonella_cfu_g: float = 1e6,
    pathogen_load_ecoli_cfu_g: float = 1e5,
):
    """Create new batch for processing."""
    from ai.batch_traceability import BatchTraceabilityManager

    mgr = BatchTraceabilityManager()
    batch_id = mgr.create_batch(
        substrate_type=substrate_type,
        volume_liters=volume_liters,
        incoming_pathogen_load={
            "Salmonella": pathogen_load_salmonella_cfu_g,
            "E.coli": pathogen_load_ecoli_cfu_g,
        },
    )

    return {
        "batch_id": batch_id,
        "status": "created",
        "substrate": substrate_type,
        "volume_liters": volume_liters,
    }


@app.get("/batch/{batch_id}", tags=["traceability"])
def get_batch_report(batch_id: str):
    """Get full compliance report for a batch."""
    from ai.batch_traceability import BatchTraceabilityManager

    mgr = BatchTraceabilityManager()
    report = mgr.get_batch_report(batch_id)

    if not report:
        raise HTTPException(status_code=404, detail=f"Batch {batch_id} not found")

    return report.to_dict()


@app.get("/batches/active", tags=["traceability"])
def list_active_batches():
    """List all active batches in processing."""
    from ai.batch_traceability import BatchTraceabilityManager

    mgr = BatchTraceabilityManager()
    batches = mgr.list_active_batches()

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "count": len(batches),
        "batches": batches,
    }


@app.post("/batch/{batch_id}/complete", tags=["traceability"])
def complete_batch(
    batch_id: str,
    log_reduction_salmonella: float = 5.0,
    log_reduction_ecoli: float = 4.8,
    spa_category: str = "CAT2_CONFORM",
):
    """Mark batch as complete and record pathogen reductions."""
    from ai.batch_traceability import BatchTraceabilityManager

    mgr = BatchTraceabilityManager()
    event = mgr.complete_batch(
        batch_id=batch_id,
        log_reductions={
            "Salmonella": log_reduction_salmonella,
            "E.coli": log_reduction_ecoli,
        },
        residual_pathogen_load={
            "Salmonella": 10.0,
            "E.coli": 5.0,
        },
        spa_category=spa_category,
    )

    return {
        "batch_id": batch_id,
        "status": "completed",
        "log_reductions": event.log_reductions,
        "spa_category": event.spa_category,
    }


# ---------------------------------------------------------------------------
# AUTONOMOUS CONTROL -- IA Direct Actuation (NEW)
# ---------------------------------------------------------------------------

class ActuatorCommand(BaseModel):
    """Command sent by AI to control reactor actuators."""
    actuator_type: str  # "feed_pump" | "temp_setpoint" | "recirculation" | "enzyme_dose"
    value: float        # setpoint or adjustment
    reason: str         # why this command
    override_allowed: bool = True  # operator can override


@app.post("/plc/actuator/feed_pump", tags=["control"])
def set_feed_pump(adjustment_pct: float):
    """
    AI autonomously adjusts feed pump flow rate.
    
    Args:
        adjustment_pct: -100 to +100 (% adjustment from nominal)
    
    Returns:
        Confirmation with setpoint, timestamp, reason
    """
    if not -100 <= adjustment_pct <= 100:
        raise HTTPException(status_code=422, detail="adjustment_pct must be -100 to +100")
    
    action = state.last_action
    if not action:
        raise HTTPException(status_code=503, detail="No action available")
    
    reason = action.reason or f"Feed pump adjustment: {adjustment_pct:+.0f}%"
    
    state.plc_state.feed_pump_adjustment = adjustment_pct
    
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "actuator": "feed_pump",
        "setpoint_pct": adjustment_pct,
        "reason": reason,
        "source": action.source,
        "status": "executed",
    }


@app.post("/plc/actuator/temperature", tags=["control"])
def set_temperature_setpoint(setpoint_c: float):
    """
    AI autonomously adjusts reactor temperature setpoint.
    
    Args:
        setpoint_c: target temperature in °C (48-65)
    
    Returns:
        Confirmation with new setpoint
    """
    if not 48 <= setpoint_c <= 65:
        raise HTTPException(status_code=422, detail="setpoint_c must be 48-65°C")
    
    action = state.last_action
    if not action:
        raise HTTPException(status_code=503, detail="No action available")
    
    reason = action.reason or f"Temperature setpoint: {setpoint_c:.1f}°C"
    
    state.plc_state.temperature_setpoint = setpoint_c
    
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "actuator": "heating_element",
        "setpoint_c": setpoint_c,
        "reason": reason,
        "source": action.source,
        "status": "executed",
    }


@app.post("/plc/actuator/recirculation", tags=["control"])
def set_recirculation(dilution_ratio: float):
    """
    AI autonomously triggers recirculation/dilution.
    
    Args:
        dilution_ratio: 0.0-1.0 (fraction of reactor to recirculate)
    
    Returns:
        Confirmation with dilution parameters
    """
    if not 0 <= dilution_ratio <= 1:
        raise HTTPException(status_code=422, detail="dilution_ratio must be 0-1")
    
    action = state.last_action
    if not action:
        raise HTTPException(status_code=503, detail="No action available")
    
    reason = action.reason or f"Recirculation/dilution: {dilution_ratio:.1%}"
    
    state.plc_state.recirculation_ratio = dilution_ratio
    
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "actuator": "recirculation_pump",
        "dilution_ratio": dilution_ratio,
        "reason": reason,
        "source": action.source,
        "status": "executed",
    }


@app.post("/plc/actuator/enzyme_dose", tags=["control"])
def inject_enzyme(dose_adjustment_pct: float):
    """
    AI autonomously injects enzymatic catalyst.
    
    Args:
        dose_adjustment_pct: -50 to +100 (% adjustment)
    
    Returns:
        Confirmation with injection details
    """
    if not -50 <= dose_adjustment_pct <= 100:
        raise HTTPException(status_code=422, detail="dose_adjustment_pct must be -50 to +100")
    
    action = state.last_action
    if not action:
        raise HTTPException(status_code=503, detail="No action available")
    
    reason = action.reason or f"Enzyme dose: {dose_adjustment_pct:+.0f}%"
    
    state.plc_state.enzyme_dose_adjustment = dose_adjustment_pct
    
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "actuator": "enzyme_injector",
        "dose_adjustment_pct": dose_adjustment_pct,
        "reason": reason,
        "source": action.source,
        "status": "injected",
    }


@app.get("/plc/actuator/status", tags=["control"])
def get_actuator_status():
    """Get current state of all actuators (feedback)."""
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "feed_pump_adjustment_pct": state.plc_state.feed_pump_adjustment,
        "temperature_setpoint_c": state.plc_state.temperature_setpoint,
        "recirculation_ratio": state.plc_state.recirculation_ratio,
        "enzyme_dose_adjustment_pct": state.plc_state.enzyme_dose_adjustment,
    }


@app.post("/plc/actuator/override", tags=["control"])
def operator_override(
    actuator_type: str,
    new_value: float,
    reason: str = "Operator manual override",
):
    """
    Operator manually overrides AI decision (human-in-the-loop).
    
    Args:
        actuator_type: feed_pump | temperature | recirculation | enzyme_dose
        new_value: new setpoint
        reason: why operator is overriding
    
    Returns:
        Override confirmation
    """
    mapping = {
        "feed_pump": "feed_pump_adjustment",
        "temperature": "temperature_setpoint",
        "recirculation": "recirculation_ratio",
        "enzyme_dose": "enzyme_dose_adjustment",
    }
    
    if actuator_type not in mapping:
        raise HTTPException(status_code=422, detail=f"Unknown actuator: {actuator_type}")
    
    attr_name = mapping[actuator_type]
    setattr(state.plc_state, attr_name, new_value)
    
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "actuator": actuator_type,
        "override_value": new_value,
        "reason": reason,
        "override_by": "OPERATOR",
        "status": "overridden",
    }


# ---------------------------------------------------------------------------
# WebSocket
# ---------------------------------------------------------------------------

@app.websocket("/stream")
async def websocket_stream(ws: WebSocket):
    """Real-time stream of sensor readings + predictions."""
    await manager.connect(ws)
    # Send last 60 readings as catch-up on connect
    catchup = list(state.buffer)[-60:]
    for r in catchup:
        try:
            await ws.send_text(json.dumps({"type": "catchup", **r}, default=str))
        except Exception:
            break
    try:
        while True:
            await ws.receive_text()   # keep connection alive (ping)
    except WebSocketDisconnect:
        manager.disconnect(ws)


# ---------------------------------------------------------------------------
# Dev runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=False)
