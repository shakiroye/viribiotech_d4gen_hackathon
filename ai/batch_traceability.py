"""
VIRIBIOTECH -- Batch Traceability Module (Layer 2 Asset)

Tracks complete batch lifecycle:
  1. Substrate ingestion (provenance, incoming testing)
  2. Processing history (time in reactor, conditions)
  3. Digestat release (pathogen reductions, compliance status)
  4. Audit trail for regulatory compliance (CE 1069/2009)

Uses SQLite for persistent storage with JSON export for reports.
"""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Batch dataclasses
# ---------------------------------------------------------------------------

@dataclass
class BatchIngestionEvent:
    """Record of substrate intake."""
    batch_id: str
    substrate_type: str  # "lisier_porcin", "digestat_compost", "boues_epuration", etc.
    volume_liters: float
    moisture_pct: float
    incoming_pathogen_load: Dict[str, float]  # Salmonella cfu/g, E.coli cfu/g, etc.
    ingestion_timestamp: str
    operator_id: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BatchProcessingEvent:
    """Record of processing history."""
    batch_id: str
    event_type: str  # "start_digestion", "thermal_hold", "anomaly", "recovery"
    timestamp: str
    temperature_avg: float
    ph_avg: float
    processing_hours: float
    alert_level: int
    notes: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BatchReleaseEvent:
    """Record of digestat release/compliance."""
    batch_id: str
    release_timestamp: str
    volume_liters: float
    residual_pathogen_load: Dict[str, float]  # Salmonella, E.coli, etc.
    log_reductions: Dict[str, float]  # {"Salmonella": 5.2, "E.coli": 4.8}
    spa_category: str  # "CAT2_CONFORM", "CAT2_NONCONFORM", "CAT3", etc.
    digestat_use: str  # "agronomic_application", "quarantine", "further_treatment"
    cert_number: Optional[str] = None
    operator_id: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BatchComplianceReport:
    """Summary of batch compliance status."""
    batch_id: str
    status: str  # "in_process", "compliant", "non_compliant", "quarantine"
    ingestion_event: BatchIngestionEvent
    processing_events: List[BatchProcessingEvent]
    release_event: Optional[BatchReleaseEvent]
    total_processing_hours: float
    compliance_score: float  # 0-1
    generated_at: str

    def to_dict(self) -> dict:
        return {
            "batch_id": self.batch_id,
            "status": self.status,
            "compliance_score": round(self.compliance_score, 3),
            "ingestion": self.ingestion_event.to_dict(),
            "processing": [e.to_dict() for e in self.processing_events],
            "release": self.release_event.to_dict() if self.release_event else None,
            "total_hours": self.total_processing_hours,
            "generated_at": self.generated_at,
        }


# ---------------------------------------------------------------------------
# Batch Traceability Manager
# ---------------------------------------------------------------------------

class BatchTraceabilityManager:
    """
    Manages batch lifecycle and compliance tracking.

    Usage:
        mgr = BatchTraceabilityManager("data/traceability.db")
        batch_id = mgr.create_batch("lisier_porcin", 500.0, {...pathogen_loads})
        mgr.log_processing_event(batch_id, "start_digestion", temp=53.0, ph=7.3)
        report = mgr.complete_batch(batch_id, {...log_reductions})
    """

    def __init__(self, db_path: str = "data/traceability.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        """Create database schema if not exists."""
        os.makedirs(os.path.dirname(self.db_path) if os.path.dirname(self.db_path) else ".", exist_ok=True)

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Batches table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS batches (
                    batch_id TEXT PRIMARY KEY,
                    substrate_type TEXT NOT NULL,
                    status TEXT DEFAULT 'in_process',
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    compliance_score REAL DEFAULT 0.5,
                    compliance_status TEXT
                )
            """)

            # Ingestion events
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS ingestion_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL,
                    substrate_type TEXT,
                    volume_liters REAL,
                    moisture_pct REAL,
                    incoming_pathogen_load TEXT,
                    timestamp TEXT NOT NULL,
                    operator_id TEXT,
                    FOREIGN KEY(batch_id) REFERENCES batches(batch_id)
                )
            """)

            # Processing events
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS processing_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL,
                    event_type TEXT,
                    timestamp TEXT NOT NULL,
                    temperature_avg REAL,
                    ph_avg REAL,
                    processing_hours REAL,
                    alert_level INTEGER,
                    notes TEXT,
                    FOREIGN KEY(batch_id) REFERENCES batches(batch_id)
                )
            """)

            # Release events
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS release_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL UNIQUE,
                    volume_liters REAL,
                    residual_pathogen_load TEXT,
                    log_reductions TEXT,
                    spa_category TEXT,
                    digestat_use TEXT,
                    timestamp TEXT NOT NULL,
                    cert_number TEXT,
                    operator_id TEXT,
                    FOREIGN KEY(batch_id) REFERENCES batches(batch_id)
                )
            """)

            conn.commit()
            print(f"[traceability] Initialized database: {self.db_path}")

    # ------------------------------------------------------------------
    def create_batch(
        self,
        substrate_type: str,
        volume_liters: float,
        incoming_pathogen_load: Dict[str, float],
        moisture_pct: float = 80.0,
        operator_id: Optional[str] = None,
    ) -> str:
        """Create new batch and record ingestion."""
        import uuid

        batch_id = f"BATCH-{datetime.now().strftime('%Y%m%d%H%M%S')}-{str(uuid.uuid4())[:8].upper()}"
        now = datetime.now(timezone.utc).isoformat()

        event = BatchIngestionEvent(
            batch_id=batch_id,
            substrate_type=substrate_type,
            volume_liters=volume_liters,
            moisture_pct=moisture_pct,
            incoming_pathogen_load=incoming_pathogen_load,
            ingestion_timestamp=now,
            operator_id=operator_id,
        )

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Create batch record
            cursor.execute(
                """
                INSERT INTO batches (batch_id, substrate_type, created_at, status)
                VALUES (?, ?, ?, 'in_process')
                """,
                (batch_id, substrate_type, now),
            )

            # Record ingestion event
            cursor.execute(
                """
                INSERT INTO ingestion_events
                (batch_id, substrate_type, volume_liters, moisture_pct,
                 incoming_pathogen_load, timestamp, operator_id)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    batch_id,
                    substrate_type,
                    volume_liters,
                    moisture_pct,
                    json.dumps(incoming_pathogen_load),
                    now,
                    operator_id,
                ),
            )

            conn.commit()

        print(f"[traceability] Created batch: {batch_id}")
        return batch_id

    # ------------------------------------------------------------------
    def log_processing_event(
        self,
        batch_id: str,
        event_type: str,
        temperature_avg: float,
        ph_avg: float,
        processing_hours: float,
        alert_level: int = 0,
        notes: str = "",
    ) -> None:
        """Log processing checkpoint."""
        now = datetime.now(timezone.utc).isoformat()

        event = BatchProcessingEvent(
            batch_id=batch_id,
            event_type=event_type,
            timestamp=now,
            temperature_avg=temperature_avg,
            ph_avg=ph_avg,
            processing_hours=processing_hours,
            alert_level=alert_level,
            notes=notes,
        )

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO processing_events
                (batch_id, event_type, timestamp, temperature_avg, ph_avg,
                 processing_hours, alert_level, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    batch_id,
                    event_type,
                    now,
                    temperature_avg,
                    ph_avg,
                    processing_hours,
                    alert_level,
                    notes,
                ),
            )
            conn.commit()

        print(f"[traceability] Logged {event_type} for {batch_id}")

    # ------------------------------------------------------------------
    def complete_batch(
        self,
        batch_id: str,
        log_reductions: Dict[str, float],
        residual_pathogen_load: Dict[str, float],
        spa_category: str = "CAT2_CONFORM",
        digestat_use: str = "agronomic_application",
        cert_number: Optional[str] = None,
        operator_id: Optional[str] = None,
    ) -> BatchReleaseEvent:
        """Complete batch and record release event."""
        now = datetime.now(timezone.utc).isoformat()

        # Get batch info
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT volume_liters FROM ingestion_events WHERE batch_id = ? LIMIT 1", (batch_id,))
            row = cursor.fetchone()
            volume = row[0] if row else 0.0

        event = BatchReleaseEvent(
            batch_id=batch_id,
            release_timestamp=now,
            volume_liters=volume,
            residual_pathogen_load=residual_pathogen_load,
            log_reductions=log_reductions,
            spa_category=spa_category,
            digestat_use=digestat_use,
            cert_number=cert_number,
            operator_id=operator_id,
        )

        # Determine compliance status
        spa_compliant = "CONFORM" in spa_category
        all_reductions_ok = all(v >= 4.0 for v in log_reductions.values())
        status = "compliant" if (spa_compliant and all_reductions_ok) else "non_compliant"
        compliance_score = float(np.mean(list(log_reductions.values())) / 5.0) if log_reductions else 0.5

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Record release
            cursor.execute(
                """
                INSERT INTO release_events
                (batch_id, volume_liters, residual_pathogen_load, log_reductions,
                 spa_category, digestat_use, timestamp, cert_number, operator_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    batch_id,
                    volume,
                    json.dumps(residual_pathogen_load),
                    json.dumps(log_reductions),
                    spa_category,
                    digestat_use,
                    now,
                    cert_number,
                    operator_id,
                ),
            )

            # Update batch status
            cursor.execute(
                """
                UPDATE batches
                SET status = ?, compliance_score = ?, completed_at = ?,
                    compliance_status = ?
                WHERE batch_id = ?
                """,
                (status, compliance_score, now, status, batch_id),
            )

            conn.commit()

        print(f"[traceability] Completed batch {batch_id}: {status}")
        return event

    # ------------------------------------------------------------------
    def get_batch_report(self, batch_id: str) -> Optional[BatchComplianceReport]:
        """Generate full compliance report for a batch."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            # Get ingestion
            cursor.execute("SELECT * FROM ingestion_events WHERE batch_id = ? LIMIT 1", (batch_id,))
            ing_row = cursor.fetchone()
            if not ing_row:
                return None

            ing = BatchIngestionEvent(
                batch_id=batch_id,
                substrate_type=ing_row[2],
                volume_liters=ing_row[3],
                moisture_pct=ing_row[4],
                incoming_pathogen_load=self._safe_json_load(ing_row[5]),
                ingestion_timestamp=ing_row[6],
                operator_id=ing_row[7],
            )

            # Get processing events
            cursor.execute("SELECT * FROM processing_events WHERE batch_id = ? ORDER BY timestamp", (batch_id,))
            proc_rows = cursor.fetchall()
            proc_events = [
                BatchProcessingEvent(
                    batch_id=batch_id,
                    event_type=row[2],
                    timestamp=row[3],
                    temperature_avg=row[4],
                    ph_avg=row[5],
                    processing_hours=row[6],
                    alert_level=row[7],
                    notes=row[8],
                )
                for row in proc_rows
            ]

            # Get release event
            cursor.execute("SELECT * FROM release_events WHERE batch_id = ?", (batch_id,))
            rel_row = cursor.fetchone()
            rel = None
            if rel_row:
                rel = BatchReleaseEvent(
                    batch_id=batch_id,
                    release_timestamp=rel_row[7],
                    volume_liters=rel_row[2],
                    residual_pathogen_load=self._safe_json_load(rel_row[3]),
                    log_reductions=self._safe_json_load(rel_row[4]),
                    spa_category=rel_row[5],
                    digestat_use=rel_row[6],
                    cert_number=rel_row[8],
                    operator_id=rel_row[9],
                )

            # Get batch status
            cursor.execute("SELECT status, compliance_score FROM batches WHERE batch_id = ?", (batch_id,))
            batch_row = cursor.fetchone()
            status = batch_row[0] if batch_row else "unknown"
            comp_score = batch_row[1] if batch_row else 0.5

            total_hours = sum(e.processing_hours for e in proc_events)

            return BatchComplianceReport(
                batch_id=batch_id,
                status=status,
                ingestion_event=ing,
                processing_events=proc_events,
                release_event=rel,
                total_processing_hours=total_hours,
                compliance_score=comp_score,
                generated_at=datetime.now(timezone.utc).isoformat(),
            )

    # ------------------------------------------------------------------
    def list_active_batches(self) -> List[Dict[str, Any]]:
        """List all in-process batches."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT batch_id, substrate_type, created_at, status, compliance_score
                FROM batches
                WHERE status IN ('in_process', 'compliant')
                ORDER BY created_at DESC
                """
            )
            rows = cursor.fetchall()

        return [
            {
                "batch_id": row[0],
                "substrate": row[1],
                "created": row[2],
                "status": row[3],
                "compliance": round(row[4], 3),
            }
            for row in rows
        ]

    def export_batch_json(self, batch_id: str, output_path: str) -> None:
        """Export batch report as JSON."""
        report = self.get_batch_report(batch_id)
        if not report:
            print(f"[traceability] Batch {batch_id} not found")
            return

        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, indent=2, ensure_ascii=False)

        print(f"[traceability] Exported {batch_id} -> {output_path}")

    @staticmethod
    def _safe_json_load(data: Any) -> Dict[str, Any]:
        """Safely load JSON from database field."""
        if not data:
            return {}
        if isinstance(data, dict):
            return data
        if isinstance(data, str):
            try:
                return json.loads(data)
            except json.JSONDecodeError:
                # Try double-decoding if first attempt fails
                try:
                    return json.loads(json.loads(data))
                except Exception:
                    return {}
        return {}


# Quick import for numpy
import numpy as np
