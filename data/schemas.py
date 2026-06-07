"""
VIRIBIOTECH -- Pydantic v2 data contracts (5-layer architecture)

Layer 1 PROCESS    : SensorReading, Prediction, ControlAction
Layer 2 ASSET      : AssetReactor
Layer 3 FLEET      : FleetMetrics
Layer 4 REGULATORY : RegulatoryStatus
Layer 5 ECONOMIC   : EconomicMetrics
"""
from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared enums
# ---------------------------------------------------------------------------

class SubstrateType(str, Enum):
    LISIER_PORCIN    = "lisier_porcin"
    FUMIER_BOVIN     = "fumier_bovin"
    FIENTES_VOLAILLE = "fientes_volaille"
    CROTTIN_EQUIN    = "crottin_equin"
    LITIERE_MIX      = "litiere_mix"
    FRASS            = "frass"


class AlertLevel(int, Enum):
    OK         = 0
    WARNING    = 1
    CRITICAL   = 2
    QUARANTINE = 3


class SPACategory(int, Enum):
    CAT1 = 1   # highest risk (specified risk material)
    CAT2 = 2   # animal by-products not fit for human consumption
    CAT3 = 3   # former foodstuffs, catering waste


class DigestateStatus(str, Enum):
    WASTE           = "waste"
    BY_PRODUCT      = "by_product"
    NORMALIZED_CE   = "normalized_ce"
    QUARANTINE      = "quarantine"


# ---------------------------------------------------------------------------
# LAYER 1 -- PROCESS
# ---------------------------------------------------------------------------

class SensorReading(BaseModel):
    """Real-time sensor reading from the bioreactor (Layer 1 -- Process)."""
    timestamp: datetime
    substrate_type: SubstrateType

    # Intrants
    cn_ratio:        float = Field(ge=1,    le=40)
    dry_matter_pct:  float = Field(ge=0.5,  le=50)
    cod:             float = Field(ge=1000, le=150000, description="mg O2/L")
    nh4:             float = Field(ge=0,    le=15000,  description="mg NH4+/L in reactor")
    lipid_load:      float = Field(ge=0,    le=25,     description="g/L")
    protein_load:    float = Field(ge=0,    le=70,     description="g/L")
    inhibitors_flag: int   = Field(ge=0,    le=1)
    inlet_ph:        float = Field(ge=3,    le=10)
    inlet_temp:      float = Field(ge=0,    le=40,     description="degC")

    # Operating conditions
    feed_flow_rate:  float = Field(ge=0,    le=500,    description="kg/h")
    hrt_days:        float = Field(ge=1,    le=60,     description="days")
    olr:             float = Field(ge=0,    le=30,     description="kg COD/m3/day")
    enzyme_dose:     float = Field(ge=0,    le=10,     description="mL/L")
    inoculum_dose:   float = Field(ge=0,    le=5,      description="mL/L")

    # Reactor state -- physicochemistry
    temperature:          float = Field(ge=30,   le=80,   description="degC, nominal 52-55")
    ph:                   float = Field(ge=4,    le=9,    description="nominal 7.0-7.8")
    orp:                  float = Field(ge=-500, le=0,    description="mV, target -300 to -450")
    alkalinity:           float = Field(ge=100,  le=10000, description="mg CaCO3/L")
    vfa:                  float = Field(ge=0,    le=8000,  description="mg acetate/L")
    vfa_alkalinity_ratio: float = Field(ge=0,    le=5,    description="HARD RULE: >0.3=warning >0.4=critical")

    # Reactor state -- gas
    biogas_flow:  float = Field(ge=0,   le=1000, description="L/h")
    ch4_pct:      float = Field(ge=0,   le=80,   description="%")
    co2_pct:      float = Field(ge=0,   le=60,   description="%")
    h2s_ppm:      float = Field(ge=0,   le=5000)
    h2_ppm:       float = Field(ge=0,   le=2000, description="Early warning: >100=suspect >200=alarm")
    nh3_gas_ppm:  float = Field(ge=0,   le=1000)

    # Reactor state -- biology (proxies)
    methanogen_activity:  float = Field(ge=0, le=1)
    ch4_production_rate:  float = Field(ge=0, le=600, description="L/h")
    inhibition_index:     float = Field(ge=0, le=1)
    nh3_free_mg_l:        float = Field(ge=0, le=5000, description="Free NH3 -- inhibition threshold ~400-600 mg/L at thermophilic")
    conductivity:         float = Field(ge=0, le=30,   description="mS/cm")
    turbidity:            float = Field(ge=0, le=1000, description="NTU")

    # Inlet load
    viral_load_in: float = Field(ge=0, le=10, description="log UFC/mL")


class Prediction(BaseModel):
    """Multi-domain multi-horizon prediction output from the AI engine."""
    timestamp: datetime
    horizon_hours: float

    # Energy
    ch4_production_rate:  float = Field(description="L/h")
    production_drop_risk: float = Field(ge=0, le=1)

    # Stability
    acidification_probability:       float = Field(ge=0, le=1)
    ammonia_inhibition_probability:  float = Field(ge=0, le=1)
    consortium_drift_probability:    float = Field(ge=0, le=1)
    time_to_instability_hours:       Optional[float] = None

    # Hygienization
    salmonella_log_reduction: float
    ecoli_log_reduction:      float
    helminth_survival_risk:   float = Field(ge=0, le=1)
    residual_viral_load:      float = Field(description="log UFC/mL")
    sanitary_nonconformity_risk: float = Field(ge=0, le=1)

    # Regulatory
    spa_nonconformity_risk: float = Field(ge=0, le=1)

    confidence:  float = Field(ge=0, le=1)
    alert_level: AlertLevel
    sanitary_alert_level: AlertLevel


class ControlAction(BaseModel):
    """Corrective action recommended by the AI controller (Layer 1 supervisory output).
    NOTE: AI never overrides PLC safety interlocks -- these are supervisory recommendations only.
    """
    timestamp: datetime
    alert_level: AlertLevel
    sanitary_alert_level: AlertLevel
    reason: str

    # Thermal control
    temp_setpoint_adjust:   Optional[float] = None   # degC delta
    hygienization_trigger:  bool = False              # force 70degC/60min cycle
    hygienization_hold_min: Optional[float] = None   # extend hold duration

    # Hydraulic control
    feed_flow_adjust:    Optional[float] = None   # kg/h delta
    dilution_ratio:      Optional[float] = None

    # Biological control
    enzyme_dose_adjust:  Optional[float] = None   # mL/L delta
    inoculum_injection:  Optional[float] = None

    # Sanitary control
    quarantine_lot:  bool = False
    block_output:    bool = False
    traceability_id: Optional[str] = None


# ---------------------------------------------------------------------------
# LAYER 2 -- ASSET
# ---------------------------------------------------------------------------

class MaintenanceEvent(BaseModel):
    date: datetime
    type: str           # "calibration" | "repair" | "upgrade" | "inspection"
    description: str
    technician: Optional[str] = None


class AssetReactor(BaseModel):
    """Equipment identity and lifecycle metadata (Layer 2 -- Asset).
    Answers: 'why do two identical reactors produce different results?'
    """
    # Identity
    serial_number:    str
    model:            str
    hardware_version: str
    manufacturer:     str = "VIRIBIOTECH"

    # Lifecycle
    manufacture_date:         datetime
    commissioning_date:       datetime
    operational_age_days:     float = Field(ge=0)
    total_operating_hours:    float = Field(ge=0)

    # Geography (affects substrate seasonality, ambient temp, regulatory jurisdiction)
    country:         str
    region:          str
    altitude_m:      float = Field(ge=-100, le=4000)
    mean_annual_temp_c: float

    # Configuration (Note technique: modular, plug-and-play)
    volume_m3:       float = Field(ge=1)
    scale:           str   # "pilot" | "farm" | "industrial"
    n_compartments:  int   = Field(ge=1)
    has_fungal_module: bool = True
    has_biofilm_support: bool = True
    has_final_thermal_step: bool = False  # optional 70degC/60min pasteurization

    # Sensor instrumentation (Note technique: 3+ temp probes mandatory)
    n_temp_probes:   int = Field(ge=3)
    has_online_ph:   bool = True
    has_online_orp:  bool = True
    has_gas_analyzer: bool = True   # CH4, CO2, H2S
    has_h2_sensor:   bool = False   # optional but recommended (early warning)
    has_nh3_analyzer: bool = False

    # Maintenance history
    last_calibration: Optional[datetime] = None
    maintenance_history: List[MaintenanceEvent] = []


# ---------------------------------------------------------------------------
# LAYER 3 -- FLEET (Central AI)
# ---------------------------------------------------------------------------

class FleetMetrics(BaseModel):
    """Normalized KPIs for cross-site comparison (Layer 3 -- Fleet AI).

    These 4 indicators are the compressed representation sent to the central AI
    for cross-site learning, recipe transfer, and benchmarking.

    SRI  Stability Risk Index          0->1 (0=stable, 1=critical)
    EYI  Energy Yield Index            0->1 (0=no production, 1=theoretical max)
    SCP  Sanitary Compliance Probability 0->1 (0=non-conformant, 1=fully conformant)
    FRI  Feedstock Robustness Index    0->1 (0=fragile substrate, 1=robust)
    """
    timestamp: datetime
    reactor_serial: str

    # 4 normalized KPIs
    SRI: float = Field(ge=0, le=1, description="Stability Risk Index")
    EYI: float = Field(ge=0, le=1, description="Energy Yield Index")
    SCP: float = Field(ge=0, le=1, description="Sanitary Compliance Probability")
    FRI: float = Field(ge=0, le=1, description="Feedstock Robustness Index")

    # Context metadata for inter-site learning
    substrate_type:          SubstrateType
    dominant_substrate_pct:  float = Field(ge=0, le=100)
    enzyme_config:           str   # e.g. "cellulase+lipase"
    microbial_consortium:    str   # e.g. "thermophilic_std_v2"
    operating_regime:        str   # "continuous" | "semi-continuous" | "batch"

    # Fleet aggregates (populated by central AI)
    fleet_ch4_production_total: Optional[float] = None   # Nm3/day across fleet
    fleet_scp_mean:             Optional[float] = None
    fleet_sri_p95:              Optional[float] = None   # 95th percentile risk
    benchmarking_rank:          Optional[int]   = None   # rank among similar assets


# ---------------------------------------------------------------------------
# LAYER 4 -- REGULATORY
# ---------------------------------------------------------------------------

class LotTraceability(BaseModel):
    lot_id: str
    intake_date: datetime
    substrate_type: SubstrateType
    spa_category: SPACategory
    origin_farm_id: str
    input_mass_kg: float

    # Hygienization record (Note technique: time+temperature mandatory traceability)
    hygienization_method: str   # "thermophilic_validated" | "pasteurization_70C_60min"
    temp_achieved_c: float
    hold_duration_hours: float
    log_reduction_validated: Optional[float] = None

    # Final status
    digestate_status: DigestateStatus
    release_authorized: bool = False
    quarantine_reason: Optional[str] = None


class RegulatoryStatus(BaseModel):
    """Real-time regulatory compliance status (Layer 4 -- Regulatory).

    Critical: without this layer, the AI cannot leave the laboratory.
    """
    timestamp: datetime
    reactor_serial: str

    # Input status
    current_spa_category: SPACategory
    input_restrictions_met: bool

    # Process validation status
    process_method_validated: bool        # official validation on file
    hygienization_equivalent_confirmed: bool
    current_temp_compliant: bool           # >= 52 degC for thermophilic validation
    current_time_compliant: bool           # HRT meets validated process time

    # Digestate status
    digestate_status: DigestateStatus
    npk_kg_per_tonne: Optional[dict] = None    # {"N": x, "P": x, "K": x}
    phytotoxicity_risk: float = Field(ge=0, le=1)

    # Traceability
    active_lots: List[LotTraceability] = []
    traceability_complete: bool
    traceability_score: float = Field(ge=0, le=1)

    # SPA compliance
    spa_nonconformity_risk: float = Field(ge=0, le=1)
    last_audit_date: Optional[datetime] = None
    next_audit_due:  Optional[datetime] = None


# ---------------------------------------------------------------------------
# LAYER 5 -- ECONOMIC
# ---------------------------------------------------------------------------

class EconomicMetrics(BaseModel):
    """Economic performance metrics (Layer 5 -- Economic).

    Most underestimated layer: enables industrial optimization and ROI tracking.
    """
    timestamp: datetime
    reactor_serial: str
    period_hours: float = 1.0

    # Revenues (EUR)
    biomethane_revenue_eur:  float = Field(ge=0, description="EUR/period from CH4 sales")
    digestate_revenue_eur:   float = Field(ge=0, description="EUR/period from digestate valorization")
    carbon_credit_eur:       float = Field(ge=0, description="EUR/period carbon credits")
    total_revenue_eur:       float = Field(ge=0)

    # Costs (EUR)
    energy_cost_eur:         float = Field(ge=0, description="Heating + mixing energy")
    enzyme_cost_eur:         float = Field(ge=0)
    inoculum_cost_eur:       float = Field(ge=0)
    maintenance_cost_eur:    float = Field(ge=0)
    logistics_cost_eur:      float = Field(ge=0, description="Substrate input logistics")
    total_cost_eur:          float = Field(ge=0)

    # Losses (EUR)
    nonconform_lot_loss_eur: float = Field(ge=0, description="Cost of rejected/quarantined lots")
    downtime_loss_eur:       float = Field(ge=0, description="Lost production during incidents")
    remediation_cost_eur:    float = Field(ge=0, description="Extra treatment for non-compliant batches")
    total_loss_eur:          float = Field(ge=0)

    # KPIs
    margin_eur:              float = Field(description="revenue - cost - loss")
    cost_per_nm3_ch4:        float = Field(ge=0, description="EUR/Nm3")
    roi_index:               float = Field(description="Dimensionless ROI indicator")
    profitability_by_substrate: Optional[dict] = None   # {substrate_type: margin_eur}
