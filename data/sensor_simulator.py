"""
VIRIBIOTECH -- BioReactor Sensor Simulator
Generates realistic anaerobic digestion time-series data.

Physical basis (from Note technique de conception VIRIBIOTECH):
- Thermophilic operation: 52-55 degC (nominal 53 degC, tolerance +-1 degC)
- HRT: 15-20 days (full digestion)
- OLR: 1.5-4.0 kg COD/m3/day
- pH nominal: 7.0-7.8 (operating range 6.8-8.2)
- ORP target: -300 to -450 mV (strict anaerobic)
- Multi-compartment reactor: bacterial fixed-bed -> fungal module -> thermophilic digester

IA architecture (5-layer):
  Layer 1 PROCESS  : real-time physicochemistry + gas + biology + operating vars
  Layer 2 ASSET    : equipment identity / lifecycle / geography
  Layer 3 FLEET    : cross-site normalized KPIs (SRI, EYI, SCP, FRI)
  Layer 4 REGULATORY: SPA compliance, digestate status, traceability
  Layer 5 ECONOMIC : revenues, costs, margins

Key design rules:
- Substrate variability is the dominant instability factor
- VFA/alkalinity ratio > 0.3 is the hard early-warning rule (before any ML)
- H2 spikes ~2h before VFA build-up (earliest detectable precursor)
- PLC controls safety; AI only supervises/optimizes -- never overrides PLC interlocks
"""
import json
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Substrate definitions
# ---------------------------------------------------------------------------

class SubstrateType(str, Enum):
    LISIER_PORCIN    = "lisier_porcin"
    FUMIER_BOVIN     = "fumier_bovin"
    FIENTES_VOLAILLE = "fientes_volaille"
    CROTTIN_EQUIN    = "crottin_equin"
    LITIERE_MIX      = "litiere_mix"
    FRASS            = "frass"


# Physicochemical baseline per substrate type
# nh3_risk_factor scales how much free NH3 builds up at thermophilic temps
SUBSTRATE_PROFILES: Dict[str, Dict] = {
    SubstrateType.LISIER_PORCIN: dict(
        cod_base=35000, dry_matter_pct=4.5, cn_ratio=8.0,
        nh4_base=2800, lipid_load=3.5, protein_load=18.0,
        microbial_load=5.5, inhibitor_risk=0.4,
        inlet_ph=7.0, inlet_temp=16.0,
        ch4_yield_base=0.28, stability_score=0.6,
        nh3_risk_factor=1.8, intra_batch_variance=0.25,
    ),
    SubstrateType.FUMIER_BOVIN: dict(
        cod_base=25000, dry_matter_pct=20.0, cn_ratio=17.0,
        nh4_base=1500, lipid_load=2.0, protein_load=12.0,
        microbial_load=5.0, inhibitor_risk=0.15,
        inlet_ph=7.3, inlet_temp=14.0,
        ch4_yield_base=0.22, stability_score=0.9,
        nh3_risk_factor=1.0, intra_batch_variance=0.1,
    ),
    SubstrateType.FIENTES_VOLAILLE: dict(
        cod_base=55000, dry_matter_pct=30.0, cn_ratio=5.0,
        nh4_base=5500, lipid_load=4.5, protein_load=35.0,
        microbial_load=6.5, inhibitor_risk=0.6,
        inlet_ph=7.8, inlet_temp=18.0,
        ch4_yield_base=0.35, stability_score=0.3,
        nh3_risk_factor=3.5, intra_batch_variance=0.4,
    ),
    SubstrateType.CROTTIN_EQUIN: dict(
        cod_base=20000, dry_matter_pct=25.0, cn_ratio=22.0,
        nh4_base=800, lipid_load=1.2, protein_load=8.0,
        microbial_load=4.5, inhibitor_risk=0.05,
        inlet_ph=7.5, inlet_temp=13.0,
        ch4_yield_base=0.18, stability_score=0.95,
        nh3_risk_factor=0.6, intra_batch_variance=0.08,
    ),
    SubstrateType.LITIERE_MIX: dict(
        cod_base=30000, dry_matter_pct=15.0, cn_ratio=14.0,
        nh4_base=2000, lipid_load=2.8, protein_load=15.0,
        microbial_load=5.2, inhibitor_risk=0.3,
        inlet_ph=7.2, inlet_temp=15.0,
        ch4_yield_base=0.25, stability_score=0.7,
        nh3_risk_factor=1.4, intra_batch_variance=0.3,
    ),
    SubstrateType.FRASS: dict(
        cod_base=28000, dry_matter_pct=35.0, cn_ratio=10.0,
        nh4_base=1200, lipid_load=5.0, protein_load=25.0,
        microbial_load=4.0, inhibitor_risk=0.05,
        inlet_ph=6.8, inlet_temp=20.0,
        ch4_yield_base=0.30, stability_score=0.75,
        nh3_risk_factor=0.9, intra_batch_variance=0.15,
    ),
}


# ---------------------------------------------------------------------------
# Perturbation event
# ---------------------------------------------------------------------------

@dataclass
class PerturbationEvent:
    name: str
    start_hour: float
    duration_hours: float
    intensity: float  # 0-1


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------

class BioReactorSimulator:
    """
    Generates time-series for a multi-stage thermophilic anaerobic digestion bioreactor.

    Usage:
        sim = BioReactorSimulator(duration_hours=48, substrate_type=SubstrateType.LISIER_PORCIN)
        df = sim.generate()
        sim.export_csv("data/sample_data.csv")
    """

    # Nominal thermophilic setpoint (Note technique: 52-55 degC, tolerance +-1 degC)
    TEMP_SETPOINT = 53.0
    TEMP_TOLERANCE = 1.0
    # HRT in days (Note technique: 10-25 days)
    HRT_DAYS = 17.0
    # OLR target (kg COD/m3/day)
    OLR_TARGET = 2.5

    def __init__(
        self,
        duration_hours: int = 48,
        sampling_interval_seconds: int = 30,
        substrate_type: SubstrateType = SubstrateType.LISIER_PORCIN,
        include_anomalies: bool = True,
        seed: int = 42,
    ):
        self.duration_hours = duration_hours
        self.sampling_interval_seconds = sampling_interval_seconds
        self.substrate_type = substrate_type
        self.include_anomalies = include_anomalies
        self.rng = np.random.default_rng(seed)
        self.p = SUBSTRATE_PROFILES[substrate_type]
        self.n = int(duration_hours * 3600 / sampling_interval_seconds)
        self.t = np.linspace(0, duration_hours, self.n)  # hours

    # ------------------------------------------------------------------
    def generate(self) -> pd.DataFrame:
        df = self._build_base_state()
        if self.include_anomalies:
            df = self._inject_perturbations(df)
        df = self._compute_derived(df)
        df = self._add_noise(df)
        df = self._compute_targets(df)
        df = self._compute_kpis(df)
        df = self._finalize(df)
        return df

    # ------------------------------------------------------------------
    def _build_base_state(self) -> pd.DataFrame:
        p, t, n = self.p, self.t, self.n
        rng = self.rng

        # Thermophilic temperature: 53 degC +- 0.6 daily sinusoidal + noise
        temperature = (
            self.TEMP_SETPOINT
            + 0.4 * np.sin(2 * np.pi * t / 24)
            + rng.normal(0, 0.06, n)
        )

        # Alkalinity: higher at thermophilic (bicarbonate buffering active)
        alkalinity = 3200 + 150 * np.sin(2 * np.pi * t / 48) + rng.normal(0, 30, n)

        # VFA baseline: thermophilic slightly higher VFA turnover but controlled
        vfa = 450 + 100 * np.sin(2 * np.pi * t / 36) + rng.normal(0, 20, n)

        # NH4+: elevated at thermophilic (protein degradation faster)
        nh4 = p["nh4_base"] * 1.15 * (1 + 0.04 * np.sin(2 * np.pi * t / 24)) + rng.normal(0, p["nh4_base"] * 0.02, n)

        # Gas production: higher at thermophilic
        biogas_flow = 145 + 25 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 5, n)
        ch4_pct     = 62  + 3  * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.4, n)
        co2_pct     = 36  - 2  * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.3, n)
        h2s_ppm     = 320 + 60 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 14, n)
        h2_ppm      = 20  + rng.normal(0, 2, n)   # low in stable operation
        nh3_gas_ppm = 35  + p["nh3_risk_factor"] * 12 + rng.normal(0, 2.5, n)

        # Biology: thermophilic consortium slightly more sensitive
        methanogen_activity = 0.86 + 0.04 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.008, n)

        # Hydraulics: HRT in days (17 days nominal)
        feed_flow_rate = 55 + 7 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 1.5, n)
        hrt_days  = self.HRT_DAYS * np.ones(n) + rng.normal(0, 0.3, n)
        olr       = self.OLR_TARGET * np.ones(n) + rng.normal(0, 0.08, n)

        # Inlet viral / microbial load
        viral_load_in = (
            p["microbial_load"] - 0.4
            + 0.3 * np.sin(2 * np.pi * t / 24)
            + rng.normal(0, 0.15, n)
        )

        return pd.DataFrame(dict(
            temperature=temperature,
            alkalinity=alkalinity,
            vfa=vfa,
            nh4=nh4,
            biogas_flow=biogas_flow,
            ch4_pct=ch4_pct,
            co2_pct=co2_pct,
            h2s_ppm=h2s_ppm,
            h2_ppm=h2_ppm,
            nh3_gas_ppm=nh3_gas_ppm,
            methanogen_activity=methanogen_activity,
            feed_flow_rate=feed_flow_rate,
            hrt_days=hrt_days,
            olr=olr,
            viral_load_in=viral_load_in,
            inhibitors_flag=np.zeros(n),
        ))

    # ------------------------------------------------------------------
    def _inject_perturbations(self, df: pd.DataFrame) -> pd.DataFrame:
        for ev in self._default_events():
            df = self._apply_event(df, ev)
        return df

    def _default_events(self) -> List[PerturbationEvent]:
        events = [
            # Demo scenario 1: VFA acidification (critical for jury demo)
            # H2 rises ~2h before the VFA/Alk threshold is crossed
            PerturbationEvent("acidification", start_hour=8.0,  duration_hours=12.0, intensity=0.78),
        ]
        if self.duration_hours >= 36:
            # Demo scenario 2: temperature drift below hygienic threshold (SPA alert)
            events.append(PerturbationEvent("temp_drift",   start_hour=26.0, duration_hours=6.0, intensity=0.65))
        if self.duration_hours >= 40:
            # Demo scenario 3: NH3 spike from high-nitrogen batch (fientes volaille)
            events.append(PerturbationEvent("nh3_spike",    start_hour=34.0, duration_hours=8.0, intensity=0.55))
        if self.duration_hours >= 46:
            # Demo scenario 4: viral peak from contaminated batch
            events.append(PerturbationEvent("viral_peak",   start_hour=42.0, duration_hours=4.0, intensity=0.90))
        return events

    def _apply_event(self, df: pd.DataFrame, ev: PerturbationEvent) -> pd.DataFrame:
        i0  = int(ev.start_hour / self.duration_hours * self.n)
        i1  = min(int((ev.start_hour + ev.duration_hours) / self.duration_hours * self.n), self.n)
        n_ev = i1 - i0
        if n_ev <= 0:
            return df
        ramp = _ramp_profile(n_ev)

        if ev.name == "acidification":
            # VFA builds up -> alkalinity consumed
            df.iloc[i0:i1, df.columns.get_loc("vfa")]        += ev.intensity * 2400 * ramp
            df.iloc[i0:i1, df.columns.get_loc("alkalinity")] -= ev.intensity *  950 * ramp
            # H2 early warning: begins 2h before VFA onset (earliest detectable precursor)
            h2_i0 = max(0, i0 - int(2 * 3600 / self.sampling_interval_seconds))
            ramp_h2 = _ramp_profile(i1 - h2_i0)
            df.iloc[h2_i0:i1, df.columns.get_loc("h2_ppm")] += ev.intensity * 220 * ramp_h2
            # Methanogen inhibition delayed 3h after VFA onset
            inh_i0 = min(self.n, i0 + int(3 * 3600 / self.sampling_interval_seconds))
            if inh_i0 < self.n:
                ri = _ramp_profile(i1 - inh_i0)
                df.iloc[inh_i0:i1, df.columns.get_loc("methanogen_activity")] -= ev.intensity * 0.50 * ri
                df.iloc[inh_i0:i1, df.columns.get_loc("ch4_pct")]             -= ev.intensity * 20   * ri
                df.iloc[inh_i0:i1, df.columns.get_loc("biogas_flow")]         -= ev.intensity * 70   * ri

        elif ev.name == "temp_drift":
            # Heating failure: temperature drops below hygienic threshold (< 52 degC)
            # If it falls below 50 degC, helminth inactivation and viral reduction are compromised
            temp_drop = ev.intensity * 10.0   # max -10 degC -> from 53 to 43 degC
            df.iloc[i0:i1, df.columns.get_loc("temperature")]         -= temp_drop * ramp
            df.iloc[i0:i1, df.columns.get_loc("methanogen_activity")] -= ev.intensity * 0.22 * ramp
            df.iloc[i0:i1, df.columns.get_loc("ch4_pct")]             -= ev.intensity * 9    * ramp

        elif ev.name == "nh3_spike":
            # High-N substrate batch: free NH3 increases, thermophilic makes it worse
            df.iloc[i0:i1, df.columns.get_loc("nh4")]              += ev.intensity * 3200 * ramp
            df.iloc[i0:i1, df.columns.get_loc("nh3_gas_ppm")]      += ev.intensity *  280 * ramp
            df.iloc[i0:i1, df.columns.get_loc("methanogen_activity")] -= ev.intensity * 0.40 * ramp
            df.iloc[i0:i1, df.columns.get_loc("ch4_pct")]          -= ev.intensity * 13   * ramp

        elif ev.name == "viral_peak":
            df.iloc[i0:i1, df.columns.get_loc("viral_load_in")]    += ev.intensity * 2.8  * ramp

        return df

    # ------------------------------------------------------------------
    def _compute_derived(self, df: pd.DataFrame) -> pd.DataFrame:
        # Physical bounds after perturbation injection
        df["vfa"]               = np.clip(df["vfa"],               50,   6000)
        df["alkalinity"]        = np.clip(df["alkalinity"],        300,  8000)
        df["nh4"]               = np.clip(df["nh4"],               100, 14000)
        df["methanogen_activity"] = np.clip(df["methanogen_activity"], 0.0, 1.0)
        df["ch4_pct"]           = np.clip(df["ch4_pct"],           15,   75)
        df["biogas_flow"]       = np.clip(df["biogas_flow"],       5,   600)
        df["h2_ppm"]            = np.clip(df["h2_ppm"],            0,  1200)
        df["temperature"]       = np.clip(df["temperature"],       35,   65)

        # VFA / alkalinity ratio -- PRIMARY stability indicator
        # Rule: > 0.3 = warning; > 0.4 = critical (hard-coded in PLC, before any AI)
        df["vfa_alkalinity_ratio"] = df["vfa"] / df["alkalinity"]

        # pH: empirical coupling to VFA/alk (thermophilic slightly higher nominal)
        df["ph"] = np.clip(
            7.65 - 1.2 * df["vfa_alkalinity_ratio"] + 0.08 * np.sin(2 * np.pi * self.t / 24),
            5.2, 8.5,
        )

        # ORP: strict anaerobic target -300 to -450 mV (Note technique)
        df["orp"] = np.clip(
            -350 + 50 * (7.4 - df["ph"]) + 30 * (0.9 - df["methanogen_activity"]),
            -480, -60,
        )

        # Free NH3 (mg/L) -- Henderson-Hasselbalch + temperature correction
        # At thermophilic temps (53 degC), free NH3 fraction is MUCH higher than at 38 degC
        df["nh3_free_mg_l"] = _compute_nh3(
            df["nh4"].values, df["ph"].values, df["temperature"].values
        )

        # Inhibition index: NH3 toxicity threshold at thermophilic is ~400-600 mg/L free NH3
        nh3_inhib = np.clip((df["nh3_free_mg_l"] - 400) / 800, 0, 1)
        vfa_inhib = np.clip((df["vfa_alkalinity_ratio"] - 0.2) / 0.65, 0, 1)
        df["inhibition_index"] = np.clip(0.55 * nh3_inhib + 0.45 * vfa_inhib, 0, 1)

        # CH4 production rate (L/h) -- higher at thermophilic
        df["ch4_production_rate"] = np.clip(
            df["biogas_flow"] * df["ch4_pct"] / 100.0 * df["methanogen_activity"],
            0, 500,
        )

        # Conductivity (mS/cm)
        df["conductivity"] = np.clip(
            2.5 + df["nh4"] / 1500 + self.rng.normal(0, 0.15, self.n),
            0.5, 25,
        )

        # Turbidity (NTU)
        df["turbidity"] = np.clip(
            self.p["dry_matter_pct"] * 7 + df["feed_flow_rate"] * 0.4
            + self.rng.normal(0, 5, self.n),
            10, 500,
        )

        return df

    # ------------------------------------------------------------------
    def _add_noise(self, df: pd.DataFrame) -> pd.DataFrame:
        noise = dict(
            temperature=0.05, ph=0.015, orp=2.0, alkalinity=14, vfa=10,
            nh4=28, biogas_flow=3, ch4_pct=0.25, co2_pct=0.2,
            h2s_ppm=8, h2_ppm=1.5, nh3_gas_ppm=2, feed_flow_rate=0.5,
            conductivity=0.04, turbidity=3,
        )
        for col, sigma in noise.items():
            if col in df.columns:
                df[col] = df[col] + self.rng.normal(0, sigma, self.n)
        return df

    # ------------------------------------------------------------------
    def _compute_targets(self, df: pd.DataFrame) -> pd.DataFrame:
        T    = df["temperature"].values
        # HRT in hours for kinetic models
        hrt_h = df["hrt_days"].values * 24.0

        # -----------
        # Pathogen log reductions: Arrhenius kinetics, calibrated for thermophilic range
        # D-value at 55 degC for Salmonella ~ 1-3 min => k = ln(10)/D_h
        # At 53 degC: k_sal ~ 4 h^-1 (excellent reduction over 17-day HRT)
        k_sal   = 0.10 * np.exp(0.062 * (T - 45))
        k_ecoli = 0.12 * np.exp(0.062 * (T - 45))
        k_virus = 0.075 * np.exp(0.056 * (T - 45))

        df["salmonella_log_reduction"] = np.clip(k_sal   * hrt_h / 2.303, 0, 9)
        df["ecoli_log_reduction"]      = np.clip(k_ecoli * hrt_h / 2.303, 0, 9)
        df["residual_viral_load"]      = np.clip(
            df["viral_load_in"] - k_virus * hrt_h / 2.303, 0, 8
        )

        # Helminth eggs: inactivated at >= 52 degC for >= 1h (SPA regulation CE 1069/2009)
        # At nominal 53 degC with 17-day HRT: conformant
        # If temperature drifts < 50 degC: non-conformant
        df["helminth_survival_risk"] = np.where(
            (T >= 55) & (hrt_h >= 1.0),  0.02,
            np.where((T >= 52) & (hrt_h >= 1.0), 0.05,
            np.where(T >= 50,                     0.25,
                     0.85)),
        )

        # Sanitary non-conformity risk (process layer)
        df["sanitary_nonconformity_risk"] = np.clip(
            0.40 * (df["residual_viral_load"] / 4.0) + 0.60 * df["helminth_survival_risk"],
            0, 1,
        )

        # -----------
        # Biological stability risks
        ratio = df["vfa_alkalinity_ratio"].values
        df["acidification_probability"]      = _logistic(ratio, center=0.32, steepness=18)
        df["ammonia_inhibition_probability"] = _logistic(
            df["nh3_free_mg_l"].values, center=500, steepness=0.007
        )
        df["consortium_drift_probability"] = np.clip(
            0.55 * df["acidification_probability"]
            + 0.45 * df["ammonia_inhibition_probability"],
            0, 1,
        )

        # -----------
        # SPA regulatory compliance (CE 1069/2009 + Note technique)
        # Equivalent pasteurisation: 70 degC / 60 min OR validated thermophilic process
        # At nominal 53 degC: process validation required; if T drops < 52 -> non-conformant
        df["spa_nonconformity_risk"] = np.where(
            T >= 70, 0.02,
            np.where(T >= 55, df["sanitary_nonconformity_risk"] * 0.15,
            np.where(T >= 52, df["sanitary_nonconformity_risk"] * 0.35,
                     df["sanitary_nonconformity_risk"])),
        )

        # -----------
        # CH4 production targets (rolling means as proxy for prediction horizons)
        ch4_rate = df["ch4_production_rate"].values
        s1h  = max(1, int(3600  / self.sampling_interval_seconds))
        s24h = max(1, int(86400 / self.sampling_interval_seconds))
        df["ch4_target_1h"]  = pd.Series(ch4_rate).rolling(s1h,  min_periods=1).mean().values
        df["ch4_target_24h"] = pd.Series(ch4_rate).rolling(s24h, min_periods=1).mean().values

        # -----------
        # Process alert level (PLC layer -- hard rules, AI-independent)
        # 0=OK, 1=Warning, 2=Critical, 3=Quarantine
        alert = np.zeros(self.n, dtype=int)
        alert = np.where(ratio > 0.25,                         np.maximum(alert, 1), alert)
        alert = np.where(ratio > 0.35,                         np.maximum(alert, 2), alert)
        alert = np.where(df["ph"].values < 6.8,                np.maximum(alert, 1), alert)
        alert = np.where(df["ph"].values < 6.5,                np.maximum(alert, 2), alert)
        alert = np.where(df["h2_ppm"].values > 100,            np.maximum(alert, 1), alert)
        alert = np.where(df["inhibition_index"].values > 0.50, np.maximum(alert, 2), alert)
        alert = np.where(
            (df["ph"].values < 6.0) | (df["inhibition_index"].values > 0.80),
            3, alert,
        )
        df["alert_level"] = alert

        # Sanitary alert (SPA / regulatory layer -- separate from process alert)
        san = np.zeros(self.n, dtype=int)
        # Temperature below hygienic threshold -> immediate sanitary warning
        san = np.where(df["temperature"].values < 52.0, np.maximum(san, 1), san)
        san = np.where(df["temperature"].values < 50.0, np.maximum(san, 2), san)
        san = np.where(df["spa_nonconformity_risk"].values > 0.5, np.maximum(san, 2), san)
        df["sanitary_alert_level"] = san

        return df

    # ------------------------------------------------------------------
    def _compute_kpis(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fleet-layer normalized KPIs (Layer 3).
        These are the inter-site comparable indicators sent to the central AI.

        SRI  Stability Risk Index          : 0 (stable) -> 1 (crisis)
        EYI  Energy Yield Index            : 0 (no production) -> 1 (theoretical max)
        SCP  Sanitary Compliance Probability: 0 (non-conformant) -> 1 (fully conformant)
        FRI  Feedstock Robustness Index    : 0 (fragile) -> 1 (robust)
        """
        p = self.p

        # SRI: composite of VFA/alk, pH deviation, NH3 inhibition, H2 level
        ph_dev   = np.abs(df["ph"].values - 7.3) / 1.5          # deviation from nominal 7.3
        h2_norm  = np.clip(df["h2_ppm"].values / 300, 0, 1)      # 300 ppm = saturation
        df["SRI"] = np.clip(
            0.40 * np.clip(df["vfa_alkalinity_ratio"].values / 0.6, 0, 1)
            + 0.25 * df["inhibition_index"].values
            + 0.20 * ph_dev
            + 0.15 * h2_norm,
            0, 1,
        )

        # EYI: actual CH4 rate vs theoretical max (OLR * VS_removal_factor * CH4_yield)
        theoretical_ch4_max = (
            p["cod_base"] / 1e6        # kg COD/L
            * self.OLR_TARGET * 1000   # L feed/day (1 m3 nominal)
            / 24                       # per hour
            * p["ch4_yield_base"] * 1000  # L CH4/h
        )
        df["EYI"] = np.clip(df["ch4_production_rate"].values / theoretical_ch4_max, 0, 1)

        # SCP: probability of meeting all sanitary targets
        df["SCP"] = np.clip(
            1.0
            - 0.40 * df["spa_nonconformity_risk"].values
            - 0.30 * df["helminth_survival_risk"].values
            - 0.30 * np.clip(df["residual_viral_load"].values / 4.0, 0, 1),
            0, 1,
        )

        # FRI: feedstock robustness given current substrate + inhibitor state
        batch_var_norm = p["intra_batch_variance"]
        inhib_penalty  = df["inhibitors_flag"].values * 0.3
        vfa_norm       = np.clip(df["vfa_alkalinity_ratio"].values / 0.4, 0, 1)
        df["FRI"] = np.clip(
            p["stability_score"]
            - 0.3 * batch_var_norm
            - 0.3 * inhib_penalty
            - 0.4 * vfa_norm,
            0, 1,
        )

        # Economic layer (Layer 5) -- simplified for hackathon
        CH4_PRICE_EUR_NM3 = 0.60   # EUR/Nm3 biomethane
        ENZYME_COST       = 0.08   # EUR/L feed
        ENERGY_COST       = 0.12   # EUR/kWh thermal equivalent

        # Revenue: CH4 produced (L/h) converted to Nm3/h -> EUR/h
        df["revenue_eur_h"] = df["ch4_production_rate"] / 1000 * CH4_PRICE_EUR_NM3

        # Costs: enzyme dose + heating energy (proportional to temp delta from ambient)
        df["cost_eur_h"] = (
            df["feed_flow_rate"] / 1000 * ENZYME_COST
            + np.abs(df["temperature"] - 15) * 0.002 * ENERGY_COST
        )

        df["margin_eur_h"] = df["revenue_eur_h"] - df["cost_eur_h"]

        return df

    # ------------------------------------------------------------------
    def _finalize(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.p
        df.insert(0, "substrate_type", self.substrate_type.value)
        df["cn_ratio"]       = p["cn_ratio"]       + self.rng.normal(0, 0.4, self.n)
        df["dry_matter_pct"] = p["dry_matter_pct"] + self.rng.normal(0, 0.25, self.n)
        df["cod"]            = p["cod_base"]        + self.rng.normal(0, p["cod_base"] * 0.04, self.n)
        df["lipid_load"]     = p["lipid_load"]      + self.rng.normal(0, 0.1, self.n)
        df["protein_load"]   = p["protein_load"]    + self.rng.normal(0, 0.3, self.n)
        df["inlet_ph"]       = p["inlet_ph"]        + self.rng.normal(0, 0.05, self.n)
        df["inlet_temp"]     = p["inlet_temp"]      + self.rng.normal(0, 0.4, self.n)
        df["enzyme_dose"]    = 1.5 + self.rng.normal(0, 0.04, self.n)
        df["inoculum_dose"]  = 0.5 + self.rng.normal(0, 0.015, self.n)

        df.index = pd.DatetimeIndex(
            [
                datetime(2026, 6, 5, 0, 0, 0)
                + timedelta(seconds=i * self.sampling_interval_seconds)
                for i in range(self.n)
            ],
            name="timestamp",
        )
        return df

    # ------------------------------------------------------------------
    def export_csv(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        df = self.generate()
        df.to_csv(path)
        print(f"[simulator] {len(df)} rows -> {path}")

    def stream_to_json(self, output_path: str, max_records: Optional[int] = None) -> None:
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        df = self.generate()
        records = df.reset_index().to_dict(orient="records")
        if max_records:
            records = records[:max_records]
        with open(output_path, "w") as f:
            for rec in records:
                rec["timestamp"] = str(rec["timestamp"])
                f.write(json.dumps(rec) + "\n")
        print(f"[simulator] {len(records)} records -> {output_path}")

    def stream_to_mqtt(self, broker_url: str, topic: str = "viribiotech/sensors") -> None:
        try:
            import paho.mqtt.client as mqtt
        except ImportError:
            raise ImportError("pip install paho-mqtt")
        df = self.generate()
        host, port = broker_url.split(":")
        client = mqtt.Client()
        client.connect(host, int(port))
        for _, row in df.iterrows():
            payload = row.to_dict()
            payload["timestamp"] = str(row.name)
            client.publish(topic, json.dumps(payload))
        client.disconnect()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _compute_nh3(nh4_total: np.ndarray, ph: np.ndarray, temperature: np.ndarray) -> np.ndarray:
    """Free ammonia NH3 (mg/L) -- Henderson-Hasselbalch with temperature correction.
    At thermophilic temps (53 degC) pKa drops -> free NH3 fraction is 3-5x higher than at 38 degC.
    """
    pka = 0.09018 + 2729.92 / (temperature + 273.15)
    fraction_nh3 = 1.0 / (1.0 + 10.0 ** (pka - ph))
    return nh4_total * fraction_nh3


def _logistic(x: np.ndarray, center: float, steepness: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-steepness * (x - center)))


def _ramp_profile(n: int) -> np.ndarray:
    """Smooth rise -> plateau -> fall for perturbation events."""
    t = np.linspace(0, 1, n)
    return np.clip(
        np.where(t < 0.33, t / 0.33, np.where(t > 0.67, (1 - t) / 0.33, 1.0)),
        0, 1,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="VIRIBIOTECH sensor simulator")
    parser.add_argument("--substrate", default="lisier_porcin",
                        choices=[s.value for s in SubstrateType])
    parser.add_argument("--hours",    type=int, default=48)
    parser.add_argument("--interval", type=int, default=30, help="Sampling interval in seconds")
    parser.add_argument("--no-anomalies", action="store_true")
    parser.add_argument("--seed",     type=int, default=42)
    args = parser.parse_args()

    sim = BioReactorSimulator(
        duration_hours=args.hours,
        sampling_interval_seconds=args.interval,
        substrate_type=SubstrateType(args.substrate),
        include_anomalies=not args.no_anomalies,
        seed=args.seed,
    )

    sim.export_csv("data/sample_data.csv")
    sim.stream_to_json("data/sample_stream.jsonl", max_records=500)

    df = sim.generate()
    print(f"\nShape        : {df.shape}")
    print(f"Duration     : {args.hours}h @ {args.interval}s -> {len(df)} samples")
    print(f"Temperature  : {df['temperature'].min():.1f} - {df['temperature'].max():.1f} degC")

    print(f"\nProcess alert levels:")
    print(df["alert_level"].value_counts().sort_index().to_string())
    print(f"\nSanitary alert levels:")
    print(df["sanitary_alert_level"].value_counts().sort_index().to_string())

    print(f"\nAGV/Alk ratio : min={df['vfa_alkalinity_ratio'].min():.3f}  "
          f"max={df['vfa_alkalinity_ratio'].max():.3f}  "
          f">0.3: {(df['vfa_alkalinity_ratio'] > 0.3).sum()} samples")

    print(f"\nFleet KPIs (mean / min / max):")
    for kpi in ["SRI", "EYI", "SCP", "FRI"]:
        print(f"  {kpi}: mean={df[kpi].mean():.3f}  min={df[kpi].min():.3f}  max={df[kpi].max():.3f}")

    print(f"\nEconomics:")
    print(f"  Revenue  : {df['revenue_eur_h'].mean():.3f} EUR/h (mean)")
    print(f"  Cost     : {df['cost_eur_h'].mean():.3f} EUR/h (mean)")
    print(f"  Margin   : {df['margin_eur_h'].mean():.3f} EUR/h (mean)")

    print(f"\nH2 early warning max : {df['h2_ppm'].max():.0f} ppm")
    print(f"Sanitary risk peak   : {df['sanitary_nonconformity_risk'].max():.3f}")
    print(f"Acid. proba peak     : {df['acidification_probability'].max():.3f}")
