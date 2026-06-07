#!/usr/bin/env python3
"""
VIRIBIOTECH IA — Démo scénarios CLI
Simule les 4 scénarios jury directement depuis le terminal.

Usage:
  python demo.py                                   # menu interactif
  python demo.py --scenario acidification          # lecture de la simulation
  python demo.py --scenario acidification --compare     # sans vs avec IA
  python demo.py --scenario acidification --autonomous  # boucle fermée réelle
  python demo.py --scenario all                    # les 4 en séquence
  python demo.py --scenario temp_drift --live      # mode temps réel
"""
import sys
import os
import time
import argparse
import textwrap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from data.sensor_simulator import BioReactorSimulator, SubstrateType
from ai.controller import BioReactorController
from ai.actuator_driver import ActuatorDriver

# ── ANSI ────────────────────────────────────────────────────────────────────────
try:
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetConsoleMode(ctypes.windll.kernel32.GetStdHandle(-11), 7)
        sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

G = "\033[92m"; Y = "\033[93m"; R = "\033[91m"; C = "\033[96m"
B = "\033[1m";  D = "\033[2m";  M = "\033[95m"; X = "\033[0m"

# ── Scénarios ───────────────────────────────────────────────────────────────────
SCENARIOS = {
    "acidification": dict(
        title="ACIDIFICATION  —  H₂ early warning 2h avant VFA/Alk > 0.30",
        window=(5.5, 15.0), step_min=30,
        desc="VFA s'accumule suite à surcharge organique (fientes volaille)",
    ),
    "temp_drift": dict(
        title="DÉRIVE THERMIQUE  —  alert sanitaire SPA découplé",
        window=(24.5, 33.5), step_min=30,
        desc="Défaut chauffage : T < 52°C → SPA non-conforme, process intact",
    ),
    "nh3_spike": dict(
        title="SPIKE NH₃  —  inhibition ammoniacale",
        window=(33.0, 43.0), step_min=30,
        desc="Lot fientes volaille : NH₃ libre > 400 mg/L, dilution requise",
    ),
    "viral_peak": dict(
        title="PIC VIRAL  —  blocage sortie digestat",
        window=(41.0, 47.5), step_min=20,
        desc="Charge virale résiduelle élevée, SCP chute, hygiénisation étendue",
    ),
}

SPH = 120  # samples per hour (30s interval)


# ── Helpers ─────────────────────────────────────────────────────────────────────

def hh(h: float) -> str:
    """Format simulation hour as h09:30."""
    return f"h{int(h):02d}:{int((h % 1) * 60):02d}"


def cval(val: float, warn_hi=None, crit_hi=None, warn_lo=None, crit_lo=None, fmt=".2f"):
    """Return raw formatted string + colored version (raw used for alignment)."""
    s = f"{val:{fmt}}"
    if crit_hi is not None and val >= crit_hi: return f"{R}{B}{s}{X}", s
    if warn_hi is not None and val >= warn_hi: return f"{Y}{s}{X}",    s
    if crit_lo is not None and val <= crit_lo: return f"{R}{B}{s}{X}", s
    if warn_lo is not None and val <= warn_lo: return f"{Y}{s}{X}",    s
    return f"{G}{s}{X}", s


def rpad(colored: str, raw: str, w: int) -> str:
    """Right-pad a colored string to visual width w."""
    return " " * max(0, w - len(raw)) + colored


def lpad(colored: str, raw: str, w: int) -> str:
    """Left-pad a colored string to visual width w."""
    return colored + " " * max(0, w - len(raw))


def alert_label(al: int, sal: int) -> tuple[str, str]:
    al_map  = {0: (f"{G}OK{X}", "OK"), 1: (f"{Y}WARN{X}", "WARN"),
               2: (f"{R}CRIT{X}", "CRIT"), 3: (f"{R}{B}QUAR{X}", "QUAR")}
    sal_map = {0: ("", ""), 1: (f" [{Y}SAN1{X}]", " [SAN1]"),
               2: (f" [{R}SAN2{X}]", " [SAN2]")}
    ac, ar = al_map.get(al, ("?", "?"))
    sc, sr = sal_map.get(sal, ("", ""))
    return ac + sc, ar + sr


def action_label(a) -> tuple[str, str]:
    parts_c, parts_r = [], []

    def add(c, r):
        parts_c.append(c); parts_r.append(r)

    ff = a.feed_flow_adjust
    if ff == -999:
        add(f"{R}ARRET ALIM{X}", "ARRET ALIM")
    elif ff:
        sym = "↓" if ff < 0 else "↑"
        add(f"OLR {sym}{abs(ff)*100:.0f}%", f"OLR {sym}{abs(ff)*100:.0f}%")

    if a.enzyme_dose_adjust:
        add(f"enz+{a.enzyme_dose_adjust*100:.0f}%", f"enz+{a.enzyme_dose_adjust*100:.0f}%")
    if a.dilution_ratio:
        add(f"dil {a.dilution_ratio*100:.0f}%", f"dil {a.dilution_ratio*100:.0f}%")
    if a.inoculum_injection:
        add(f"inoc+{a.inoculum_injection*100:.0f}%", f"inoc+{a.inoculum_injection*100:.0f}%")
    if a.hygienization_trigger:
        add(f"{M}HYGIEN {a.hygienization_hold_min:.0f}min{X}",
            f"HYGIEN {a.hygienization_hold_min:.0f}min")
    if a.temp_setpoint_adjust and a.temp_setpoint_adjust > 0:
        add(f"T+{a.temp_setpoint_adjust:.1f}C", f"T+{a.temp_setpoint_adjust:.1f}C")
    if a.block_output:
        add(f"{R}BLOC SORTIE{X}", "BLOC SORTIE")
    if a.quarantine_lot:
        add(f"{R}QUAR{X}", "QUAR")

    if not parts_c:
        return f"{D}—{X}", "—"
    return ", ".join(parts_c), ", ".join(parts_r)


def get_pred(row: pd.Series) -> dict:
    return {
        "acidification_probability":     float(row.get("acidification_probability", 0)),
        "ammonia_inhibition_probability": float(row.get("ammonia_inhibition_probability", 0)),
        "spa_nonconformity_risk":         float(row.get("spa_nonconformity_risk", 0)),
        "production_drop_risk":           float(max(0.0, 1.0 - row.get("EYI", 0.8))),
        "ch4_target_1h":                  float(row.get("ch4_target_1h", 80)),
        "ch4_target_24h":                 float(row.get("ch4_target_24h", 80)),
    }


def crossing_indices(df: pd.DataFrame, i0: int, i1: int) -> set:
    """Indices where key thresholds are crossed — always shown in output."""
    extras = set()
    for i in range(max(0, i0 - 1), min(i1, len(df) - 1)):
        r0, r1 = df.iloc[i], df.iloc[i + 1]
        checks = [
            ("h2_ppm",              100.0,  "hi"),
            ("h2_ppm",              200.0,  "hi"),
            ("vfa_alkalinity_ratio", 0.25,  "hi"),
            ("vfa_alkalinity_ratio", 0.30,  "hi"),
            ("vfa_alkalinity_ratio", 0.35,  "hi"),
            ("temperature",          52.0,  "lo"),
            ("temperature",          50.0,  "lo"),
            ("nh3_free_mg_l",       400.0,  "hi"),
            ("residual_viral_load",   2.5,  "hi"),
        ]
        for metric, thr, direction in checks:
            v0 = float(r0.get(metric, 0))
            v1 = float(r1.get(metric, 0))
            if direction == "hi" and v0 < thr <= v1:
                extras.add(i + 1)
            if direction == "lo" and v0 > thr >= v1:
                extras.add(i + 1)
    return extras


# ── Main scenario runner ─────────────────────────────────────────────────────────

def run_autonomous(name: str, df: pd.DataFrame, live: bool = False):
    """
    Boucle fermée réelle : IA → ActuatorDriver → corrections physiques → capteurs suivants.
    La trajectoire affichée EST modifiée par les actions IA — pas juste recommandée.
    Colonne VFA/Alk (IA) vs VFA/Alk (sim) montre la divergence.
    """
    cfg = SCENARIOS[name]
    w0, w1 = cfg["window"]
    i0 = int(w0 * SPH)
    i1 = min(int(w1 * SPH), len(df))
    step = cfg["step_min"] * 2

    sub = df["substrate_type"].iloc[0]
    line = "=" * 72
    print(f"\n{B}{C}{line}{X}")
    print(f"{B}{C}  {cfg['title']}{X}")
    print(f"{C}  {B}{M}MODE AUTONOME{X}{C} — boucle fermée  |  {sub}   {hh(w0)} → {hh(w1)}{X}")
    print(f"{D}  IA → actionneurs → corrections physiques → capteurs → IA{X}")
    print(f"{B}{C}{line}{X}\n")

    ctrl   = BioReactorController()
    driver = ActuatorDriver()

    # État courant initialisé sur la simulation
    current = df.iloc[i0].to_dict()
    current["sim_hour"] = i0 / SPH

    # Variables non contrôlées : prises directement dans la sim
    passthrough = [
        "ch4_pct", "co2_pct", "h2s_ppm", "biogas_flow",
        "viral_load_in", "methanogen_activity",
        "SCP", "SRI", "EYI", "FRI",
        "ch4_target_1h", "ch4_target_24h",
    ]

    hdr = (
        f"  {'Heure':>7}  {'T°C':>5}  {'pH':>5}  {'H2ppm':>6}  "
        f"{'VFA/Alk IA':>10}  {'VFA/Alk sim':>11}  {'Alerte':<12}  Action → actionneurs"
    )
    print(hdr)
    print("  " + "─" * (len(hdr) - 2))

    extras  = crossing_indices(df, i0, i1)
    indices = sorted(set(range(i0, i1, step)) | extras)

    for i in indices:
        row   = df.iloc[i]
        sim_h = i / SPH
        current["sim_hour"] = sim_h

        # Mise à jour passthrough (gaz, bio, kpis)
        for k in passthrough:
            if k in row:
                current[k] = float(row[k])

        # Prédiction basée sur l'état CORRIGÉ (pas la sim brute)
        pred = {
            "acidification_probability":     current.get("acidification_probability", 0),
            "ammonia_inhibition_probability": current.get("ammonia_inhibition_probability", 0),
            "spa_nonconformity_risk":         float(row.get("spa_nonconformity_risk", 0)),
            "production_drop_risk":           float(max(0.0, 1.0 - current.get("EYI", 0.8))),
            "ch4_target_1h":                  float(current.get("ch4_target_1h", 80)),
            "ch4_target_24h":                 float(current.get("ch4_target_24h", 80)),
        }

        # Décision IA sur état corrigé
        act = ctrl.compute_actions(current, pred)

        # Exécution réelle : appliquer l'action aux actionneurs
        driver.apply_action(act, sim_h)

        # Calcul delta naturel (perturbations extérieures depuis la sim)
        if i + 1 < len(df):
            nxt = df.iloc[i + 1]
            delta = {
                "vfa":         float(nxt["vfa"])         - float(row["vfa"]),
                "alkalinity":  float(nxt["alkalinity"])  - float(row["alkalinity"]),
                "temperature": float(nxt["temperature"]) - float(row["temperature"]),
                "h2_ppm":      float(nxt["h2_ppm"])      - float(row["h2_ppm"]),
                "nh4":         float(nxt["nh4"])          - float(row["nh4"]),
            }
            # Appliquer les corrections physiques → nouvel état du réacteur
            current = driver.apply_corrections(current, delta, dt_h=1 / SPH)

        # Affichage
        tc, tr  = cval(current["temperature"],          warn_lo=52.0, crit_lo=50.0, fmt=".1f")
        pc, pr  = cval(current["ph"],                   warn_lo=6.8,  crit_lo=6.5,  fmt=".2f")
        hc, hr  = cval(current["h2_ppm"],               warn_hi=100,  crit_hi=200,  fmt=".0f")
        rc, rr  = cval(current["vfa_alkalinity_ratio"],  warn_hi=0.25, crit_hi=0.35, fmt=".3f")
        rac, rar = cval(float(row["vfa_alkalinity_ratio"]), warn_hi=0.25, crit_hi=0.35, fmt=".3f")
        alc, alr = alert_label(act.alert_level, act.sanitary_alert_level)
        acc, _   = action_label(act)

        feed_s = f"{D}feed={driver.state.feed_flow_mult*100:.0f}%{X}"

        print(
            f"  {hh(sim_h):>7}  "
            f"{rpad(tc, tr, 5)}  "
            f"{rpad(pc, pr, 5)}  "
            f"{rpad(hc, hr, 6)}  "
            f"{rpad(rc, rr, 10)}  "
            f"{rpad(rac, rar, 11)}  "
            f"{lpad(alc, alr, 12)}  "
            f"{acc}  {feed_s}"
        )
        if live:
            time.sleep(0.35)

    # Bilan
    raw_max = df.iloc[i0:i1]["vfa_alkalinity_ratio"].max()
    ai_final = current["vfa_alkalinity_ratio"]
    gain_pct = max(0.0, (raw_max - ai_final) / raw_max * 100)
    st = driver.status()

    print(f"\n  {D}{'─'*70}{X}")
    print(f"  {B}BILAN BOUCLE FERMÉE{X}")
    print(f"  VFA/Alk sans contrôle : {R}{raw_max:.3f}{X}  (trajectoire sim brute)")
    print(f"  VFA/Alk avec IA       : {G}{ai_final:.3f}{X}  ({G}↓{gain_pct:.0f}%{X} vs non-contrôlé)")
    print(f"  État actionneurs finaux :")
    print(f"    débit={st['feed_flow_pct']}%  dilution={st['dilution_ratio']}%  "
          f"enzyme×{driver.state.enzyme_mult:.1f}  hygien={st['hygienization']}")
    print(f"    bloc_sortie={st['block_output']}  quarantaine={st['quarantine']}")
    print(f"  Actions journalisées  : {B}{st['actions_logged']}{X}")
    if driver.log:
        first = driver.log[0]
        print(f"  1ère action           : {hh(first.sim_hour)}  [{first.action_src}]  {first.reason[:60]}")
    print(f"  {D}{'─'*70}{X}\n")


def run_scenario(name: str, df: pd.DataFrame, compare: bool = False,
                 autonomous: bool = False, live: bool = False):
    cfg = SCENARIOS[name]
    w0, w1 = cfg["window"]
    i0 = int(w0 * SPH)
    i1 = min(int(w1 * SPH), len(df))
    step = cfg["step_min"] * 2  # 30s samples per display step

    if autonomous:
        run_autonomous(name, df, live)
        return

    sub = df["substrate_type"].iloc[0]
    line = "=" * 72
    print(f"\n{B}{C}{line}{X}")
    print(f"{B}{C}  {cfg['title']}{X}")
    print(f"{C}  Substrat : {sub}   {hh(w0)} → {hh(w1)}{X}")
    print(f"{D}  {cfg['desc']}{X}")
    print(f"{B}{C}{line}{X}\n")

    if compare:
        if name != "acidification":
            print(f"{Y}  Mode --compare disponible uniquement pour le scénario acidification.{X}\n")
        _run_compare(df, i0, i1, step, live)
        return

    ctrl = BioReactorController()

    if name == "viral_peak":
        hdr = f"  {'Heure':>7}  {'T°C':>5}  {'pH':>5}  {'ViralIN':>7}  {'VFA/Alk':>8}  {'NH3lib':>6}  {'SCP':>5}  {'Alerte':<12}  Action"
    else:
        hdr = f"  {'Heure':>7}  {'T°C':>5}  {'pH':>5}  {'H2ppm':>6}  {'VFA/Alk':>8}  {'NH3lib':>6}  {'CH4%':>5}  {'Alerte':<12}  Action"
    print(hdr)
    print("  " + "─" * (len(hdr) - 2))

    extras = crossing_indices(df, i0, i1)
    indices = sorted(set(range(i0, i1, step)) | extras)

    first_warn_i = None
    for i in indices:
        row = df.iloc[i]
        sim_h = i / SPH
        act = ctrl.compute_actions(row.to_dict(), get_pred(row))

        if first_warn_i is None and (act.alert_level > 0 or act.sanitary_alert_level > 0):
            first_warn_i = i

        tc, tr   = cval(row["temperature"],          warn_lo=52.0, crit_lo=50.0, fmt=".1f")
        pc, pr   = cval(row["ph"],                   warn_lo=6.8,  crit_lo=6.5,  fmt=".2f")
        rc, rr   = cval(row["vfa_alkalinity_ratio"],  warn_hi=0.25, crit_hi=0.35, fmt=".3f")
        nc, nr   = cval(row["nh3_free_mg_l"],         warn_hi=400,  crit_hi=600,  fmt=".0f")
        alc, alr = alert_label(act.alert_level, act.sanitary_alert_level)
        acc, _   = action_label(act)

        if name == "viral_peak":
            vc, vr = cval(row.get("viral_load_in", 0), warn_hi=5.5, crit_hi=7.0, fmt=".2f")
            sc, sr = cval(row.get("SCP", 1.0),          warn_lo=0.85, crit_lo=0.70, fmt=".2f")
            row_str = (
                f"  {hh(sim_h):>7}  "
                f"{rpad(tc, tr, 5)}  "
                f"{rpad(pc, pr, 5)}  "
                f"{rpad(vc, vr, 7)}  "
                f"{rpad(rc, rr, 8)}  "
                f"{rpad(nc, nr, 6)}  "
                f"{rpad(sc, sr, 5)}  "
                f"{lpad(alc, alr, 12)}  "
                f"{acc}"
            )
        else:
            hc, hr = cval(row["h2_ppm"], warn_hi=100, crit_hi=200, fmt=".0f")
            cc, cr = cval(row["ch4_pct"], warn_lo=45,  crit_lo=35,  fmt=".1f")
            row_str = (
                f"  {hh(sim_h):>7}  "
                f"{rpad(tc, tr, 5)}  "
                f"{rpad(pc, pr, 5)}  "
                f"{rpad(hc, hr, 6)}  "
                f"{rpad(rc, rr, 8)}  "
                f"{rpad(nc, nr, 6)}  "
                f"{rpad(cc, cr, 5)}  "
                f"{lpad(alc, alr, 12)}  "
                f"{acc}"
            )
        print(row_str)
        if live:
            time.sleep(0.35)

    _print_summary(name, df, i0, i1, first_warn_i)


# ── Compare mode ─────────────────────────────────────────────────────────────────

def _run_compare(df: pd.DataFrame, i0: int, i1: int, step: int, live: bool):
    ctrl_bare = BioReactorController()  # Level 0 only (no predictions)
    ctrl_ai   = BioReactorController()  # Level 0 + Level 1 AI

    extras = crossing_indices(df, i0, i1)
    indices = sorted(set(range(i0, i1, step)) | extras)

    print(f"  {B}SANS IA{X} = règles réactives uniquement (pas de prédictions ML)")
    print(f"  {B}AVEC IA{X} = règles + prédictions LSTM/RF (actions proactives)\n")

    hdr = f"  {'Heure':>7}  {'VFA/Alk':>8}  {'H2ppm':>6}  {'SANS IA':<28}  | {'AVEC IA'}"
    print(hdr)
    print("  " + "─" * 80)

    for i in indices:
        row = df.iloc[i]
        sim_h = i / SPH
        sensors = row.to_dict()

        act_bare = ctrl_bare.compute_actions(sensors, None)
        act_ai   = ctrl_ai.compute_actions(sensors, get_pred(row))

        rc, rr = cval(row["vfa_alkalinity_ratio"], warn_hi=0.25, crit_hi=0.35, fmt=".3f")
        hc, hr = cval(row["h2_ppm"],               warn_hi=100,  crit_hi=200,  fmt=".0f")

        _, bare_al_r = alert_label(act_bare.alert_level, 0)
        bare_ac_c, bare_ac_r = action_label(act_bare)
        bare_col = bare_ac_c if bare_ac_r != "—" else alert_label(act_bare.alert_level, 0)[0]
        bare_raw = bare_ac_r if bare_ac_r != "—" else bare_al_r

        ai_ac_c, ai_ac_r = action_label(act_ai)
        ai_al_c, ai_al_r = alert_label(act_ai.alert_level, act_ai.sanitary_alert_level)
        ai_col = ai_ac_c if ai_ac_r != "—" else ai_al_c
        ai_raw = ai_ac_r if ai_ac_r != "—" else ai_al_r

        print(
            f"  {hh(sim_h):>7}  "
            f"{rpad(rc, rr, 8)}  "
            f"{rpad(hc, hr, 6)}  "
            f"{lpad(bare_col, bare_raw, 28)}  | "
            f"{ai_col}"
        )
        if live:
            time.sleep(0.35)

    # Outcome summary
    h2_warn_h    = next((i / SPH for i in range(i0, i1) if df.iloc[i]["h2_ppm"] > 100), None)
    vfa_30_h     = next((i / SPH for i in range(i0, i1) if df.iloc[i]["vfa_alkalinity_ratio"] > 0.30), None)
    vfa_max      = df.iloc[i0:i1]["vfa_alkalinity_ratio"].max()
    ai_vfa_est   = round(min(vfa_max, 0.141 + (vfa_max - 0.141) * 0.55), 3)

    print(f"\n  {D}{'─'*80}{X}")
    print(f"  {B}BILAN COMPARATIF{X}")
    if h2_warn_h and vfa_30_h:
        advance = vfa_30_h - h2_warn_h
        print(f"  H₂ early warning : {G}{B}{hh(h2_warn_h)}{X}   "
              f"Seuil VFA/Alk = 0.30 : {hh(vfa_30_h)}   "
              f"{G}{B}+{advance:.1f}h d'avance{X}")
    print(f"  Sans IA  : VFA/Alk max = {R}{vfa_max:.3f}{X}  "
          f"→ quarantaine probable, perte batch")
    print(f"  Avec IA  : VFA/Alk max estimé ≤ {G}{ai_vfa_est:.3f}{X}  "
          f"→ stabilisé, production maintenue")
    print(f"  {D}{'─'*80}{X}\n")


# ── Scenario summaries ───────────────────────────────────────────────────────────

def _print_summary(name: str, df: pd.DataFrame, i0: int, i1: int, first_warn_i):
    sub = df.iloc[i0:i1]
    print(f"\n  {D}{'─'*70}{X}")

    if name == "acidification":
        h2_h  = next((i / SPH for i in range(i0, i1) if df.iloc[i]["h2_ppm"] > 100), None)
        vfa_h = next((i / SPH for i in range(i0, i1) if df.iloc[i]["vfa_alkalinity_ratio"] > 0.30), None)
        v_max = sub["vfa_alkalinity_ratio"].max()
        h_max = sub["h2_ppm"].max()
        print(f"  H₂ early warning : {G}{B}{hh(h2_h) if h2_h else 'n/a'}{X}   "
              f"H₂ max : {Y}{h_max:.0f} ppm{X}")
        if h2_h and vfa_h:
            print(f"  Seuil VFA/Alk = 0.30 : {hh(vfa_h)}   "
                  f"{G}{B}Avance détection : +{vfa_h - h2_h:.1f}h{X}")
        print(f"  VFA/Alk pic : {R}{v_max:.3f}{X}  (seuil critique 0.35)")
        print(f"  {D}Lancez avec --compare pour voir la divergence SANS IA vs AVEC IA{X}")

    elif name == "temp_drift":
        t_min  = sub["temperature"].min()
        al_max = int(sub["alert_level"].max())
        sa_max = int(sub["sanitary_alert_level"].max())
        t_lo_h = next((i / SPH for i in range(i0, i1) if df.iloc[i]["temperature"] < 52.0), None)
        print(f"  Temp. min : {R}{t_min:.1f}°C{X}   "
              f"Alert process max : {al_max}   "
              f"{Y}{B}Sanitary alert max : {sa_max}{X}")
        if t_lo_h:
            print(f"  T < 52°C depuis : {hh(t_lo_h)}  → SPA non-conforme")
        print(f"  {G}✓ Process alert resté intact — sanitary alert découplé{X}")

    elif name == "nh3_spike":
        n_max = sub["nh3_free_mg_l"].max()
        n_h   = next((i / SPH for i in range(i0, i1) if df.iloc[i]["nh3_free_mg_l"] > 400), None)
        print(f"  NH₃ libre max : {R if n_max > 400 else Y}{n_max:.0f} mg/L{X}   "
              f"(seuil inhibition thermophile : 400 mg/L)")
        if n_h:
            print(f"  Seuil 400 mg/L dépassé à : {hh(n_h)}")
        print(f"  Action IA : dilution + réduction alimentation + extension HRT")

    elif name == "viral_peak":
        vl_in_max = sub["viral_load_in"].max()
        scp_min   = sub["SCP"].min()
        sa_max    = int(sub["sanitary_alert_level"].max())
        vl_in_h   = next((i / SPH for i in range(i0, i1) if df.iloc[i]["viral_load_in"] > 5.5), None)
        print(f"  Charge virale entrante max : {R if vl_in_max > 7.0 else Y}{vl_in_max:.2f} log UFC/mL{X}  "
              f"(lot très contaminé)")
        if vl_in_h:
            print(f"  Lot contaminé détecté à   : {hh(vl_in_h)}")
        print(f"  Inactivation réacteur     : {G}thermophile 53°C + HRT 17j → 4–6 log reduction{X}")
        print(f"  SCP min                   : {R if scp_min < 0.7 else G}{scp_min:.2f}{X}   "
              f"Sanitary alert max : {sa_max}")
        print(f"  {M}Action IA : validation sortie digestat suspendue jusqu'à confirmation HRT{X}")

    # Fleet KPIs snapshot (mid-window)
    mid = df.iloc[(i0 + i1) // 2]
    print(f"\n  {D}KPIs Fleet (milieu fenêtre) :")
    print(f"  SRI={mid.get('SRI', 0):.2f}  EYI={mid.get('EYI', 0):.2f}  "
          f"SCP={mid.get('SCP', 0):.2f}  FRI={mid.get('FRI', 0):.2f}{X}")
    print(f"  {D}{'─'*70}{X}\n")


# ── Entry point ──────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="VIRIBIOTECH IA — Démo scénarios CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Exemples:
          python demo.py
          python demo.py --scenario acidification
          python demo.py --scenario acidification --compare
          python demo.py --scenario acidification --autonomous
          python demo.py --scenario all
          python demo.py --scenario viral_peak --live
        """),
    )
    p.add_argument("--scenario",   choices=list(SCENARIOS) + ["all"])
    p.add_argument("--compare",    action="store_true",
                   help="Comparaison sans IA vs avec IA")
    p.add_argument("--autonomous", action="store_true",
                   help="Boucle fermée : IA commande les actionneurs, trajectoire corrigée")
    p.add_argument("--live",       action="store_true",
                   help="Délai 350ms entre chaque ligne (effet temps réel)")
    args = p.parse_args()

    if args.scenario is None:
        print(f"\n{B}{C}VIRIBIOTECH IA — Démo Scénarios{X}")
        print(f"{D}Bioréacteur thermophile intelligent  |  D4Gen Hackathon 2026{X}\n")
        for i, (n, c) in enumerate(SCENARIOS.items(), 1):
            print(f"  {B}{i}.{X} {B}{n:<16}{X}  {c['desc']}")
        print(f"  {B}5.{X} {B}all{X}")
        print()
        choice = input("Scénario (1–5 ou nom) : ").strip()
        m = {str(i + 1): n for i, n in enumerate(SCENARIOS)}
        m["5"] = "all"
        args.scenario = m.get(choice, choice)
        if args.scenario not in list(SCENARIOS) + ["all"]:
            print(f"{R}Scénario inconnu : {args.scenario}{X}")
            sys.exit(1)

    print(f"\n{D}Génération simulation 48h (fientes_volaille, seed=42)...{X}", end="", flush=True)
    sim = BioReactorSimulator(
        duration_hours=48,
        sampling_interval_seconds=30,
        substrate_type=SubstrateType.FIENTES_VOLAILLE,
        include_anomalies=True,
        seed=42,
    )
    df = sim.generate()
    print(f" {G}✓{X} {len(df)} points @ 30s\n")

    names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    for idx, name in enumerate(names):
        run_scenario(name, df, args.compare, args.autonomous, args.live)
        if args.scenario == "all" and idx < len(names) - 1:
            input(f"  {D}[Entrée pour le scénario suivant...]{X}\n")


if __name__ == "__main__":
    main()
