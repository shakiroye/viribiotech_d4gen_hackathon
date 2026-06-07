"""
VIRIBIOTECH — ActuatorDriver (fermeture de boucle)

Traduit un ControlAction en commandes physiques et applique les corrections
au vecteur capteurs suivant. Ferme la boucle :

  Sensors[t] → Controller → ControlAction → ActuatorDriver → Sensors[t+1]

Modèle physique simplifié mais cohérent avec la Note technique :
- Thermique  : approche exponentielle vers la consigne (τ = 0.5h)
- Hydraulique: réduction OLR → ralentit l'accumulation de VFA (~2h de délai)
- Dilution   : dilue instantanément VFA et NH4 au taux d'échange HRT
- Enzyme     : accélère la récupération de l'alcalinité
- Sanitaire  : bloc sortie + quarantaine (états irréversibles jusqu'à reset)
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional


# ── Constantes physiques ──────────────────────────────────────────────────────

TEMP_TAU_H      = 0.5     # constante de temps thermique (heures)
HRT_H           = 17 * 24 # HRT nominal en heures (17 jours)
ENZYME_ALK_RATE = 40.0    # mg CaCO₃/L/h récupérés par unité d'enzyme normalisée
VFA_FEED_EXP    = 1.8     # exposant non-linéaire : réduction OLR → ralentit VFA²


# ── État actionneurs ──────────────────────────────────────────────────────────

@dataclass
class ActuatorState:
    """État courant de tous les actionneurs commandables."""
    temp_setpoint:       float = 53.0   # °C consigne chauffage
    feed_flow_mult:      float = 1.0    # multiplicateur débit (1.0 = nominal)
    dilution_ratio:      float = 0.0    # fraction de dilution active (0–0.30)
    enzyme_mult:         float = 1.0    # multiplicateur dose enzyme
    inoculum_mult:       float = 1.0    # multiplicateur inoculum
    hygienization_on:    bool  = False  # cycle 70°C/60min en cours
    hygienization_hold:  float = 60.0  # minutes de maintien
    block_output:        bool  = False  # sortie digestat bloquée
    quarantine:          bool  = False  # lot en quarantaine


@dataclass
class ActuatorLog:
    sim_hour:   float
    action_src: str   # "HARD_RULE" | "AI_SUPERVISORY"
    changes:    Dict[str, Any]
    reason:     str


# ── Driver principal ──────────────────────────────────────────────────────────

class ActuatorDriver:
    """
    Reçoit un ControlAction et met à jour l'état actionneurs.
    Puis calcule les corrections physiques à appliquer aux capteurs.
    """

    def __init__(self):
        self.state = ActuatorState()
        self.log:  List[ActuatorLog] = []

    # ── Appliquer une ControlAction à l'état actionneurs ─────────────────────

    def apply_action(self, action, sim_hour: float) -> ActuatorState:
        """
        Traduit un ControlAction en changements d'état actionneurs.
        Les actions irréversibles (quarantaine, bloc sortie) restent
        jusqu'à reset() explicite.
        """
        s = self.state
        changes: Dict[str, Any] = {}

        # Thermique
        if action.temp_setpoint_adjust is not None:
            new_sp = 53.0 + action.temp_setpoint_adjust
            if abs(new_sp - s.temp_setpoint) > 0.05:
                s.temp_setpoint = round(new_sp, 2)
                changes["temp_setpoint"] = s.temp_setpoint

        if action.hygienization_trigger:
            s.hygienization_on   = True
            s.hygienization_hold = action.hygienization_hold_min or 60.0
            s.temp_setpoint      = 70.0
            changes["hygienization"] = f"70°C / {s.hygienization_hold:.0f}min"

        # Hydraulique
        if action.feed_flow_adjust is not None:
            if action.feed_flow_adjust == -999:  # arrêt total
                new_mult = 0.0
            else:
                # Setpoint ABSOLU depuis le nominal (pas cumulatif) :
                # feed_flow_adjust=-0.20 → target = 80% du nominal
                new_mult = max(0.05, 1.0 + action.feed_flow_adjust)
            # On ne peut que réduire via ControlAction (la remontée passe par reset_reversible)
            if new_mult < s.feed_flow_mult:
                s.feed_flow_mult = round(new_mult, 3)
                changes["feed_flow_mult"] = s.feed_flow_mult

        if action.dilution_ratio is not None and action.dilution_ratio > 0:
            # Setpoint absolu : on prend le maximum demandé
            new_dil = min(0.35, max(s.dilution_ratio, action.dilution_ratio))
            if abs(new_dil - s.dilution_ratio) > 0.01:
                s.dilution_ratio = round(new_dil, 3)
                changes["dilution_ratio"] = s.dilution_ratio

        # Biologique
        if action.enzyme_dose_adjust is not None:
            s.enzyme_mult = round(1.0 + action.enzyme_dose_adjust, 2)
            changes["enzyme_mult"] = s.enzyme_mult

        if action.inoculum_injection is not None:
            s.inoculum_mult = round(1.0 + action.inoculum_injection, 2)
            changes["inoculum_mult"] = s.inoculum_mult

        # Sanitaire (irréversible)
        if action.block_output and not s.block_output:
            s.block_output = True
            changes["block_output"] = True

        if action.quarantine_lot and not s.quarantine:
            s.quarantine = True
            changes["quarantine"] = True

        if changes:
            self.log.append(ActuatorLog(
                sim_hour=sim_hour,
                action_src=action.source,
                changes=changes,
                reason=action.reason,
            ))

        return self.state

    # ── Appliquer les corrections physiques aux capteurs ─────────────────────

    def apply_corrections(
        self,
        sensors: Dict[str, float],
        delta_from_sim: Dict[str, float],
        dt_h: float = 1 / 120,
    ) -> Dict[str, float]:
        """
        Calcule les capteurs du pas suivant en combinant :
          - les perturbations naturelles (delta_from_sim : ce qui change dans la sim)
          - les corrections dues aux actionneurs (état courant)

        delta_from_sim : différence sim[i+1] - sim[i] pour chaque variable.
                         Représente les forçages externes (charge entrante, etc.)
        dt_h           : durée d'un pas de simulation en heures (30s → 1/120)
        """
        s    = sensors.copy()
        drv  = self.state

        # ── 1. Thermique ──────────────────────────────────────────────────────
        # Perturbation externe (ex : dérive du chauffage)
        s["temperature"] += delta_from_sim.get("temperature", 0)
        # Correction : approche exponentielle vers la consigne
        temp_err = drv.temp_setpoint - s["temperature"]
        s["temperature"] += temp_err * (1 - np.exp(-dt_h / TEMP_TAU_H))
        s["temperature"]  = float(np.clip(s["temperature"], 35, 80))

        # ── 2. Hydraulique : VFA & alcalinité ────────────────────────────────
        base_delta_vfa = delta_from_sim.get("vfa", 0)
        base_delta_alk = delta_from_sim.get("alkalinity", 0)

        # OLR réduit → la GÉNÉRATION de VFA est amortie, pas la consommation.
        # Un delta positif (accumulation due au substrat entrant) est réduit.
        # Un delta négatif (consommation par les méthanogènes) est laissé intact.
        if drv.feed_flow_mult < 1.0 and base_delta_vfa > 0:
            damping = drv.feed_flow_mult ** VFA_FEED_EXP
            base_delta_vfa *= damping
            if base_delta_alk < 0:
                base_delta_alk *= damping   # moins d'alcalinité consommée aussi

        # Plancher réaliste : les AGV ne disparaissent pas instantanément
        s["vfa"]        = max(200.0,  s["vfa"]        + base_delta_vfa)
        s["alkalinity"] = max(300.0,  s["alkalinity"] + base_delta_alk)

        # Dilution : échange de volume (vitesse ∝ dilution_ratio / HRT)
        if drv.dilution_ratio > 0:
            exchange_rate = drv.dilution_ratio / HRT_H  # fraction/h échangée
            dil_factor    = np.exp(-exchange_rate * dt_h)
            s["vfa"]      *= dil_factor
            s["nh4"]       = max(100.0, s["nh4"] * (0.5 + 0.5 * dil_factor))

        # ── 3. Biologique : enzyme → récupération alcalinité ─────────────────
        if drv.enzyme_mult > 1.0:
            alk_gain = ENZYME_ALK_RATE * (drv.enzyme_mult - 1.0) * dt_h
            s["alkalinity"] = min(6000.0, s["alkalinity"] + alk_gain)

        # ── 4. Recalcul dérivés couplés ───────────────────────────────────────
        ratio = s["vfa"] / s["alkalinity"] if s["alkalinity"] > 0 else 0
        s["vfa_alkalinity_ratio"] = float(np.clip(ratio, 0, 2))

        s["ph"] = float(np.clip(
            7.65 - 1.2 * s["vfa_alkalinity_ratio"]
            + 0.08 * np.sin(2 * np.pi * (s.get("sim_hour", 0)) / 24),
            5.2, 8.5,
        ))

        s["orp"] = float(np.clip(
            -350 + 50 * (7.4 - s["ph"])
            + 30 * (0.9 - s.get("methanogen_activity", 0.86)),
            -480, -60,
        ))

        # NH3 libre (Henderson-Hasselbalch corrigé température)
        pka = 0.09018 + 2729.92 / (s["temperature"] + 273.15)
        frac_nh3 = 1.0 / (1.0 + 10.0 ** (pka - s["ph"]))
        s["nh3_free_mg_l"] = float(np.clip(s["nh4"] * frac_nh3, 0, 2000))

        nh3_inhib = float(np.clip((s["nh3_free_mg_l"] - 400) / 800, 0, 1))
        vfa_inhib = float(np.clip((s["vfa_alkalinity_ratio"] - 0.2) / 0.65, 0, 1))
        s["inhibition_index"] = float(np.clip(0.55 * nh3_inhib + 0.45 * vfa_inhib, 0, 1))

        # Probabilités prédictives mises à jour (logistiques)
        s["acidification_probability"] = float(
            1.0 / (1.0 + np.exp(-18 * (s["vfa_alkalinity_ratio"] - 0.32)))
        )
        s["ammonia_inhibition_probability"] = float(
            1.0 / (1.0 + np.exp(-0.007 * (s["nh3_free_mg_l"] - 500)))
        )

        # ── 5. Gaz : H2 couplé à la vitesse de changement de VFA ─────────────
        # H2 est un précurseur : monte quand VFA accélère
        vfa_change_rate = base_delta_vfa / (s["alkalinity"] * dt_h + 1e-6)
        h2_natural = delta_from_sim.get("h2_ppm", 0)
        if base_delta_vfa < 0:
            # VFA réduit → H2 redescend
            s["h2_ppm"] = max(5.0, s["h2_ppm"] + h2_natural * drv.feed_flow_mult)
        else:
            s["h2_ppm"] = max(5.0, s["h2_ppm"] + h2_natural)
        s["h2_ppm"] = float(np.clip(s["h2_ppm"], 0, 1200))

        return s

    # ── Utilitaires ──────────────────────────────────────────────────────────

    def reset_reversible(self):
        """Remet à zéro les actions réversibles (après récupération)."""
        s = self.state
        s.feed_flow_mult = min(1.0, s.feed_flow_mult + 0.05)  # remontée progressive
        s.dilution_ratio = max(0.0, s.dilution_ratio - 0.05)
        s.enzyme_mult    = max(1.0, s.enzyme_mult    - 0.1)
        s.inoculum_mult  = 1.0
        if s.hygienization_on:
            s.hygienization_on  = False
            s.temp_setpoint     = 53.0

    def status(self) -> Dict[str, Any]:
        s = self.state
        return {
            "temp_setpoint":    s.temp_setpoint,
            "feed_flow_pct":    round(s.feed_flow_mult * 100, 1),
            "dilution_ratio":   round(s.dilution_ratio * 100, 1),
            "enzyme_mult":      s.enzyme_mult,
            "hygienization":    s.hygienization_on,
            "block_output":     s.block_output,
            "quarantine":       s.quarantine,
            "actions_logged":   len(self.log),
        }

    def last_changes(self, n: int = 5) -> List[Dict]:
        return [
            {"hour": e.sim_hour, "src": e.action_src,
             "changes": e.changes, "reason": e.reason[:80]}
            for e in self.log[-n:]
        ]
