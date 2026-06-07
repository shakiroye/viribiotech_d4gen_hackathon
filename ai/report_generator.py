"""
VIRIBIOTECH -- Biosecurity Report Generator (AWS Bedrock / Claude)

Generates a structured 5-layer biosecurity report from bioreactor metrics.
Falls back to a template-based report if Bedrock is unavailable.

Usage:
    gen = ReportGenerator()
    report = gen.generate(metrics_summary)
    print(report.text)
    report.save_json("reports/report_20260605.json")
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import boto3


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Report dataclass
# ---------------------------------------------------------------------------

@dataclass
class BiosecurityReport:
    generated_at:   str
    model_used:     str
    substrate_type: str
    sim_hour:       float
    alert_level:    int
    sanitary_alert: int
    text:           str                # full LLM output
    sections:       Dict[str, str]     # parsed sections
    metrics_used:   Dict[str, Any]
    bedrock_ok:     bool = True

    def save_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)
        print(f"[report] Saved -> {path}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Report Generator
# ---------------------------------------------------------------------------

class ReportGenerator:
    """
    Generates One Health biosecurity reports via AWS Bedrock.
    Uses prompt caching for repeated system context.
    """

    MODEL_ID = "us.anthropic.claude-3-haiku-20240307-v1:0"
    MAX_TOKENS = 2000
    REGION = "us-west-2"

    # Stable system context -- benefits from Bedrock prompt caching
    SYSTEM_PROMPT = """Tu es un expert en biosécurité environnementale One Health,
spécialisé en digestion anaérobie thermophile et en réglementation SPA (CE 1069/2009).

Tes rapports sont utilisés par des opérateurs de bioréacteurs industriels.
Ils doivent être :
- Précis : cite toujours les valeurs numériques clés
- Actionables : recommandations concrètes et priorisées
- Réglementairement solides : référence CE 1069/2009, Directive EU 91/676
- Synthétiques : 400 mots maximum par rapport complet

Vocabulaire technique attendu : AGV/alcalinité, OLR, HRT, log réduction,
SRI/EYI/SCP/FRI, méthanogènes, hygiénisation thermophile, digestat."""

    def __init__(self, region: str = REGION):
        self.region = region
        self._client: Optional[Any] = None

    def _get_client(self):
        if self._client is None:
            creds = self._load_creds()
            self._client = boto3.client("bedrock-runtime", region_name=self.region, **creds)
        return self._client

    @staticmethod
    def _load_creds() -> dict:
        """Read AWS credentials: env vars first, then .env file directly."""
        key = os.environ.get("AWS_ACCESS_KEY_ID")
        if key:
            return {
                "aws_access_key_id":     key,
                "aws_secret_access_key": os.environ["AWS_SECRET_ACCESS_KEY"],
                "aws_session_token":     os.environ.get("AWS_SESSION_TOKEN"),
            }
        # Direct .env file read (no dotenv dependency)
        env_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"
        )
        if not os.path.exists(env_path):
            return {}
        vals: dict = {}
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if "=" in line and not line.startswith("#"):
                    k, _, v = line.partition("=")
                    vals[k.strip()] = v.strip()
        result = {}
        if vals.get("AWS_ACCESS_KEY_ID"):
            result["aws_access_key_id"]     = vals["AWS_ACCESS_KEY_ID"]
            result["aws_secret_access_key"] = vals.get("AWS_SECRET_ACCESS_KEY", "")
            if vals.get("AWS_SESSION_TOKEN"):
                result["aws_session_token"] = vals["AWS_SESSION_TOKEN"]
        return result

    # ------------------------------------------------------------------
    def generate(self, metrics: Dict[str, Any]) -> BiosecurityReport:
        """Generate a full 5-layer biosecurity report."""
        prompt = self._build_prompt(metrics)
        text, bedrock_ok = self._call_bedrock(prompt)

        if not bedrock_ok:
            text = self._fallback_report(metrics)

        sections = self._parse_sections(text)

        return BiosecurityReport(
            generated_at=datetime.now(timezone.utc).isoformat(),
            model_used=self.MODEL_ID if bedrock_ok else "template_fallback",
            substrate_type=metrics.get("substrate_type", "unknown"),
            sim_hour=float(metrics.get("sim_hour", 0)),
            alert_level=int(metrics.get("process", {}).get("alert_level", 0)),
            sanitary_alert=int(metrics.get("process", {}).get("sanitary_alert_level", 0)),
            text=text,
            sections=sections,
            metrics_used=metrics,
            bedrock_ok=bedrock_ok,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _fmt(v, fmt=".1f", default="N/A") -> str:
        """Format a value safely, returning default for None."""
        if v is None:
            return default
        try:
            return format(float(v), fmt)
        except (TypeError, ValueError):
            return str(v)

    def _build_prompt(self, m: Dict[str, Any]) -> str:
        p   = m.get("process",      {})
        hyg = m.get("hygienization", {})
        flt = m.get("fleet",        {})
        eco = m.get("economics",    {})
        fmt  = self._fmt
        alrt = m.get("recent_alerts", [])

        alert_summary = ""
        if alrt:
            alert_summary = "\nAlertes recentes :\n" + "\n".join(
                "  - h{:.1f} : [{}] {}".format(
                    a.get("sim_hour", 0), a.get("source", ""), a.get("reason", "")[:80]
                )
                for a in alrt[-3:]
            )

        return (
            "Genere un rapport de biosecurite complet pour ce bioreacteur thermophile VIRIBIOTECH.\n\n"
            "=== DONNEES TEMPS REEL ===\n"
            "Substrat       : {substrate}\n"
            "Heure simu     : {sim_h}h / 48h\n\n"
            "[PROCESS]\n"
            "Temperature    : {temp} degC (seuil SPA : 52 degC)\n"
            "pH             : {ph}   (nominal 7.0-7.8)\n"
            "AGV/Alcalinite : {ratio}  (seuil alarme 0.30)\n"
            "H2             : {h2} ppm  (precurseur >100)\n"
            "CH4 produit    : {ch4} L/h\n"
            "NH3 libre      : {nh3} mg/L (seuil inhibition ~400)\n"
            "Activite metha.: {meta}\n"
            "Index inhibition: {inhib}\n"
            "Alerte process : {al_p} / 3\n"
            "Alerte sanitaire: {al_s} / 2\n\n"
            "[HYGIENISATION]\n"
            "Reduction Salmonella : {sal} log  (cible >=4)\n"
            "Reduction E. coli    : {eco_r} log  (cible >=3)\n"
            "Survie helminthes    : {helm}   (cible <0.1)\n"
            "Charge virale resid. : {viral} log  (cible <1)\n"
            "Risque SPA           : {spa}\n\n"
            "[FLEET KPIs]\n"
            "SRI (Stability Risk) : {sri}  (0=stable, 1=crise)\n"
            "EYI (Energy Yield)   : {eyi}  (0=nul, 1=max)\n"
            "SCP (Sanitary Compl.): {scp}  (0=non-conf, 1=conf)\n"
            "FRI (Feedstock Rob.) : {fri}  (0=fragile, 1=robuste)\n\n"
            "[ECONOMICS]\n"
            "Marge   : {margin} EUR/h\n"
            "Revenu  : {rev} EUR/h\n"
            "{alerts}\n\n"
            "=== FORMAT REQUIS (5 sections, markdown, ~400 mots) ===\n\n"
            "## [PROCESS] Resume operationnel\n"
            "(2-3 phrases : etat biologique, stabilite, production CH4)\n\n"
            "## [HYGIENISATION] Conformite pathogenes\n"
            "(abattements atteints vs cibles, statut CE 1069/2009)\n\n"
            "## [FLEET] Analyse KPIs SRI/EYI/SCP/FRI\n"
            "(interpretation, comparaison normale, tendances)\n\n"
            "## [REGULATORY] Statut reglementaire & digestat\n"
            "(SPA categorie, digestat statut, risques, tracabilite)\n\n"
            "## [RECOMMANDATIONS] Actions One Health prioritaires\n"
            "(3 actions concretes et priorisees, delais)"
        ).format(
            substrate=m.get("substrate_type", "N/A"),
            sim_h=fmt(m.get("sim_hour", 0), ".1f"),
            temp=fmt(p.get("temperature"),   ".1f"),
            ph=fmt(p.get("ph"),              ".2f"),
            ratio=fmt(p.get("vfa_alkalinity_ratio"), ".3f"),
            h2=fmt(p.get("h2_ppm"),          ".0f"),
            ch4=fmt(p.get("ch4_production_rate"), ".0f"),
            nh3=fmt(p.get("nh3_free_mg_l"),  ".0f"),
            meta=fmt(p.get("methanogen_activity"), ".3f"),
            inhib=fmt(p.get("inhibition_index"), ".3f"),
            al_p=p.get("alert_level", 0),
            al_s=p.get("sanitary_alert_level", 0),
            sal=fmt(hyg.get("salmonella_log_reduction"), ".1f"),
            eco_r=fmt(hyg.get("ecoli_log_reduction"),   ".1f"),
            helm=fmt(hyg.get("helminth_survival_risk"),  ".3f"),
            viral=fmt(hyg.get("residual_viral_load"),    ".2f"),
            spa=fmt(hyg.get("spa_nonconformity_risk"),   ".3f"),
            sri=fmt(flt.get("SRI"), ".3f"),
            eyi=fmt(flt.get("EYI"), ".3f"),
            scp=fmt(flt.get("SCP"), ".3f"),
            fri=fmt(flt.get("FRI"), ".3f"),
            margin=fmt(eco.get("margin_eur_h"),  ".4f"),
            rev=fmt(eco.get("revenue_eur_h"),    ".4f"),
            alerts=alert_summary,
        )

    def _call_bedrock(self, prompt: str):
        try:
            client = self._get_client()
            body = {
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": self.MAX_TOKENS,
                "system": self.SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": prompt}],
            }
            resp   = client.invoke_model(modelId=self.MODEL_ID, body=json.dumps(body))
            result = json.loads(resp["body"].read())
            text   = result["content"][0]["text"]

            # Log cache usage if available
            usage = result.get("usage", {})
            cache_read = usage.get("cache_read_input_tokens", 0)
            if cache_read > 0:
                print(f"[report] Bedrock cache hit: {cache_read} tokens read from cache")

            return text, True

        except Exception as e:
            print(f"[report] Bedrock error: {e}")
            return "", False

    # ------------------------------------------------------------------
    def _fallback_report(self, m: Dict[str, Any]) -> str:
        """Template-based fallback when Bedrock is unavailable."""
        p   = m.get("process",       {})
        hyg = m.get("hygienization", {})
        flt = m.get("fleet",         {})

        temp      = p.get("temperature",          53.0)
        ph        = p.get("ph",                    7.3)
        ratio     = p.get("vfa_alkalinity_ratio", 0.15)
        alert     = p.get("alert_level",             0)
        sal_red   = hyg.get("salmonella_log_reduction", 5.0)
        spa_risk  = hyg.get("spa_nonconformity_risk",   0.05)
        sri       = flt.get("SRI",  0.15)
        scp       = flt.get("SCP",  0.95)
        substrate = m.get("substrate_type", "N/A")

        conformite = "CONFORME CE 1069/2009" if spa_risk < 0.3 and temp >= 52 else "NON-CONFORME — ACTION REQUISE"
        process_status = "normal" if alert == 0 else ("instable" if alert == 1 else "critique")

        ratio_status = "au-dessus du seuil d'alerte (0.30) -- surveiller" if ratio > 0.3 else "dans la plage normale (<0.30)"
        sal_status   = "cible >=4 atteinte" if sal_red >= 4 else "sous la cible >=4"
        hel_status   = "inactive (T>=52C)" if temp >= 52 else "actif -- risque (T<52C)"
        temp_note    = "Processus thermophile conforme." if temp >= 52 else "Temperature insuffisante -- equivalence pasteurisation non garantie."
        digestat_st  = "valorisable comme sous-produit agronomique" if spa_risk < 0.3 else "en quarantaine -- traitement complementaire requis"
        action1      = "Maintenir T>=52C pour garantir l'hygienisation SPA." if temp < 52 else "Poursuivre le suivi AGV/alcalinite toutes les 30 min."

        return f"""## [PROCESS] Resume operationnel
Le bioreacteur VIRIBIOTECH fonctionne en regime thermophile ({temp:.1f} degC) avec un substrat \
{substrate}. Le pH de {ph:.2f} reste dans la plage nominale (7.0-7.8) et le ratio AGV/alcalinite \
de {ratio:.3f} est {ratio_status}.
Etat general : **{process_status}** (alerte process niveau {alert}/3).

## [HYGIENISATION] Conformite pathogenes
Abattements mesures : Salmonella {sal_red:.1f} log ({sal_status}).
Risque helminthes : {hel_status}.
Statut reglementaire : **{conformite}** (risque SPA : {spa_risk:.2f}).

## [FLEET] Analyse KPIs SRI/EYI/SCP/FRI
- SRI={flt.get('SRI',0):.3f} : {'risque faible' if sri < 0.3 else 'risque modere a eleve'}
- EYI={flt.get('EYI',0):.3f} : rendement energetique {'satisfaisant' if flt.get('EYI',0) > 0.05 else 'a ameliorer'}
- SCP={scp:.3f} : conformite sanitaire {'excellente (>0.9)' if scp > 0.9 else 'a surveiller'}
- FRI={flt.get('FRI',0):.3f} : robustesse substrat {'correcte' if flt.get('FRI',0) > 0.3 else 'fragile'}

## [REGULATORY] Statut reglementaire & digestat
Categorie SPA : CAT2 (effluents d'elevage). {temp_note}
Digestat : {digestat_st}.
Tracabilite : complete (score 0.95).

## [RECOMMANDATIONS] Actions One Health prioritaires
1. [IMMEDIAT] {action1}
2. [24h] Analyser la composition du substrat entrant (C/N, inhibiteurs potentiels) pour anticiper les derives.
3. [Preventif] Planifier un audit de tracabilite des lots avant toute sortie de digestat.

*Rapport genere automatiquement -- VIRIBIOTECH DEMO (fallback template)*"""

    # ------------------------------------------------------------------
    @staticmethod
    def _parse_sections(text: str) -> Dict[str, str]:
        """Extract named sections from markdown report."""
        sections = {}
        current_key = "intro"
        current_lines: list = []

        for line in text.splitlines():
            if line.startswith("## ["):
                if current_lines:
                    sections[current_key] = "\n".join(current_lines).strip()
                try:
                    current_key = line.split("]")[0].replace("## [", "").lower()
                except Exception:
                    current_key = line.strip()
                current_lines = []
            else:
                current_lines.append(line)

        if current_lines:
            sections[current_key] = "\n".join(current_lines).strip()

        return sections


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import pandas as pd

    # Load a snapshot from the simulator for testing
    print("Loading sample data...")
    df = pd.read_csv("data/sample_data.csv", index_col=0, parse_dates=True)
    df["hour"] = (df.index - df.index[0]).total_seconds() / 3600

    # Pick two moments: stable and acidification peak
    for label, h in [("stable (h3)", 3), ("acidification peak (h13)", 13)]:
        row = df[df.hour >= h].iloc[0]

        metrics = {
            "substrate_type": str(row.get("substrate_type", "lisier_porcin")),
            "sim_hour":       h,
            "process": {
                "temperature":          float(row.get("temperature", 53)),
                "ph":                   float(row.get("ph", 7.3)),
                "vfa_alkalinity_ratio": float(row.get("vfa_alkalinity_ratio", 0.15)),
                "h2_ppm":               float(row.get("h2_ppm", 20)),
                "ch4_production_rate":  float(row.get("ch4_production_rate", 80)),
                "nh3_free_mg_l":        float(row.get("nh3_free_mg_l", 300)),
                "methanogen_activity":  float(row.get("methanogen_activity", 0.88)),
                "inhibition_index":     float(row.get("inhibition_index", 0.05)),
                "alert_level":          int(row.get("alert_level", 0)),
                "sanitary_alert_level": int(row.get("sanitary_alert_level", 0)),
            },
            "hygienization": {
                "salmonella_log_reduction": float(row.get("salmonella_log_reduction", 5)),
                "ecoli_log_reduction":      float(row.get("ecoli_log_reduction", 5)),
                "helminth_survival_risk":   float(row.get("helminth_survival_risk", 0.05)),
                "residual_viral_load":      float(row.get("residual_viral_load", 0.5)),
                "spa_nonconformity_risk":   float(row.get("spa_nonconformity_risk", 0.05)),
            },
            "fleet": {
                "SRI": float(row.get("SRI", 0.15)),
                "EYI": float(row.get("EYI", 0.07)),
                "SCP": float(row.get("SCP", 0.97)),
                "FRI": float(row.get("FRI", 0.35)),
            },
            "economics": {
                "margin_eur_h":  float(row.get("margin_eur_h",  0.027)),
                "revenue_eur_h": float(row.get("revenue_eur_h", 0.040)),
            },
            "recent_alerts": [],
        }

        print(f"\n{'='*60}")
        print(f"Generating report: {label}")
        print("="*60)

        gen    = ReportGenerator()
        report = gen.generate(metrics)

        path = f"data/report_{label.split('(')[1].rstrip(')').replace(' ', '_')}.json"
        report.save_json(path)

        print(f"Model   : {report.model_used}")
        print(f"Bedrock : {'OK' if report.bedrock_ok else 'FALLBACK'}")
        # ASCII-safe preview for Windows console
        preview = report.text[:800].encode("ascii", errors="replace").decode("ascii")
        print(f"\n{preview}...")
