"""
VIRIBIOTECH -- Streamlit Dashboard
5 vues : Process | Prédiction | Fleet KPIs | Conformité SPA | Rapport IA

Dépend de l'API FastAPI sur http://localhost:8000
Lancer : streamlit run dashboard/app.py
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

import plotly.graph_objects as go
import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Config page
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="VIRIBIOTECH",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

API = "http://localhost:8000"
REFRESH_S = 2   # auto-refresh interval (increased to reduce reloads)

# Initialize session state for caching between runs
if 'last_fetch_time' not in st.session_state:
    st.session_state.last_fetch_time = {}
    st.session_state.cached_data = {}

# ---------------------------------------------------------------------------
# API helpers (optimized with longer cache)
# ---------------------------------------------------------------------------

@st.cache_data(ttl=REFRESH_S)
def fetch_status() -> Optional[Dict]:
    try:
        return requests.get(f"{API}/status", timeout=2).json()
    except Exception:
        return None

@st.cache_data(ttl=REFRESH_S)
def fetch_metrics(n: int = 120) -> List[Dict]:
    try:
        return requests.get(f"{API}/metrics?n={n}", timeout=2).json().get("readings", [])
    except Exception:
        return []

@st.cache_data(ttl=REFRESH_S)
def fetch_alerts() -> List[Dict]:
    try:
        return requests.get(f"{API}/alerts", timeout=2).json().get("alerts", [])
    except Exception:
        return []

@st.cache_data(ttl=REFRESH_S)
def fetch_fleet() -> Optional[Dict]:
    try:
        return requests.get(f"{API}/fleet", timeout=2).json()
    except Exception:
        return None

@st.cache_data(ttl=REFRESH_S)
def fetch_compliance() -> Optional[Dict]:
    try:
        return requests.get(f"{API}/compliance", timeout=2).json()
    except Exception:
        return None

@st.cache_data(ttl=REFRESH_S)
def fetch_prediction() -> Optional[Dict]:
    try:
        r = requests.get(f"{API}/prediction", timeout=2)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None

def fetch_report() -> Optional[Dict]:
    try:
        return requests.get(f"{API}/report/latest", timeout=2).json()
    except Exception:
        return None

def trigger_report():
    try:
        requests.post(f"{API}/report", timeout=2)
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------

def alert_color(level: int) -> str:
    return {0: "#2ecc71", 1: "#f39c12", 2: "#e74c3c", 3: "#8e44ad"}.get(level, "#95a5a6")

def alert_label(level: int) -> str:
    return {0: "✅ OK", 1: "⚠️ Warning", 2: "🚨 Critical", 3: "🔴 Quarantine"}.get(level, "?")

def kpi_color(name: str, value: float) -> str:
    """Green = good direction, red = bad."""
    if name == "SRI":   return "#e74c3c" if value > 0.4 else ("#f39c12" if value > 0.2 else "#2ecc71")
    if name == "EYI":   return "#e74c3c" if value < 0.03 else ("#f39c12" if value < 0.06 else "#2ecc71")
    if name == "SCP":   return "#e74c3c" if value < 0.7 else ("#f39c12" if value < 0.9 else "#2ecc71")
    if name == "FRI":   return "#e74c3c" if value < 0.2 else ("#f39c12" if value < 0.4 else "#2ecc71")
    return "#3498db"

# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------

def time_series_chart(
    readings: List[Dict],
    cols: List[str],
    title: str,
    y_label: str,
    h_lines: Optional[List[Dict]] = None,
    colors: Optional[List[str]] = None,
) -> go.Figure:
    fig = go.Figure()
    default_colors = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6", "#e74c3c"]
    for i, col in enumerate(cols):
        x = [r.get("sim_hour", i) for i, r in enumerate(readings)]
        y = [r.get(col) for r in readings]
        c = (colors or default_colors)[i % len(default_colors)]
        fig.add_trace(go.Scatter(x=x, y=y, name=col, line=dict(color=c, width=2), mode="lines"))

    if h_lines:
        for hl in h_lines:
            fig.add_hline(
                y=hl["y"], line_dash="dash",
                line_color=hl.get("color", "#e74c3c"),
                annotation_text=hl.get("label", ""),
                annotation_position="bottom right",
            )

    fig.update_layout(
        title=title, yaxis_title=y_label, xaxis_title="Heure simulation (h)",
        height=280, margin=dict(l=40, r=20, t=40, b=30),
        legend=dict(orientation="h", y=-0.25),
        plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
        font=dict(color="#fafafa"),
        xaxis=dict(gridcolor="#2c2c2c"), yaxis=dict(gridcolor="#2c2c2c"),
    )
    return fig


def gauge_chart(name: str, value: float, min_v: float = 0, max_v: float = 1) -> go.Figure:
    color = kpi_color(name, value)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(value, 3),
        title={"text": name, "font": {"size": 18, "color": "#fafafa"}},
        number={"font": {"size": 28, "color": color}},
        gauge={
            "axis": {"range": [min_v, max_v], "tickcolor": "#fafafa"},
            "bar":  {"color": color},
            "bgcolor": "#1c1c2e",
            "steps": [
                {"range": [min_v, max_v * 0.33], "color": "#1a1a2e"},
                {"range": [max_v * 0.33, max_v * 0.66], "color": "#16213e"},
                {"range": [max_v * 0.66, max_v], "color": "#0f3460"},
            ],
            "threshold": {"line": {"color": "#e74c3c", "width": 2}, "thickness": 0.75, "value": max_v * 0.8},
        },
    ))
    fig.update_layout(height=200, margin=dict(l=20, r=20, t=30, b=10), paper_bgcolor="#0e1117")
    return fig


def alert_bar_chart(readings: List[Dict]) -> go.Figure:
    x = [r.get("sim_hour", i) for i, r in enumerate(readings)]
    y = [r.get("alert_level", 0) for r in readings]
    colors = [alert_color(int(v)) for v in y]
    fig = go.Figure(go.Bar(x=x, y=y, marker_color=colors))
    fig.update_layout(
        title="Niveau d'alerte process", yaxis_title="Alert Level",
        xaxis_title="Heure simulation (h)",
        height=160, margin=dict(l=40, r=20, t=40, b=30),
        plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
        font=dict(color="#fafafa"),
        yaxis=dict(tickvals=[0, 1, 2, 3], ticktext=["OK", "Warn", "Critical", "Quarantine"]),
    )
    return fig


# ---------------------------------------------------------------------------
# Top status bar
# ---------------------------------------------------------------------------

def render_top_bar(status: Dict, sim_hour: float):
    p = status.get("process", {})
    f = status.get("fleet", {})
    e = status.get("economics", {})
    alert = p.get("alert_level", 0)
    san   = p.get("sanitary_alert_level", 0)
    color = alert_color(alert)

    st.markdown(
        f"<div style='background:{color}22;border-left:4px solid {color};"
        f"padding:12px 20px;border-radius:6px;margin-bottom:12px'>"
        f"<b style='color:{color};font-size:18px'>VIRIBIOTECH — Bioréacteur DEMO</b>&nbsp;&nbsp;"
        f"<span style='color:{color}'>{alert_label(alert)}</span>"
        f"&nbsp;&nbsp;|&nbsp;&nbsp;Heure sim : <b>{sim_hour:.1f}h</b>"
        f"&nbsp;&nbsp;|&nbsp;&nbsp;San. alert : <span style='color:{alert_color(san)}'>{alert_label(san)}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
    def metric(col, label, val, fmt=".2f", unit=""):
        col.metric(label, f"{val:{fmt}}{unit}" if val is not None else "—")

    metric(c1, "🌡️ Temp. (°C)",   p.get("temperature"),    ".1f")
    metric(c2, "⚗️ pH",            p.get("ph"),             ".2f")
    metric(c3, "📊 AGV/Alk",       p.get("vfa_alkalinity_ratio"), ".3f")
    metric(c4, "🔬 H₂ (ppm)",      p.get("h2_ppm"),         ".0f")
    metric(c5, "⚡ CH₄ (L/h)",     p.get("ch4_production_rate"), ".0f")
    metric(c6, "🧬 NH₃ lib (mg/L)",p.get("nh3_free_mg_l"),  ".0f")
    metric(c7, "💶 Marge (€/h)",   e.get("margin_eur_h"),   ".4f")


# ---------------------------------------------------------------------------
# Tab 1 — Process temps réel
# ---------------------------------------------------------------------------

def tab_process(readings: List[Dict], alerts: List[Dict]):
    if not readings:
        st.warning("En attente de données (API non connectée ou buffer vide)...")
        return

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(time_series_chart(
            readings, ["vfa_alkalinity_ratio"],
            "AGV / Alcalinité (indicateur clé)", "ratio",
            h_lines=[
                {"y": 0.25, "color": "#f39c12", "label": "Warning 0.25"},
                {"y": 0.35, "color": "#e74c3c", "label": "Critical 0.35"},
            ],
            colors=["#e67e22"],
        ), width='stretch')

        st.plotly_chart(time_series_chart(
            readings, ["h2_ppm"],
            "H₂ (précurseur précoce, signal ~2h avant VFA)", "ppm",
            h_lines=[
                {"y": 100, "color": "#f39c12", "label": "Early warning 100ppm"},
                {"y": 200, "color": "#e74c3c", "label": "Alarm 200ppm"},
            ],
            colors=["#9b59b6"],
        ), width='stretch')

    with c2:
        st.plotly_chart(time_series_chart(
            readings, ["ph"],
            "pH réacteur", "pH",
            h_lines=[
                {"y": 6.8, "color": "#f39c12", "label": "pH min 6.8"},
                {"y": 6.5, "color": "#e74c3c", "label": "Critical 6.5"},
            ],
            colors=["#3498db"],
        ), width='stretch')

        st.plotly_chart(time_series_chart(
            readings, ["temperature"],
            "Température (°C) — seuil hygiénisation 52°C", "°C",
            h_lines=[
                {"y": 52, "color": "#e74c3c", "label": "Seuil SPA 52°C"},
                {"y": 50, "color": "#8e44ad", "label": "Crit. SPA 50°C"},
            ],
            colors=["#e74c3c"],
        ), width='stretch')

    st.plotly_chart(time_series_chart(
        readings, ["ch4_production_rate"],
        "Production CH₄ (L/h)", "L/h",
        colors=["#2ecc71"],
    ), width='stretch')

    st.plotly_chart(alert_bar_chart(readings), width='stretch')

    if alerts:
        st.subheader("📋 Journal des alertes")
        alert_data = [
            {
                "Heure sim.": f"{a.get('sim_hour', 0):.1f}h",
                "Process":    alert_label(a.get("alert_level", 0)),
                "Sanitaire":  alert_label(a.get("sanitary_alert_level", 0)),
                "Source":     a.get("source", ""),
                "Raison":     a.get("reason", "")[:80],
            }
            for a in reversed(alerts[-20:])
        ]
        st.dataframe(alert_data, width='stretch')


# ---------------------------------------------------------------------------
# Tab 2 — Prédiction IA
# ---------------------------------------------------------------------------

def tab_prediction(readings: List[Dict], prediction: Optional[Dict], status: Dict):
    if not prediction:
        st.info("Prédictions disponibles après 120 échantillons en buffer (1h de simulation)...")
        if readings:
            st.write(f"Buffer actuel : {len(readings)} / 120 échantillons")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("CH₄ prédit t+1h", f"{prediction.get('ch4_target_1h', 0):.0f} L/h")
    c2.metric("CH₄ prédit t+24h", f"{prediction.get('ch4_target_24h', 0):.0f} L/h")
    c3.metric("Risque chute production", f"{prediction.get('production_drop_risk', 0):.1%}")

    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    acid = prediction.get("acidification_probability", 0)
    nh3  = prediction.get("ammonia_inhibition_probability", 0)
    cons = prediction.get("consortium_drift_probability", 0)

    def risk_bar(label, value, threshold_warn=0.3, threshold_crit=0.6):
        color = "#e74c3c" if value > threshold_crit else ("#f39c12" if value > threshold_warn else "#2ecc71")
        pct = value * 100
        st.markdown(
            f"**{label}** : {value:.1%}<br>"
            f"<div style='background:#2c2c2c;border-radius:4px;height:12px'>"
            f"<div style='background:{color};width:{pct:.0f}%;height:12px;border-radius:4px'></div></div>",
            unsafe_allow_html=True,
        )
        st.write("")

    with c1:
        st.subheader("Stabilité biologique")
        risk_bar("Probabilité acidification", acid)
        risk_bar("Inhibition NH₃", nh3)
        risk_bar("Dérive consortium", cons)

    with c2:
        st.subheader("Hygiénisation")
        san = prediction.get("sanitary_nonconformity_risk", 0)
        spa = prediction.get("spa_nonconformity_risk", 0)
        risk_bar("Risque non-conformité sanitaire", san)
        risk_bar("Risque non-conformité SPA", spa, 0.2, 0.5)
        st.metric("Charge virale résiduelle", f"{prediction.get('residual_viral_load', 0):.2f} log")

    with c3:
        st.subheader("Top features (RF)")
        feats = prediction.get("top_features", [])
        if feats:
            for f in feats:
                name = f.get("feature", "")
                imp  = f.get("importance", 0)
                st.markdown(
                    f"`{name}` → {imp:.1%}<br>"
                    f"<div style='background:#2c2c2c;border-radius:4px;height:8px'>"
                    f"<div style='background:#3498db;width:{imp*100:.0f}%;height:8px;border-radius:4px'></div></div>",
                    unsafe_allow_html=True,
                )
                st.write("")
        alert = prediction.get("alert_level", 0)
        st.markdown(f"**Alerte prédite** : {alert_label(alert)}")

    if readings:
        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(time_series_chart(
                readings, ["acidification_probability"],
                "Probabilité d'acidification (RF)", "probabilité",
                h_lines=[{"y": 0.3, "color": "#f39c12"}, {"y": 0.6, "color": "#e74c3c"}],
                colors=["#e74c3c"],
            ), width='stretch')
        with c2:
            st.plotly_chart(time_series_chart(
                readings, ["salmonella_log_reduction", "ecoli_log_reduction"],
                "Log réductions pathogènes", "log UFC",
                h_lines=[{"y": 4, "color": "#2ecc71", "label": "Cible 4-log"}],
                colors=["#e74c3c", "#e67e22"],
            ), width='stretch')


# ---------------------------------------------------------------------------
# Tab 3 — Fleet KPIs
# ---------------------------------------------------------------------------

def tab_fleet(fleet: Optional[Dict], readings: List[Dict]):
    if not fleet:
        st.warning("Fleet data unavailable")
        return

    cur = fleet.get("current", {})
    bench = fleet.get("fleet_benchmark", {})

    # Gauges
    c1, c2, c3, c4 = st.columns(4)
    for col, name, desc in [
        (c1, "SRI", "Stability Risk Index — 0=stable, 1=crise"),
        (c2, "EYI", "Energy Yield Index — 0=nul, 1=max théorique"),
        (c3, "SCP", "Sanitary Compliance — 0=non-conforme, 1=conforme"),
        (c4, "FRI", "Feedstock Robustness — 0=fragile, 1=robuste"),
    ]:
        val = cur.get(name) or 0
        col.plotly_chart(gauge_chart(name, val), width='stretch')
        col.caption(desc)

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("📊 Benchmark flotte (mock)")
        b_data = {
            "Indicateur": ["SRI p95", "SCP moyen", "EYI moyen", "Rang / flotte"],
            "Ce site": [
                f"{cur.get('SRI', 0):.3f}",
                f"{cur.get('SCP', 0):.3f}",
                f"{cur.get('EYI', 0):.3f}",
                f"{bench.get('benchmarking_rank', '?')} / {bench.get('total_reactors', '?')}",
            ],
            "Flotte": [
                f"{bench.get('fleet_sri_p95', 0):.3f}",
                f"{bench.get('fleet_scp_mean', 0):.3f}",
                f"{bench.get('fleet_eyi_mean', 0):.3f}",
                "—",
            ],
        }
        st.dataframe(b_data, width='stretch')

    with c2:
        if readings:
            st.plotly_chart(time_series_chart(
                readings, ["SRI", "SCP"],
                "SRI & SCP dans le temps", "valeur",
                h_lines=[
                    {"y": 0.4, "color": "#e74c3c", "label": "SRI seuil"},
                    {"y": 0.9, "color": "#2ecc71", "label": "SCP cible"},
                ],
                colors=["#e74c3c", "#2ecc71"],
            ), width='stretch')

    if readings:
        st.plotly_chart(time_series_chart(
            readings, ["EYI", "FRI"],
            "EYI & FRI dans le temps", "valeur",
            colors=["#3498db", "#9b59b6"],
        ), width='stretch')


# ---------------------------------------------------------------------------
# Tab 4 — Conformité SPA
# ---------------------------------------------------------------------------

def tab_compliance(comp: Optional[Dict], readings: List[Dict]):
    if not comp:
        st.warning("Compliance data unavailable")
        return

    temp_ok = comp.get("current_temp_compliant", False)
    spa_risk = comp.get("spa_nonconformity_risk") or 0
    san_risk = comp.get("sanitary_nonconformity_risk") or 0

    # Header status
    overall_ok = temp_ok and spa_risk < 0.3 and san_risk < 0.3
    color = "#2ecc71" if overall_ok else "#e74c3c"
    label = "CONFORME CE 1069/2009" if overall_ok else "NON-CONFORME — ACTION REQUISE"
    st.markdown(
        f"<div style='background:{color}22;border:2px solid {color};padding:16px;"
        f"border-radius:8px;text-align:center'>"
        f"<h3 style='color:{color};margin:0'>{label}</h3></div>",
        unsafe_allow_html=True,
    )
    st.write("")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("🌡️ Hygiénisation thermique")
        temp = comp.get("temperature_c") or 0
        thr  = comp.get("hygienization_threshold_c", 52)
        t_color = "#2ecc71" if temp >= thr else "#e74c3c"
        st.markdown(
            f"<div style='background:{t_color}22;padding:12px;border-radius:6px'>"
            f"<b>Température actuelle :</b> <span style='color:{t_color};font-size:20px'>{temp:.1f}°C</span><br>"
            f"<b>Seuil SPA :</b> {thr}°C<br>"
            f"<b>Statut :</b> {'✅ Conforme' if temp >= thr else '❌ Non-conforme'}</div>",
            unsafe_allow_html=True,
        )

    with c2:
        st.subheader("🦠 Abattements pathogènes")
        metrics_list = [
            ("Salmonella", comp.get("salmonella_log_reduction"), 4.0),
            ("E. coli",    comp.get("ecoli_log_reduction"),      3.0),
            ("Viral (résiduel)", comp.get("residual_viral_load_log"), None),
        ]
        for name, val, target in metrics_list:
            if val is None:
                continue
            if target:
                ok    = val >= target
                color = "#2ecc71" if ok else "#e74c3c"
                st.markdown(
                    f"**{name}** : <span style='color:{color}'>{val:.1f} log</span> "
                    f"{'✅' if ok else '❌'} (cible ≥{target})",
                    unsafe_allow_html=True,
                )
            else:
                color = "#2ecc71" if val < 1 else "#e74c3c"
                st.markdown(
                    f"**{name}** : <span style='color:{color}'>{val:.2f} log</span> "
                    f"{'✅' if val < 1 else '⚠️'}",
                    unsafe_allow_html=True,
                )

    with c3:
        st.subheader("🌿 Digestat")
        hel    = comp.get("helminth_survival_risk") or 0
        status = comp.get("digestate_status", "—")
        trace  = comp.get("traceability_score", 0)
        color_h = "#2ecc71" if hel < 0.1 else ("#f39c12" if hel < 0.4 else "#e74c3c")
        color_d = "#2ecc71" if status == "by_product" else "#e74c3c"
        st.markdown(
            f"**Helminthes (survie) :** <span style='color:{color_h}'>{hel:.2f}</span> "
            f"({'✅ inactivé' if hel < 0.1 else '⚠️ actif'})<br>"
            f"**Statut digestat :** <span style='color:{color_d}'>{status}</span><br>"
            f"**Traçabilité :** {trace:.0%}",
            unsafe_allow_html=True,
        )

    if readings:
        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(time_series_chart(
                readings, ["sanitary_nonconformity_risk", "spa_nonconformity_risk"],
                "Risques sanitaires / SPA", "score 0-1",
                h_lines=[{"y": 0.3, "color": "#e74c3c", "label": "Seuil 0.3"}],
                colors=["#e74c3c", "#8e44ad"],
            ), width='stretch')
        with c2:
            st.plotly_chart(time_series_chart(
                readings, ["helminth_survival_risk"],
                "Risque survie helminthes", "score 0-1",
                h_lines=[{"y": 0.1, "color": "#2ecc71", "label": "Cible < 0.1"}],
                colors=["#e67e22"],
            ), width='stretch')


# ---------------------------------------------------------------------------
# Tab 5 — Rapport IA (Bedrock)
# ---------------------------------------------------------------------------

def tab_report():
    st.subheader("📄 Rapport biosécurité automatique — AWS Bedrock")
    st.caption("Rapport couvrant les 5 couches : Process · Hygiénisation · Fleet · Réglementaire · Recommandations")

    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("🔄 Générer rapport", width='stretch'):
            trigger_report()
            st.info("Génération en cours... (~10s)")
    with col2:
        report = fetch_report()
        if report:
            st.caption(f"Généré le {report.get('generated_at', '—')}")
            st.markdown(
                f"<div style='background:#1c1c2e;padding:20px;border-radius:8px;"
                f"border-left:4px solid #3498db;white-space:pre-wrap;font-family:monospace;font-size:13px'>"
                f"{report.get('report', '').replace('<', '&lt;')}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.info("Aucun rapport disponible. Cliquez sur 'Générer rapport'.")


# ---------------------------------------------------------------------------
# Fragments temps réel (définis au niveau MODULE — obligatoire pour st.fragment)
# Chaque fragment se rafraîchit indépendamment sans recharger la page entière.
# ---------------------------------------------------------------------------

@st.fragment(run_every=REFRESH_S)
def fragment_process():
    status   = fetch_status()
    readings = fetch_metrics(120)
    alerts   = fetch_alerts()
    if not status:
        st.warning("API déconnectée")
        return
    sim_hour = status.get("sim_hour", 0)
    render_top_bar(status, sim_hour)
    ctrl = status.get("controller", {})
    if ctrl.get("alert_level", 0) > 0:
        color = alert_color(ctrl["alert_level"])
        st.markdown(
            f"<div style='background:{color}22;border-left:4px solid {color};"
            f"padding:8px 16px;border-radius:4px;margin-bottom:8px'>"
            f"<b>Action IA [{ctrl.get('source','')}]</b> : {ctrl.get('reason', '')} "
            f"| feed_adjust={ctrl.get('feed_flow_adjust', '—')} "
            f"| hygienization={ctrl.get('hygienization_trigger', False)}</div>",
            unsafe_allow_html=True,
        )
    tab_process(readings, alerts)
    st.caption(f"Sim: {sim_hour:.1f}h — {len(readings)} pts — refresh {REFRESH_S}s")


@st.fragment(run_every=REFRESH_S)
def fragment_prediction():
    status   = fetch_status() or {}
    readings = fetch_metrics(120)
    pred     = fetch_prediction()
    tab_prediction(readings, pred, status)


@st.fragment(run_every=REFRESH_S)
def fragment_fleet():
    fleet    = fetch_fleet()
    readings = fetch_metrics(60)
    tab_fleet(fleet, readings)


@st.fragment(run_every=REFRESH_S)
def fragment_compliance():
    comp     = fetch_compliance()
    readings = fetch_metrics(60)
    tab_compliance(comp, readings)


# ---------------------------------------------------------------------------
# Main app — structure statique rendue une seule fois
# ---------------------------------------------------------------------------

def main():
    st.markdown("""
    <style>
    .stApp { background-color: #0e1117; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 20px; border-radius: 6px;
        background-color: #1c1c2e; color: #ccc;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2c3e50 !important; color: white !important;
    }
    div[data-testid="metric-container"] {
        background-color: #1c1c2e; padding: 10px; border-radius: 8px;
    }
    </style>
    """, unsafe_allow_html=True)

    if not fetch_status():
        st.error("API non connectee — demarrez : `python -m uvicorn api.main:app --port 8000`")
        st.stop()

    tabs = st.tabs(["Process", "Prediction IA", "Fleet KPIs", "Conformite SPA", "Rapport"])

    with tabs[0]: fragment_process()
    with tabs[1]: fragment_prediction()
    with tabs[2]: fragment_fleet()
    with tabs[3]: fragment_compliance()
    with tabs[4]: tab_report()   # rapport = pas de refresh auto


if __name__ == "__main__":
    main()
