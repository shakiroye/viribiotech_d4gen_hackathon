#!/usr/bin/env bash
# ============================================================
# VIRIBIOTECH -- Script de démarrage démo jury
# Usage : bash start_demo.sh
# ============================================================

set -e
cd "$(dirname "$0")"

GRN='\033[0;32m'; YEL='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'

echo -e "${GRN}============================================================${NC}"
echo -e "${GRN}  VIRIBIOTECH -- Démarrage de la démo${NC}"
echo -e "${GRN}============================================================${NC}"

# --- Credentials AWS — lire depuis .env (non versionné) ---
if [ -f .env ]; then
    source .env
else
    echo -e "${RED}  .env manquant — créer le fichier avec les credentials AWS${NC}"
    exit 1
fi

# Substrat : fientes_volaille = le plus dramatique pour la démo
export SUBSTRATE="fientes_volaille"

# --- Tuer les anciens processus ---
echo -e "${YEL}[1/3] Nettoyage...${NC}"
pkill -f "uvicorn api.main" 2>/dev/null || true
pkill -f "streamlit run"    2>/dev/null || true
sleep 3

mkdir -p logs

# --- API FastAPI ---
echo -e "${YEL}[2/3] Démarrage API FastAPI (port 8000)...${NC}"
SUBSTRATE=fientes_volaille nohup python -m uvicorn api.main:app \
    --host 0.0.0.0 --port 8000 --log-level warning > logs/api.log 2>&1 &
API_PID=$!
sleep 7

if curl -sf http://localhost:8000/ > /dev/null; then
    SUBSTRATE_ACTIF=$(curl -sf http://localhost:8000/status | python -c "import json,sys; print(json.load(sys.stdin)['asset']['substrate_type'])")
    echo -e "${GRN}  API OK (PID $API_PID) — substrat: $SUBSTRATE_ACTIF${NC}"
else
    echo -e "${RED}  API FAILED — voir logs/api.log${NC}"
    exit 1
fi

# --- Dashboard Streamlit ---
echo -e "${YEL}[3/3] Démarrage Dashboard Streamlit (port 8501)...${NC}"
nohup streamlit run dashboard/app.py \
    --server.port 8501 --server.headless true \
    --client.toolbarMode=minimal > logs/dashboard.log 2>&1 &
DASH_PID=$!
sleep 5
echo -e "${GRN}  Dashboard OK (PID $DASH_PID)${NC}"

# --- Positionner sur h2_warning pour commencer la démo ---
echo -e "${YEL}Positionnement sur H2 precursor (h8)...${NC}"
sleep 2
curl -sf -X POST "http://localhost:8000/demo/jump?scenario=h2_warning" > /dev/null

echo ""
echo -e "${GRN}============================================================${NC}"
echo -e "${GRN}  DEMO PRETE — fientes_volaille${NC}"
echo -e "${GRN}============================================================${NC}"
echo ""
echo -e "  Dashboard : ${YEL}http://localhost:8501${NC}"
echo -e "  API docs  : ${YEL}http://localhost:8000/docs${NC}"
echo ""
echo -e "${YEL}Scénarios (jump rapide) :${NC}"
echo "  curl -X POST http://localhost:8000/demo/jump?scenario=stable"
echo "  curl -X POST http://localhost:8000/demo/jump?scenario=h2_warning"
echo "  curl -X POST http://localhost:8000/demo/jump?scenario=acidification"
echo "  curl -X POST http://localhost:8000/demo/jump?scenario=temp_drift"
echo "  curl -X POST http://localhost:8000/demo/jump?scenario=nh3_spike"
echo ""
echo -e "${YEL}Demo CLI (terminal 2) :${NC}"
echo "  python demo.py --scenario acidification --autonomous --live"
echo "  python demo.py --scenario temp_drift"
echo "  python demo.py --scenario all"
echo ""
echo -e "${GRN}Logs : tail -f logs/api.log | tail -f logs/dashboard.log${NC}"
