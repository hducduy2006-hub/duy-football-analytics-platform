#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${APP_DIR}"

PORT_NUM="${PORT:-${WEBSITES_PORT:-8000}}"

mkdir -p "${APP_DIR}/player_photos/avatars_webp" \
         "${APP_DIR}/sample_data/pro_analytics" \
         "${APP_DIR}/static/avatars"

# Persist downloaded Hugging Face datasets across Azure deployments (/home/data survives Oryx deploys)
# so cold starts never re-download 200+ MB or stall the single B1 vCPU.
if [ -d "/home/data" ] && [ -w "/home/data" ]; then
    PERSIST_DIR="/home/data/nckh_cloud_cache"
    export NCKH_PERSIST_CACHE_DIR="${PERSIST_DIR}"
    mkdir -p "${PERSIST_DIR}/events" "${PERSIST_DIR}/lineups" "${PERSIST_DIR}/parquets"
    if [ ! -e "${APP_DIR}/sample_data/events" ]; then
        ln -sfn "${PERSIST_DIR}/events" "${APP_DIR}/sample_data/events"
    fi
    if [ ! -e "${APP_DIR}/sample_data/lineups" ]; then
        ln -sfn "${PERSIST_DIR}/lineups" "${APP_DIR}/sample_data/lineups"
    fi
fi

# Note:
# - Live scores, standings, Elo & injuries are synced 24/7 by GitHub Actions
#   (.github/workflows/auto_sync_football_data.yml) and on-demand in Streamlit cache,
#   avoiding background CPU spikes on Azure Basic B1 (1 vCPU).
# - Internal REST API (:8502) is lazy-started by pro_features.py only when the API tab is opened.

# Launch Streamlit UI on Azure App Service port (default 8000)
exec python -m streamlit run "${APP_DIR}/app.py" \
    --server.port="${PORT_NUM}" \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false \
    --server.enableStaticServing=true \
    --server.fileWatcherType=none \
    --browser.gatherUsageStats=false
