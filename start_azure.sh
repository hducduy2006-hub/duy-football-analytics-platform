#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${APP_DIR}"

PORT_NUM="${PORT:-${WEBSITES_PORT:-8000}}"

mkdir -p "${APP_DIR}/player_photos/avatars_webp" "${APP_DIR}/sample_data/pro_analytics"

# Start internal REST API v4.0 microservice on port 8502 in background (non-fatal)
python "${APP_DIR}/api_server.py" >/dev/null 2>&1 &

# Keep ESPN scores, 13-league standings, Elo & live injuries fresh every 4h on Always-On Azure
(
  sleep 120
  while true; do
    python "${APP_DIR}/sync_live_cloud_data.py" >/dev/null 2>&1 || true
    sleep 14400
  done
) &

# Launch Streamlit UI on Azure App Service port (default 8000)
exec python -m streamlit run "${APP_DIR}/app.py" \
    --server.port="${PORT_NUM}" \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false \
    --server.fileWatcherType=none \
    --browser.gatherUsageStats=false
