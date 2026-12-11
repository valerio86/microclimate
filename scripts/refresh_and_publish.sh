#!/bin/bash
# Daily job: refresh data/dashboard.html, then publish it to GitHub Pages.
# Installed via com.microclimate.refresh.plist.
set -euo pipefail
cd "$(dirname "$0")/.."

# Woken from sleep, Wi-Fi/DNS can take a few seconds to come up even with
# caffeinate holding the machine awake. Wait rather than let the first
# request fail the whole run.
for _ in $(seq 1 15); do
    curl -s -o /dev/null --max-time 3 https://rt.ambientweather.net && break
    sleep 2
done

.venv/bin/microclimate refresh --quiet
scripts/publish_pages.sh
