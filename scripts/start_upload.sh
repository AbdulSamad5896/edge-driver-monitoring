#!/usr/bin/env bash
# Start the portal upload in the background (update 0.9.2), and the live link for the
# app's driving mode (update 0.9.6).
#
#   ./scripts/start_upload.sh            # keeps sending finished drives to the portal
#   tail -f logs/upload.txt              # watch it (Ctrl+C stops watching, not the job)
#   tail -f logs/live.txt                # the live link: "drive ... running" / "no drive"
#   pkill -f dms.portal_upload           # stop the upload
#   pkill -f dms.portal_live             # stop the live link
#
# Safe to stop or to lose power at any moment: it continues where it stopped.
# Step 5 (reliability) will start it automatically with the Pi.
set -euo pipefail

cd "$(dirname "$0")/.."               # the project folder, wherever you start this from
source .venv/bin/activate             # the project's own Python
mkdir -p logs

if [ ! -f data/portal/link.json ]; then
    echo "Not linked yet - first run: python -m dms.portal_upload --link"
    exit 1
fi
# 0.9.6: the live link (reads the running drive's numbers, never the picture)
if pgrep -f "dms.portal_live" > /dev/null; then
    echo "The live link is already running - the log: logs/live.txt"
else
    nohup nice -n 19 python -u -m dms.portal_live >> logs/live.txt 2>&1 &
    echo "Started the live link (process $!) - the log: logs/live.txt"
fi

if pgrep -f "dms.portal_upload --run" > /dev/null; then
    echo "The upload is already running - the log: logs/upload.txt"
    exit 0
fi

# nice -n 19 = lowest CPU priority; ionice -c 3 = use the disk only when nobody else does
nohup ionice -c 3 nice -n 19 python -u -m dms.portal_upload --run >> logs/upload.txt 2>&1 &
echo "Started the upload (process $!) - the log: logs/upload.txt"
