#!/usr/bin/env bash
# Start a recorded drive in the background (update 0.7.6).
#
#   ./scripts/start_drive.sh drive7            # 30 minutes, as in every drive so far
#   ./scripts/start_drive.sh drive8 600        # 10 minutes
#   ./scripts/start_drive.sh test 20 --simulated --vehicle none   # a desk test
#
# Why a script: drive 7 was lost because a long command, copied out of a PDF, came apart.
# A short command cannot come apart - and the options are written down once, here.
set -euo pipefail                     # stop at the first error; unset variables are errors

name="${1:?give the drive a name, e.g. ./scripts/start_drive.sh drive7}"
seconds="${2:-1800}"                  # the second word, or 1800 (30 minutes)
shift $(( $# >= 2 ? 2 : 1 ))          # what is left are extra options for driver_monitor

cd "$(dirname "$0")/.."               # the project folder, wherever you start this from
source .venv/bin/activate             # the project's own Python
mkdir -p logs recordings

# Update 0.7.11: a name is used once. drive19 was started twice: the second run replaced
# the log and the CSV, but its pictures went into the SAME folders as the first run's -
# two drives mixed. Desk tests (name "test") may be repeated.
if [ "$name" != "test" ] && { [ -e "logs/$name.txt" ] || [ -e "recordings/${name}_signals.csv" ]; }; then
    echo "The name $name is already used (logs/$name.txt) - choose a new one, e.g. the next number"
    exit 1
fi

if pgrep -f "dms.driver_monitor" > /dev/null; then
    echo "A driver_monitor is already running - stop it first: pkill -f dms.driver_monitor"
    exit 1
fi

nohup python -u -m dms.driver_monitor --vehicle obd-usb --audio auto --object-every 2 \
    --seconds "$seconds" --preview --prefix "recordings/$name" "$@" \
    > "logs/$name.txt" 2>&1 &
echo "Started $name (process $!) for $seconds s - the log: logs/$name.txt"
sleep 10                              # let it open the camera, the models and the OBD
if ! kill -0 $! 2> /dev/null; then    # still alive? (kill -0 only asks, it sends nothing)
    echo "It STOPPED already - the end of its log:"
    tail -15 "logs/$name.txt"
    exit 1
fi
grep -E "Belt checker|Eye|Saving|Speed source|Road camera|spare time|model off|CPU cores|Watching" \
    "logs/$name.txt" || true          # 0.9.9 part 2: also the road model's line
echo "Running. Stop early: pkill -f dms.driver_monitor (every file is still written)"
