#!/usr/bin/env bash
# Step 5: the drive that starts by itself when the Pi powers on (dms-drive.service).
#
# It does what ./scripts/start_drive.sh does, with three differences:
#   * the name is chosen for you: the next free driveN (drive46, drive47 ...)
#   * it runs in the foreground (systemd watches it) until the Pi shuts down: 12 h at most
#   * it waits up to 60 s for the cameras and the Hailo chip after the boot
# Stop it by hand: systemctl --user stop dms-drive   (every file is still written)
set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p logs recordings

# a python running "-m dms.driver_monitor" (not a grep, an editor or a tail of its log)
if pgrep -f '^[^ ]*python[^ ]*( -[a-zA-Z]+)* -m dms[.]driver_monitor( |$)' > /dev/null; then
    echo "auto_drive: a driver_monitor is already running (started by hand) - nothing to do"
    exit 0
fi

# the next free drive number: one more than the highest drive in logs/ or recordings/
# ("|| true": no drive yet is not an error - set -e would stop the script)
last=$( (ls logs recordings 2> /dev/null || true) | grep -oE '^drive[0-9]+' \
       | grep -oE '[0-9]+' | sort -n | tail -1 || true)
name="drive$(( ${last:-0} + 1 ))"

# the boot may still be bringing up the devices: wait for the Hailo chip and 2 cameras
ready=no
for _ in $(seq 1 "${AUTO_DRIVE_WAIT_S:-60}"); do
    cameras=$(compgen -G "/dev/media*" | wc -l || true)   # 0 while none are up yet
    if [ -e /dev/hailo0 ] && [ "$cameras" -ge 2 ]; then ready=yes; break; fi
    sleep 1
done
if [ "$ready" = no ]; then   # start anyway: the log will say which device is missing
    echo "auto_drive: after ${AUTO_DRIVE_WAIT_S:-60} s the Hailo chip or a camera is missing"
fi

echo "auto_drive: starting $name - the log: logs/$name.txt"
exec python -u -m dms.driver_monitor --vehicle obd-usb --audio auto --object-every 2 \
    --seconds 43200 --preview --prefix "recordings/$name" > "logs/$name.txt" 2>&1
