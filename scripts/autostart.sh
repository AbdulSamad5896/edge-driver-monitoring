#!/usr/bin/env bash
# Step 5: switch the car mode on or off.
#
#   ./scripts/autostart.sh on       a drive starts when the Pi powers on, and the Pi shuts
#                                   down safely when the car's power goes (asks for sudo)
#   ./scripts/autostart.sh off      back to starting drives by hand (start_drive.sh)
#   ./scripts/autostart.sh status   what is on, and the power watch's last lines
set -euo pipefail

cd "$(dirname "$0")/.."
project="$(pwd)"
user_units="$HOME/.config/systemd/user"
what="${1:-status}"

case "$what" in
  on)
    if [ ! -e /dev/i2c-1 ]; then
        echo "I2C is off - switching it on (needed to read the UPS HAT)..."
        sudo raspi-config nonint do_i2c 0
    fi
    .venv/bin/python -m dms.ups_watch --once || {
        echo "STOPPED: the UPS HAT does not answer - nothing was switched on"; exit 1; }
    chmod +x scripts/auto_drive.sh
    mkdir -p "$user_units"
    cp scripts/systemd/dms-drive.service "$user_units/"
    systemctl --user daemon-reload
    systemctl --user enable dms-drive.service
    sudo loginctl enable-linger "$USER"       # user services start at boot, no login needed
    sed "s#PROJECT#$project#g" scripts/systemd/dms-ups.service \
        | sudo tee /etc/systemd/system/dms-ups.service > /dev/null
    sudo systemctl daemon-reload
    sudo systemctl enable --now dms-ups.service
    echo "ON: the next power-on starts a drive; the power watch is running now."
    ;;
  off)
    systemctl --user disable --now dms-drive.service 2> /dev/null || true
    sudo systemctl disable --now dms-ups.service 2> /dev/null || true
    echo "OFF: drives start by hand again (./scripts/start_drive.sh); no power watch."
    ;;
  status)
    drive=$(systemctl --user is-enabled dms-drive.service 2> /dev/null) || true
    drive_now=$(systemctl --user is-active dms-drive.service 2> /dev/null) || true
    ups=$(systemctl is-enabled dms-ups.service 2> /dev/null) || true
    ups_now=$(systemctl is-active dms-ups.service 2> /dev/null) || true
    [ "$drive" = not-found ] && drive=off; [ "$ups" = not-found ] && ups=off
    echo "drive at power-on : ${drive:-off}  (now: ${drive_now:-inactive})"
    echo "power watch       : ${ups:-off}  (now: ${ups_now:-inactive})"
    echo "the power watch's last lines (logs/ups_watch.txt):"
    tail -5 logs/ups_watch.txt 2> /dev/null || echo "  (none yet)"
    ;;
  *)
    echo "use: ./scripts/autostart.sh on | off | status"; exit 2 ;;
esac
