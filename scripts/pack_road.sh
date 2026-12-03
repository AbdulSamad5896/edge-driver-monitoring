#!/usr/bin/env bash
# Pack drives WITH their road video, for testing the road events on the Mac (update 0.9.7).
#
#   ./scripts/pack_road.sh road35 drive35 drive36
#
# makes ~/road35.tar with, for each drive: logs/driveN.txt, recordings/driveN_road/ (the
# video: 1-minute .mkv files, frames.csv, segments.csv), driveN_road.csv,
# driveN_road_objects.csv, driveN_signals.csv (the speed), driveN_events.jsonl and
# driveN_health.csv - plus config/ (road_calibration.json is in it).
# Not compressed (.tar, not .tar.gz): video is already compressed, gzip would only cost time.
# About 1 GB per hour of driving. Then on the Mac:  scp dmspi:road35.tar ~/Downloads/
set -euo pipefail
cd "$(dirname "$0")/.."  # the project folder, wherever the script is started from

if [ "$#" -lt 2 ]; then
    echo "usage: $0 NAME DRIVE [DRIVE ...]   e.g. $0 road35 drive35 drive36" >&2
    exit 1
fi
name="$1"
shift

items=(config)
found=0
for drive in "$@"; do
    for path in "logs/$drive.txt" "recordings/${drive}_road" \
        "recordings/${drive}_road.csv" "recordings/${drive}_road_objects.csv" \
        "recordings/${drive}_signals.csv" "recordings/${drive}_events.jsonl" \
        "recordings/${drive}_health.csv"; do
        if [ -e "$path" ]; then
            items+=("$path")
        fi
    done
    if [ -d "recordings/${drive}_road" ]; then
        found=1
    else
        echo "no road video for $drive (recordings/${drive}_road)" >&2
    fi
done
if [ "$found" -eq 0 ]; then
    echo "no road video for: $*" >&2
    exit 1
fi
tar -cf "$HOME/$name.tar" "${items[@]}"
echo "Packed: $HOME/$name.tar ($(du -h "$HOME/$name.tar" | cut -f1))"
echo "Next, on the Mac: scp dmspi:$name.tar ~/Downloads/"
