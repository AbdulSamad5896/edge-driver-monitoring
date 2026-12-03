#!/usr/bin/env bash
# Pack drives + sessions + settings + models into one file for the Mac (update 0.7.9).
#
#   ./scripts/pack_send.sh send15 drive15 drive16
#   ./scripts/pack_send.sh send17 drive19 recordings/belt     (0.7.10: folders too)
#
# makes ~/send15.tar.gz with, for each drive named: logs/driveN.txt and every
# recordings/driveN_* (signals, events, pictures, eyes, chest, view) - plus config/,
# the belt checker, models/object_view.json and recordings/smoke/ when they exist.
# 0.9.7: WITHOUT the road video (recordings/driveN_road/seg_*.mkv) - see pack_road.sh.
# Then on the Mac:  scp dmspi:send15.tar.gz ~/Downloads/
set -euo pipefail
cd "$(dirname "$0")/.."  # the project folder, wherever the script is started from

if [ "$#" -lt 2 ]; then
    echo "usage: $0 NAME DRIVE [DRIVE ...]   e.g. $0 send15 drive15 drive16" >&2
    exit 1
fi
name="$1"
shift

items=(config)
for extra in models/belt_checker.npz models/object_view.json recordings/smoke; do
    if [ -e "$extra" ]; then items+=("$extra"); fi
done
found=0
for drive in "$@"; do
    if [ -e "$drive" ]; then  # update 0.7.10: a folder or file, e.g. recordings/belt
        items+=("$drive")
        found=1
        continue
    fi
    for path in "logs/$drive.txt" recordings/"$drive"_*; do
        if [ -e "$path" ]; then
            items+=("$path")
            found=1
        fi
    done
done
if [ "$found" -eq 0 ]; then
    echo "no files for: $* (look in logs/ and recordings/)" >&2
    exit 1
fi

# 0.9.7: the road video stays out (about 1 GB an hour) - scripts/pack_road.sh packs it
tar -czf "$HOME/$name.tar.gz" --exclude="*_road/seg_*.mkv" "${items[@]}"
echo "Packed: $HOME/$name.tar.gz ($(du -h "$HOME/$name.tar.gz" | cut -f1))"
echo "Next, on the Mac: scp dmspi:$name.tar.gz ~/Downloads/"
