#!/usr/bin/env bash
# Install the greeting voice on the Pi (update 0.9.0).
#
#   ./scripts/get_voice.sh
#
# Piper: a neural text-to-speech program that runs offline, faster than real time on a
# Pi 5 (pip package piper-tts; licence GPL-3.0 - fine for this project; check it before
# selling a product). The voice en_US-lessac-medium (~60 MB) goes to models/voices/.
# Without Piper the DMS uses espeak-ng (robotic), and without that it prints the greeting.
set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate
pip install piper-tts
mkdir -p models/voices
(cd models/voices && python -m piper.download_voices en_US-lessac-medium)  # into this folder
ls -l models/voices
python -m piper -m models/voices/en_US-lessac-medium.onnx -f /tmp/dms_voice_test.wav \
    -- "Good morning. This is your driver monitor."
paplay /tmp/dms_voice_test.wav || echo "(no speaker? the file is /tmp/dms_voice_test.wav)"
echo "Done. You should have heard: Good morning. This is your driver monitor."
