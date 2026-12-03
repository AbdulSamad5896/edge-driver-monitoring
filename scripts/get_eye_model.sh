#!/usr/bin/env bash
# Download the eye-state model onto the Pi (update 0.7.8, fixed).
#
#   bash scripts/get_eye_model.sh
#
# The model: open-closed-eye-0001 from Intel's Open Model Zoo (Apache 2.0 licence), trained
# on the MRL Eye Dataset (84,898 infrared eye pictures). Exactly 46164 bytes (Intel's
# model.yml). It is kept at models/open_closed_eye.onnx; driver_monitor finds it there.
#
# The first version used a wrong file name (open-closed-eye.onnx, with hyphens - the real
# one has underscores) and kept whatever came back: a 1061-byte error page. Now a download
# is kept ONLY if it has the exact size AND OpenCV can load and run it.
set -euo pipefail                      # stop at the first error; unset variables are errors

cd "$(dirname "$0")/.."                # the project folder, wherever you start this from
source .venv/bin/activate              # the project's own Python
mkdir -p models
target="models/open_closed_eye.onnx"
size_wanted=46164
rm -f "$target" "$target.part"         # never keep an old, possibly broken file

base1="https://storage.openvinotoolkit.org/repositories/open_model_zoo/public"
base2="https://download.01.org/opencv/openvino_training_extensions/models"
addresses=(
    "$base1/2022.1/open-closed-eye-0001/open_closed_eye.onnx"
    "$base2/open_closed_eye/open_closed_eye.onnx"
)

for url in "${addresses[@]}"; do
    echo "Trying $url"
    # -f: fail on an error page, -L: follow moves, -sS: quiet but show errors
    if ! curl -fLsS --max-time 60 -o "$target.part" "$url"; then
        continue
    fi
    size=$(stat -c %s "$target.part")
    if [ "$size" -ne "$size_wanted" ]; then
        echo "  not the model: $size bytes, expected $size_wanted - skipped"
        rm -f "$target.part"
        continue
    fi
    if python -m dms.eye_state --check --model "$target.part"; then
        mv "$target.part" "$target"
        echo "Kept: $target ($size bytes)"
        exit 0
    fi
    rm -f "$target.part"
done
echo "No address gave the model. Send me the output - the monitor runs fine without it."
exit 1
