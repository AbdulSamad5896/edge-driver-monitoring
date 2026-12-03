#!/usr/bin/env bash
# Download the driver-ID face model onto the Pi (update 0.9.0).
#
#   ./scripts/get_face_id_model.sh
#
# arcface_mobilefacenet from the Hailo Model Zoo: a 112x112 face in, 512 numbers out
# (LFW verification accuracy 99.4 % in Hailo's table). Two files:
#   models/arcface_mobilefacenet.hef   - compiled for the Hailo-8, for YOUR HailoRT version
#   models/arcface_mobilefacenet.onnx  - the same network for the CPU: only used by
#                                        python -m dms.face_id --check (Hailo vs CPU)
# The .hef must come from the Model Zoo version that matches HailoRT, like scrfd_10g.hef.
# Override the guess with:  ZOO=v2.19.0 ./scripts/get_face_id_model.sh
set -euo pipefail                      # stop at the first error; unset variables are errors

cd "$(dirname "$0")/.."                # the project folder, wherever you start this from
source .venv/bin/activate              # the project's own Python
mkdir -p models

hailort=$(hailortcli --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 || true)
zoo="${ZOO:-}"
if [ -z "$zoo" ]; then
    case "$hailort" in
        4.22.*) zoo=v2.16.0 ;;
        4.23.*) zoo=v2.18.0 ;;
        4.24.*) zoo=v2.19.0 ;;
        *) echo "HailoRT '$hailort': which Model Zoo? Run again with ZOO=v2.xx.0"; exit 1 ;;
    esac
fi
echo "HailoRT $hailort -> Model Zoo $zoo"

s3="https://hailo-model-zoo.s3.eu-west-2.amazonaws.com"
hef="models/arcface_mobilefacenet.hef"
curl -fLsS --max-time 120 -o "$hef.part" "$s3/ModelZoo/Compiled/$zoo/hailo8/arcface_mobilefacenet.hef"
mv "$hef.part" "$hef"
hailortcli parse-hef "$hef" | head -12   # the input (112x112x3) and the output (512)

zip="models/arcface_mobilefacenet.zip"
curl -fLsS --max-time 120 -o "$zip" \
    "$s3/FaceRecognition/arcface/arcface_mobilefacenet/pretrained/2022-08-24/arcface_mobilefacenet.zip"
rm -rf models/arcface_tmp && mkdir models/arcface_tmp
python -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" \
    "$zip" models/arcface_tmp
onnx=$(find models/arcface_tmp -name "*.onnx" | head -1)
if [ -n "$onnx" ]; then mv "$onnx" models/arcface_mobilefacenet.onnx; fi
rm -rf models/arcface_tmp "$zip"
ls -l models/arcface_mobilefacenet.*
echo "Done. Next: python -m dms.face_id --check"
