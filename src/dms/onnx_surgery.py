"""Cut a ready-made network down to the layers the belt network needs (update 0.7.11).

    python -m dms.onnx_surgery --yolo ~/best.onnx --mnv2 ~/mobilenetv2-12.onnx

makes the two files belt_net.py uses (they also come ready in the update's zip):

    models/belt_net_yolo384.onnx   your own YOLOv8 (best.onnx, trained in Colab on phone,
                                   cigarette and seatbelt) - only its backbone (the layers
                                   that turn pixels into features: up to model.9), for a
                                   384 x 384 picture instead of 640 x 640; the detection
                                   head is cut off. 53 ms instead of ~400 ms on one core.
    models/belt_net_mnv2.onnx      MobileNetV2 (ImageNet, 1.2 million pictures) - up to its
                                   last feature map (tensor "463": 1280 maps of 7 x 7),
                                   without its 1000-class answer.

How, without the onnx package: an .onnx file is a "protocol buffer" - nested records,
each field written as (field number, wire type, value). This file reads and rewrites those
records directly. Four edits:
    add an output   GraphProto field 12 (output): a ValueInfoProto with a name and a type
    keep_only       drop every node (field 1) that the wanted outputs do not need, the old
                    outputs (12) and the recorded intermediate shapes (13: they were for
                    640 x 640); then the weights (initializers, field 5) no node uses
    set_input_size  ModelProto.graph.input[0]...dim_value: 640 -> 384
    the names       of the tensors were read from the files themselves
The cut files give exactly the numbers the full networks give for those layers - checked
by tests/test_belt_net.py and by python -m dms.belt_net --check on the Pi.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

YOLO_OUTPUTS = ("/model.9/cv2/act/Mul_output_0", "/model.6/cv2/act/Mul_output_0")
MNV2_OUTPUT = "463"
YOLO_FILE = Path("models/belt_net_yolo384.onnx")
MNV2_FILE = Path("models/belt_net_mnv2.onnx")


def varint(n: int) -> bytes:
    out = bytearray()
    while True:
        low = n & 0x7F
        n >>= 7
        if n:
            out.append(low | 0x80)
        else:
            out.append(low)
            return bytes(out)


def read_varint(buf: bytes, i: int) -> tuple[int, int]:
    shift = n = 0
    while True:
        b = buf[i]
        i += 1
        n |= (b & 0x7F) << shift
        if not b & 0x80:
            return n, i
        shift += 7


Field = tuple[int, int, "int | bytes", bytes]  # number, wire type, value, the raw bytes


def fields(buf: bytes) -> Iterator[Field]:
    """Every field of one protobuf message, in order."""
    i = 0
    while i < len(buf):
        start = i
        key, i = read_varint(buf, i)
        num, wire = key >> 3, key & 7
        val: int | bytes
        if wire == 0:
            val, i = read_varint(buf, i)
        elif wire == 2:
            n, i = read_varint(buf, i)
            val = buf[i : i + n]
            i += n
        elif wire == 1:
            val, i = buf[i : i + 8], i + 8
        elif wire == 5:
            val, i = buf[i : i + 4], i + 4
        else:
            raise ValueError(f"not an ONNX file (protobuf wire type {wire})")
        yield num, wire, val, buf[start:i]


def message(num: int, payload: bytes) -> bytes:
    return varint(num << 3 | 2) + varint(len(payload)) + payload


def rebuild(buf: bytes, edit: Callable[[int, int, int | bytes], int | bytes | None]) -> bytes:
    """Re-encode a message; edit(num, wire, value) gives a new value, or None to keep it."""
    out = bytearray()
    for num, wire, val, raw in fields(buf):
        new = edit(num, wire, val)
        if new is None:
            out += raw
        elif wire == 2 and isinstance(new, bytes):
            out += message(num, new)
        elif wire == 0 and isinstance(new, int):
            out += varint(num << 3) + varint(new)
        else:
            raise ValueError("an edit must keep the field's type")
    return bytes(out)


def strings(buf: bytes, num: int) -> list[str]:
    return [
        v.decode() for n, w, v, _ in fields(buf) if n == num and w == 2 and isinstance(v, bytes)
    ]


def float_output(name: str) -> bytes:
    """ValueInfoProto{name, type: TypeProto{tensor_type: {elem_type: FLOAT}}}"""
    tensor = varint(1 << 3) + varint(1)
    return message(1, name.encode()) + message(2, message(1, tensor))


def _graph(model: bytes, edit: Callable[[bytes], bytes]) -> bytes:
    return rebuild(model, lambda n, w, v: edit(v) if n == 7 and isinstance(v, bytes) else None)


def keep_only(model: bytes, outputs: tuple[str, ...]) -> bytes:
    """Only the nodes the outputs need; the outputs become the graph's outputs."""

    def edit(graph: bytes) -> bytes:
        nodes = [(strings(v, 1), strings(v, 2)) for n, w, v, _ in fields(graph) if n == 1]
        need: set[str] = set(outputs)
        keep: set[int] = set()  # positions of the nodes to keep
        for i in range(len(nodes) - 1, -1, -1):  # the graph is in order: walk it backwards
            ins, outs = nodes[i]
            if need & set(outs):
                keep.add(i)
                need |= set(ins)
        missing = set(outputs) - {o for _, outs in nodes for o in outs}
        if missing:
            raise ValueError(f"no tensor called {sorted(missing)} in this network")
        used = {name for i in keep for name in nodes[i][0]}
        out = bytearray()
        position = -1
        for n, _w, v, raw in fields(graph):
            if n == 1:
                position += 1
                if position not in keep:
                    continue  # a node nobody needs (e.g. the detection head)
            if n in (12, 13):
                continue  # old outputs, old intermediate shapes
            if n == 5 and isinstance(v, bytes):  # a weight: TensorProto, its name is field 8
                name = strings(v, 8)
                if name and name[0] not in used:
                    continue
            out += raw
        for name in outputs:
            out += message(12, float_output(name))
        return bytes(out)

    return _graph(model, edit)


def set_input_size(model: bytes, size: int, old: int = 640) -> bytes:
    """graph.input[0].type.tensor_type.shape: every dimension of `old` becomes `size`."""

    def nest(*levels: int) -> Callable[[bytes], bytes]:
        def go(buf: bytes, depth: int = 0) -> bytes:
            if depth == len(levels):
                return rebuild(
                    buf, lambda n, w, v: size if n == 1 and w == 0 and v == old else None
                )
            return rebuild(
                buf,
                lambda n, w, v: (
                    go(v, depth + 1) if n == levels[depth] and isinstance(v, bytes) else None
                ),
            )

        return go

    to_dims = nest(2, 1, 2, 1)  # ValueInfo.type -> TypeProto.tensor_type -> .shape -> .dim

    def edit(graph: bytes) -> bytes:
        first = True

        def one(n: int, w: int, v: int | bytes) -> bytes | None:
            nonlocal first
            if n == 11 and isinstance(v, bytes) and first:  # graph.input[0]
                first = False
                return to_dims(v)
            return None

        return rebuild(graph, one)

    return _graph(model, edit)


def make_belt_net_files(yolo: Path, mnv2: Path, out_dir: Path = Path("models")) -> list[Path]:
    """The two cut networks belt_net.py uses."""
    out_dir.mkdir(parents=True, exist_ok=True)
    yolo_cut = keep_only(set_input_size(yolo.read_bytes(), 384), YOLO_OUTPUTS)
    mnv2_cut = keep_only(mnv2.read_bytes(), (MNV2_OUTPUT,))
    paths = [out_dir / YOLO_FILE.name, out_dir / MNV2_FILE.name]
    for path, data in zip(paths, (yolo_cut, mnv2_cut), strict=True):
        path.write_bytes(data)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make the belt network's two ONNX files.")
    parser.add_argument("--yolo", type=Path, required=True, help="your best.onnx (YOLOv8)")
    parser.add_argument("--mnv2", type=Path, required=True, help="mobilenetv2-12.onnx")
    parser.add_argument("--out", type=Path, default=Path("models"), help="(models)")
    args = parser.parse_args(argv)
    try:
        for path in make_belt_net_files(args.yolo, args.mnv2, args.out):
            print(f"Made {path} ({path.stat().st_size / 1e6:.1f} MB)")
    except (OSError, ValueError, IndexError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
