"""A tiny ONNX model written byte by byte - for testing dms.eye_state without a download.

ONNX files are "protocol buffers": every value is written as (field number, kind, bytes).
The `onnx` package is not needed on the Pi, so the tests build the file themselves:

    input 1x3x32x32 -> GlobalAveragePool -> 1x3x1x1 -> Conv 1x1 (2 filters) -> Softmax
    output 1x2x1x1, like open-closed-eye-0001: [open, closed]

The two filters are +1 and -1 on the mean brightness: a DARK picture scores "closed".
"""

import struct


def varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def field(number: int, payload: bytes | int | str) -> bytes:
    """One field: an int (varint, wire type 0) or bytes / text (length-delimited, type 2)."""
    if isinstance(payload, int):
        return varint(number << 3 | 0) + varint(payload)
    data = payload.encode() if isinstance(payload, str) else payload
    return varint(number << 3 | 2) + varint(len(data)) + data


def tensor(name: str, dims: list[int], values: list[float]) -> bytes:
    floats = struct.pack(f"<{len(values)}f", *values)
    return b"".join(field(1, d) for d in dims) + field(2, 1) + field(8, name) + field(9, floats)


def value_info(name: str, dims: list[int]) -> bytes:
    shape = b"".join(field(1, field(1, d)) for d in dims)
    tensor_type = field(1, 1) + field(2, shape)  # elem_type FLOAT, shape
    return field(1, name) + field(2, field(1, tensor_type))


def node(op: str, inputs: list[str], outputs: list[str], attributes: bytes = b"") -> bytes:
    parts = [field(1, i) for i in inputs] + [field(2, o) for o in outputs]
    return b"".join(parts) + field(4, op) + attributes


def attribute_int(name: str, value: int) -> bytes:
    return field(5, field(1, name) + field(3, value) + field(20, 2))


def attribute_ints(name: str, values: list[int]) -> bytes:
    return field(5, field(1, name) + b"".join(field(8, v) for v in values) + field(20, 7))


def eye_model_bytes(gain: float = 4.0) -> bytes:
    nodes = [
        node("GlobalAveragePool", ["input.1"], ["pooled"]),
        node("Conv", ["pooled", "W", "B"], ["scores"], attribute_ints("kernel_shape", [1, 1])),
        node("Softmax", ["scores"], ["19"], attribute_int("axis", 1)),
    ]
    weights = [gain, gain, gain, -gain, -gain, -gain]  # filter 0 "open", filter 1 "closed"
    graph = b"".join(field(1, n) for n in nodes)
    graph += field(2, "tiny_eye")
    graph += field(5, tensor("W", [2, 3, 1, 1], weights)) + field(5, tensor("B", [2], [0.0, 0.0]))
    graph += field(11, value_info("input.1", [1, 3, 32, 32]))
    graph += field(12, value_info("19", [1, 2, 1, 1]))
    opset = field(1, "") + field(2, 11)
    return field(1, 7) + field(2, "dms-tests") + field(7, graph) + field(8, opset)
