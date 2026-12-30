"""Opens control points in a voice's ONNX graph, in memory, when it is loaded. Needs no `onnx` package.

A published export takes text-level knobs only (speed, noise). Inside every one of them there is a tensor of
durations per phoneme and, in tiny-ava, a curve of log-F0 per frame: one arithmetic node there and a new graph input
give control over it. Its random nodes are replaced by an input too, because a runtime draws other numbers on every
run and the engine promises the same bytes for the same request. The weights are not touched and the file on disk
stays the published one, so its checksum keeps its meaning.

The ONNX file is a protobuf message; only its top level and the few nodes concerned are parsed here:
    ModelProto.graph = 7 ; GraphProto.node = 1, .initializer = 5, .input = 11, .output = 12 ; NodeProto.input = 1,
    .output = 2, .name = 3, .op_type = 4 ; ValueInfoProto.name = 1, .type = 2 ; TypeProto.tensor_type = 1 ;
    Tensor.elem_type = 1 ; AttributeProto.name = 1, .i = 3, .type = 20 ; TensorProto.dims = 1, .data_type = 2, .name = 8, .raw_data = 9
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

FLOAT = 1
ZERO = "pve_zero"          # an initializer, start of every slice of noise


class GraphError(ValueError):
    """The file is not the export this backend was written for."""


def _varint(b: memoryview | bytes, i: int) -> tuple[int, int]:
    x = shift = 0
    while True:
        c = b[i]
        i += 1
        x |= (c & 0x7F) << shift
        if c < 0x80:
            return x, i
        shift += 7


def _enc(x: int) -> bytes:
    out = bytearray()
    while x > 0x7F:
        out.append(x & 0x7F | 0x80)
        x >>= 7
    out.append(x)
    return bytes(out)


def _fields(b: memoryview) -> Iterator[tuple[int, int, int, int]]:
    """(field number, start of the field, start of its payload, end) for each field of a message."""
    i, n = 0, len(b)
    while i < n:
        at = i
        key, i = _varint(b, i)
        wire = key & 7
        if wire == 2:
            size, i = _varint(b, i)
            end = i + size
        elif wire == 0:
            _, end = _varint(b, i)
        elif wire == 5:
            end = i + 4
        elif wire == 1:
            end = i + 8
        else:
            raise GraphError("not an ONNX file")
        if end > n:
            raise GraphError("the ONNX file is cut off")
        yield key >> 3, at, i, end
        i = end


def _msg(number: int, payload: bytes) -> bytes:
    return _enc(number << 3 | 2) + _enc(len(payload)) + payload


AXIS_1 = _msg(5, _msg(1, b"axis") + _enc(3 << 3) + _enc(1) + _enc(20 << 3) + _enc(2))     # NodeProto.attribute: axis = 1


@dataclass(slots=True)
class Node:
    op: str
    name: str = ""
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    rest: bytes = b""

    @classmethod
    def parse(cls, b: memoryview) -> Node:
        n = cls("")
        rest = bytearray()
        for number, at, start, end in _fields(b):
            if number == 1:
                n.inputs.append(str(b[start:end], "utf-8"))
            elif number == 2:
                n.outputs.append(str(b[start:end], "utf-8"))
            elif number == 3:
                n.name = str(b[start:end], "utf-8")
            elif number == 4:
                n.op = str(b[start:end], "utf-8")
            else:
                rest += b[at:end]
        n.rest = bytes(rest)
        return n

    def dump(self) -> bytes:
        s = lambda number, xs: b"".join(_msg(number, x.encode()) for x in xs)                       # noqa: E731
        return s(1, self.inputs) + s(2, self.outputs) + s(3, [self.name]) + s(4, [self.op]) + self.rest


def _tensor(name: str, elem: int = FLOAT) -> bytes:
    return _msg(1, name.encode()) + _msg(2, _msg(1, _enc(1 << 3) + _enc(elem)))


def _zero(name: str) -> bytes:
    """The int64 tensor [0]."""
    return _enc(1 << 3) + _enc(1) + _enc(2 << 3) + _enc(7) + _msg(8, name.encode()) + _msg(9, bytes(8))


Edit = Callable[[Node], list[Node] | None]       # None: leave the node alone


def rewrite(model: bytes, edit: Edit, inputs: list[str], outputs: list[str]) -> bytes:
    """Apply `edit` to every node, then declare the new float inputs and outputs. The order of the nodes is kept."""
    top = memoryview(model)
    parts: list[bytes | memoryview] = []
    for number, at, start, end in _fields(top):
        if number != 7:
            parts.append(top[at:end])
            continue
        g = top[start:end]
        body: list[bytes | memoryview] = []
        done = 0                                 # everything before this byte is already in `body`
        for number, at, start, end in _fields(g):
            if number == 1:
                new = edit(Node.parse(g[start:end]))
                if new is not None:
                    body += [g[done:at], *(_msg(1, n.dump()) for n in new)]
                    done = end
        body.append(g[done:])
        body += [_msg(5, _zero(ZERO))]
        body += [_msg(11, _tensor(x)) for x in inputs] + [_msg(12, _tensor(x)) for x in outputs]
        parts += [_enc(7 << 3 | 2) + _enc(sum(len(x) for x in body)), *body]
    return b"".join(parts)


class _Edits:
    """The edits, and a count of the places they were applied to."""

    def __init__(self) -> None:
        self.found: list[str] = []

    def noise(self, n: Node) -> list[Node] | None:
        """Random*Like(x) becomes the first numbers of the input `noise` (or `uniform`), in the shape of x."""
        if n.op not in ("RandomNormalLike", "RandomUniformLike"):
            return None
        source = "noise" if n.op == "RandomNormalLike" else "uniform"
        self.found.append(source)
        k = f"pve_noise{len(self.found)}"
        return [Node("Shape", k + "/shape", [n.inputs[0]], [k + "s"]), Node("ReduceProd", k + "/count", [k + "s"], [k + "c"]),
                Node("Slice", k + "/slice", [source, ZERO, k + "c"], [k + "f"]), Node("Reshape", k + "/reshape", [k + "f", k + "s"], n.outputs)]

    def duration(self, n: Node) -> list[Node]:
        self.found.append("duration")
        scaled = Node("Mul", "pve/duration", [n.inputs[0], "dur_mul"], ["pve_scaled"])
        n.inputs[0] = "pve_scaled"
        return [scaled, n]

    def melody(self, n: Node, token_of: str, place: str) -> list[Node]:
        """Every token bends the curve along a straight line from f0_from to f0_to. `token_of` is the graph's own tensor
        [1, frames] with the token of each frame, `place` its position inside the token, 0 to 1. So a contour can be
        given before anyone knows how many frames there will be, and one run is enough."""
        self.found.append("melody")
        curve, n.outputs[0] = n.outputs[0], "pve_f0"
        return [n, Node("Sub", "pve/m1", ["f0_to", "f0_from"], ["pve_m1"]), Node("GatherElements", "pve/m2", ["pve_m1", token_of], ["pve_m2"], AXIS_1),
                Node("GatherElements", "pve/m3", ["f0_from", token_of], ["pve_m3"], AXIS_1), Node("Mul", "pve/m4", ["pve_m2", place], ["pve_m4"]),
                Node("Add", "pve/m5", ["pve_m3", "pve_m4"], ["pve_m5"]), Node("Add", "pve/melody", ["pve_f0", "pve_m5"], [curve]),
                Node("Identity", "pve/log_f0", [curve], ["log_f0"])]

    def check(self, **expected: int) -> None:
        for what, count in expected.items():
            if (got := self.found.count(what)) != count:
                raise GraphError(f"this export has {got} places for {what} control, expected {count}")


def open_piper(model: bytes) -> bytes:
    """Piper/VITS rounds the frames of every phoneme with the only Ceil node of the graph.
    New inputs `dur_mul` [1, 1, ids] and `noise` [n]; new output `frames` [1, 1, ids]."""
    e = _Edits()

    def edit(n: Node) -> list[Node] | None:
        if n.op == "Ceil":
            frames = n.outputs[0]
            return [*e.duration(n), Node("Identity", "pve/frames", [frames], ["frames"])]
        return e.noise(n)

    out = rewrite(model, edit, ["dur_mul", "noise"], ["frames"])
    e.check(duration=1, noise=2)
    return out


def open_tiny(model: bytes) -> bytes:
    """tiny-ava v2. New inputs `dur_mul`, `f0_from`, `f0_to` [1, tokens] (offsets of log F0 where a token begins and ends)
    and `noise` [n]; new output `log_f0` [1, frames]."""
    e = _Edits()

    def edit(n: Node) -> list[Node] | None:
        if n.name == "/Round" and n.op == "Round":
            return e.duration(n)
        if n.name == "/Add_8" and n.op == "Add":
            return e.melody(n, "/ReduceSum_output_0", "/Div_1_output_0")
        return e.noise(n)

    out = rewrite(model, edit, ["dur_mul", "f0_from", "f0_to", "noise"], ["log_f0"])
    e.check(duration=1, melody=1, noise=1)
    return out


def pin_noise(model: bytes) -> bytes:
    """Only the random nodes: inputs `noise` and `uniform`, both one-dimensional and long enough for the largest draw."""
    e = _Edits()
    rewrite(model, e.noise, [], [])
    sources = sorted(set(e.found))
    e.found.clear()
    return rewrite(model, e.noise, sources, []) if sources else model


__all__ = ["GraphError", "Node", "open_piper", "open_tiny", "pin_noise", "rewrite"]
