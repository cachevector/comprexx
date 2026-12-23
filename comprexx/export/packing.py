"""Store weight-only quantized weights as packed integers in an ONNX file."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_QUANT_ATTR = "_comprexx_weight_quant"


def _integer_weights(module: nn.Module) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Recover (integers, scales, zero points) with one row per weight group.

    Returns None if the weight no longer sits on the recorded grid, for example
    because a later stage changed it, or if a zero point doesn't fit the type.
    """
    info = getattr(module, _QUANT_ATTR)
    bits, group = info["bits"], info["group_size"]
    weight = module.weight.detach().cpu()
    w2d = weight.reshape(weight.shape[0], -1)
    scale = info["scale"].cpu()
    zero = info["zero_point"]
    signed = zero is None
    zero = torch.zeros_like(scale) if signed else zero.cpu()

    pad = -w2d.shape[1] % group
    groups = nn.functional.pad(w2d, (0, pad)).reshape(w2d.shape[0], -1, group)
    if groups.shape[:2] != scale.shape:
        return None

    low, high = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2**bits - 1)
    if zero.min() < low or zero.max() > high:
        return None
    q = torch.round(groups / scale.unsqueeze(-1) + zero.unsqueeze(-1)).clamp(low, high)
    restored = ((q - zero.unsqueeze(-1)) * scale.unsqueeze(-1)).reshape(w2d.shape[0], -1)
    if not torch.equal(restored[:, : w2d.shape[1]], w2d):
        return None

    dtype = np.int8 if signed else np.uint8
    return (
        q.reshape(-1, group).numpy().astype(dtype),
        scale.reshape(-1).numpy().astype(np.float32),
        zero.reshape(-1).numpy().astype(dtype),
    )


def _pack_nibbles(array: np.ndarray) -> bytes:
    """Pack 4-bit integers two per byte, first value in the low half."""
    flat = array.reshape(-1).astype(np.uint8) & 0x0F
    if flat.size % 2:
        flat = np.append(flat, np.uint8(0))
    return (flat[0::2] | (flat[1::2] << 4)).tobytes()


def _find_initializer(
    weight: np.ndarray, floats: list
) -> tuple[int, np.ndarray, bool] | None:
    """Find `weight` among the ONNX initializers by value.

    Exporters rename and transpose weights, and fold BatchNorm into them, which
    multiplies each output channel by a constant. Returns (position, factor per
    output channel, whether the initializer is transposed).
    """
    flat = weight.reshape(len(weight), -1).astype(np.float64)
    norms = (flat * flat).sum(1)
    for position, (_, array) in enumerate(floats):
        for transpose in (False, True) if weight.ndim == 2 else (False,):
            candidate = array.T if transpose else array
            if candidate.shape != weight.shape:
                continue
            candidate = candidate.reshape(flat.shape).astype(np.float64)
            factors = (candidate * flat).sum(1) / np.where(norms == 0, 1, norms)
            error = np.abs(candidate - flat * factors[:, None])
            if (error <= 1e-5 * np.abs(candidate).max(axis=1, keepdims=True)).all():
                return position, factors, transpose
    return None


def pack_weights(model: nn.Module, path: Path) -> int | None:
    """Replace float weights in the ONNX file at `path` with INT4/INT8 data.

    Each weight becomes DequantizeLinear -> Reshape, giving the same float
    values at run time. Returns the file's opset if it was rewritten.
    """
    modules = {n: m for n, m in model.named_modules() if hasattr(m, _QUANT_ATTR)}
    if not modules:
        return None

    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper, version_converter
    except ImportError:
        warnings.warn("onnx is not installed, so weights stay in float32.", stacklevel=3)
        return None

    proto = onnx.load(str(path))

    # INT4 tensors and DequantizeLinear on them arrived in opset 21.
    needed = 21 if any(getattr(m, _QUANT_ATTR)["bits"] == 4 for m in modules.values()) else 13
    if _opset(proto) < needed:
        try:
            proto = version_converter.convert_version(proto, needed)
        except Exception as e:
            warnings.warn(
                f"Could not upgrade the model to opset {needed}, so weights stay in float32: {e}",
                stacklevel=3,
            )
            return None

    graph = proto.graph
    floats = [
        (init, numpy_helper.to_array(init))
        for init in graph.initializer
        if init.data_type == TensorProto.FLOAT and len(init.dims) >= 2
    ]

    new_nodes = []
    skipped = []
    for index, (name, module) in enumerate(modules.items()):
        weight = module.weight.detach().cpu().numpy()
        packed = _integer_weights(module)
        match = _find_initializer(weight, floats) if packed else None
        if match is None:
            skipped.append(name)
            continue

        position, factors, transpose = match
        init, _ = floats.pop(position)
        q, scale, zero = packed
        if (factors <= 0).any():
            # Scales must stay positive. Symmetric integers never use the lowest
            # value, so negating them is safe.
            if q.dtype != np.int8:
                skipped.append(name)
                continue
            groups_per_row = len(scale) // len(factors)
            q = q * np.repeat(np.sign(factors), groups_per_row)[:, None].astype(np.int8)
            factors = np.where(factors == 0, 1, np.abs(factors))
        scale = scale * np.repeat(factors, len(scale) // len(factors)).astype(np.float32)
        bits = getattr(module, _QUANT_ATTR)["bits"]
        signed = q.dtype == np.int8
        if bits == 4:
            dtype = TensorProto.INT4 if signed else TensorProto.UINT4
        else:
            dtype = TensorProto.INT8 if signed else TensorProto.UINT8

        prefix = f"comprexx_q{index}"
        rows, width = weight.shape[0], int(np.prod(weight.shape[1:]))
        padded = q.size // rows

        def tensor(suffix, data_type, array):
            # Raw bytes: the default encoding takes up to 10 bytes per small integer
            if data_type in (TensorProto.INT4, TensorProto.UINT4):
                data = _pack_nibbles(array)
            else:
                data = array.astype(array.dtype.newbyteorder("<")).tobytes()
            init = helper.make_tensor(
                f"{prefix}_{suffix}", data_type, array.shape, data, raw=True
            )
            graph.initializer.append(init)
            return init.name

        def node(op, inputs, output, **attrs):
            new_nodes.append(helper.make_node(op, inputs, [output], name=output, **attrs))
            return output

        def ints(suffix, values):
            return tensor(suffix, TensorProto.INT64, np.array(values, dtype=np.int64))

        out = node(
            "DequantizeLinear",
            [
                tensor("weight", dtype, q),
                tensor("scale", TensorProto.FLOAT, scale),
                tensor("zero_point", dtype, zero),
            ],
            f"{prefix}_float",
            axis=0,
        )
        if padded != width:
            out = node("Reshape", [out, ints("rows", [rows, padded])], f"{prefix}_rows_out")
            out = node(
                "Slice",
                [out, ints("start", [0]), ints("end", [width]), ints("axis", [1])],
                f"{prefix}_trimmed",
            )
        out = node("Reshape", [out, ints("shape", weight.shape)], f"{prefix}_shaped")
        if transpose:
            out = node("Transpose", [out], f"{prefix}_transposed", perm=[1, 0])

        for consumer in graph.node:
            for i, used in enumerate(consumer.input):
                if used == init.name:
                    consumer.input[i] = out
        graph.initializer.remove(init)

    if skipped:
        warnings.warn(
            "These quantized layers were exported in float32 because their weights changed "
            f"after quantization or couldn't be matched: {', '.join(skipped)}",
            stacklevel=3,
        )
    if not new_nodes:
        return None

    nodes = new_nodes + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    # Stale shape info for the removed weights would fail validation.
    del graph.value_info[:]

    onnx.checker.check_model(proto)
    onnx.save(proto, str(path))
    return _opset(proto)


def _opset(proto) -> int:
    return next(o.version for o in proto.opset_import if o.domain in ("", "ai.onnx"))
