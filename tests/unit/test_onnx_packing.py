"""Tests for packed INT4/INT8 weights in ONNX exports."""

import pytest
import torch

from comprexx.export.onnx import ONNXExporter
from comprexx.stages.base import StageContext
from comprexx.stages.quantization.weight_only import WeightOnlyQuant
from tests.fixtures.models import tiny_cnn

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

CTX = StageContext(input_shape=(1, 3, 32, 32))


def _export(model, path, **kwargs):
    ONNXExporter(**kwargs).export(model, input_shape=(1, 3, 32, 32), output_path=str(path))
    proto = onnx.load(str(path))
    types = [onnx.TensorProto.DataType.Name(i.data_type) for i in proto.graph.initializer]
    return proto, types


def _assert_same_output(model, path):
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        expected = model(x).numpy()
    actual = ort.InferenceSession(str(path)).run(None, {"input": x.numpy()})[0]
    assert abs(expected - actual).max() < 1e-4


@pytest.mark.parametrize("simplify", [False, True])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group_size", [32, 100])  # 100 leaves padded groups
def test_weights_are_packed(tmp_path, bits, group_size, simplify):
    model, _ = WeightOnlyQuant(bits=bits, group_size=group_size).apply(tiny_cnn(), CTX)
    path = tmp_path / "model.onnx"
    _, types = _export(model, path, simplify=simplify)

    assert types.count(f"INT{bits}") == 6  # weight and zero point for three layers
    _assert_same_output(model, path)


def test_file_is_smaller(tmp_path):
    plain = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 256))
    model, _ = WeightOnlyQuant(bits=4).apply(plain, CTX)
    _export(plain, tmp_path / "plain" / "model.onnx")
    _export(model, tmp_path / "packed" / "model.onnx")

    def size(name):
        return sum(f.stat().st_size for f in (tmp_path / name).glob("model.onnx*"))

    assert size("packed") < size("plain") / 6
    _assert_same_output(model, tmp_path / "packed" / "model.onnx")


def test_asymmetric(tmp_path):
    model, _ = WeightOnlyQuant(bits=4, symmetric=False, group_size=64).apply(tiny_cnn(), CTX)
    path = tmp_path / "model.onnx"
    _, types = _export(model, path)
    assert "UINT4" in types
    _assert_same_output(model, path)


def test_changed_weights_stay_float(tmp_path):
    model, _ = WeightOnlyQuant(bits=8).apply(tiny_cnn(), CTX)
    with torch.no_grad():
        model[8].weight.mul_(1.234).add_(0.01)
    path = tmp_path / "model.onnx"
    with pytest.warns(UserWarning, match="float32"):
        _, types = _export(model, path)
    assert types.count("INT8") == 4
    _assert_same_output(model, path)


def test_negative_and_zero_batchnorm_scales(tmp_path):
    model, _ = WeightOnlyQuant(bits=4, group_size=32).apply(tiny_cnn(), CTX)
    with torch.no_grad():
        model[1].weight[0] = -0.7
        model[1].weight[1] = 0.0
    path = tmp_path / "model.onnx"
    _, types = _export(model, path)
    assert types.count("INT4") == 6
    _assert_same_output(model, path)
