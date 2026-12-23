"""Tests for PTQ static quantization."""

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from comprexx.core.exceptions import CalibrationError
from comprexx.stages.base import StageContext
from comprexx.stages.quantization.ptq_static import PTQStatic
from tests.fixtures.models import tiny_cnn, tiny_resnet


def _make_cal_loader(num_samples=32, batch_size=8):
    data = torch.randn(num_samples, 3, 32, 32)
    return DataLoader(TensorDataset(data), batch_size=batch_size)


class TestPTQStatic:
    def test_basic_quantization(self):
        model = tiny_cnn()
        stage = PTQStatic()
        ctx = StageContext(
            input_shape=(1, 3, 32, 32),
            device="cpu",
            calibration_data=_make_cal_loader(),
        )
        quantized, report = stage.apply(model, ctx)

        assert report.stage_name == "ptq_static"
        assert report.size_bytes_after <= report.size_bytes_before

    def test_missing_calibration_data(self):
        model = tiny_cnn()
        stage = PTQStatic()
        ctx = StageContext(input_shape=(1, 3, 32, 32), device="cpu")

        with pytest.raises(CalibrationError, match="calibration data"):
            stage.apply(model, ctx)

    def test_output_shape_preserved(self):
        model = tiny_cnn()
        stage = PTQStatic()
        ctx = StageContext(
            input_shape=(1, 3, 32, 32),
            device="cpu",
            calibration_data=_make_cal_loader(),
        )
        quantized, report = stage.apply(model, ctx)

        with torch.no_grad():
            out = quantized(torch.randn(1, 3, 32, 32))
        assert out.shape == (1, 10)

    def test_report_notes(self):
        model = tiny_cnn()
        stage = PTQStatic(calibration_method="minmax")
        ctx = StageContext(
            input_shape=(1, 3, 32, 32),
            device="cpu",
            calibration_data=_make_cal_loader(),
        )
        _, report = stage.apply(model, ctx)

        assert any("minmax" in n for n in report.notes)
        assert any("Calibrated" in n for n in report.notes)

    def test_original_model_unchanged(self):
        model = tiny_cnn()
        original_params = sum(p.numel() for p in model.parameters())
        stage = PTQStatic()
        ctx = StageContext(
            input_shape=(1, 3, 32, 32),
            device="cpu",
            calibration_data=_make_cal_loader(),
        )
        stage.apply(model, ctx)

        assert sum(p.numel() for p in model.parameters()) == original_params

    def test_skip_connections(self):
        model = tiny_resnet().eval()
        ctx = StageContext(input_shape=(1, 3, 32, 32), calibration_data=_make_cal_loader())
        quantized, _ = PTQStatic().apply(model, ctx)

        x = torch.randn(4, 3, 32, 32)
        with torch.no_grad():
            error = (quantized(x) - model(x)).abs().max()
            assert error < 0.2 * model(x).abs().max()

    def test_size_counts_packed_weights(self):
        ctx = StageContext(input_shape=(1, 3, 32, 32), calibration_data=_make_cal_loader())
        _, report = PTQStatic().apply(tiny_cnn(), ctx)

        # INT8 weights take a quarter of the float size, plus biases and scales.
        assert 0.2 < report.size_bytes_after / report.size_bytes_before < 0.5

    def test_exclude_layers(self):
        ctx = StageContext(input_shape=(1, 3, 32, 32), calibration_data=_make_cal_loader())
        quantized, _ = PTQStatic(exclude_layers=["head"]).apply(tiny_resnet(), ctx)
        assert type(quantized.head) is torch.nn.Linear
        assert type(quantized.stem) is not torch.nn.Conv2d

        with pytest.raises(ValueError, match="nope"):
            PTQStatic(exclude_layers=["nope"]).apply(tiny_resnet(), ctx)

    def test_untraceable_model_uses_eager_mode(self):
        class Dynamic(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = tiny_cnn()

            def forward(self, x):
                if x.shape[0] > 0:
                    return self.net(x)
                return self.net(x)

        ctx = StageContext(input_shape=(1, 3, 32, 32), calibration_data=_make_cal_loader())
        quantized, report = PTQStatic().apply(Dynamic(), ctx)
        assert any("eager mode" in n for n in report.notes)
        with torch.no_grad():
            assert quantized(torch.randn(1, 3, 32, 32)).shape == (1, 10)
