"""Post-Training Static Quantization (INT8)."""

from __future__ import annotations

import copy
import time
import warnings
from typing import Callable, Literal

import torch
import torch.nn as nn
from pydantic import BaseModel
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

from comprexx.analysis.profiler import _compute_model_size, analyze
from comprexx.core.exceptions import CalibrationError
from comprexx.core.report import StageReport
from comprexx.stages.base import CompressionStage, StageContext

# TODO(v0.3): migrate to torchao.quantization. torch.ao.quantization is
# scheduled for removal in torch 2.10. Tracked at pytorch/ao#2259.
_TORCH_AO_WARN = r"torch\.ao\.quantization is deprecated"


class PTQStaticConfig(BaseModel):
    """Configuration for static quantization."""

    format: Literal["int8"] = "int8"
    calibration_method: Literal["minmax", "percentile", "entropy"] = "minmax"
    calibration_samples: int = 512
    exclude_layers: list[str] = []


class PTQStatic(CompressionStage):
    """Post-Training Static Quantization.

    Quantizes both weights and activations. Requires calibration data
    to determine activation ranges.

    The model is traced with torch.fx, so functional ops such as the residual
    additions in ResNet are quantized too. Models that can't be traced fall
    back to eager mode, which only supports module-based layers.
    """

    name = "ptq_static"

    def __init__(self, **kwargs):
        self.config = PTQStaticConfig(**kwargs)

    def apply(
        self, model: nn.Module, context: StageContext
    ) -> tuple[nn.Module, StageReport]:
        if context.calibration_data is None:
            raise CalibrationError(
                "PTQ Static requires calibration data. "
                "Provide calibration_data in the pipeline context."
            )

        start = time.time()

        model = copy.deepcopy(model)
        model.eval()
        model.to(context.device)

        # Ensure quantization engine is available
        _set_qengine()

        # Profile before
        profile_before = analyze(model, context.input_shape, context.device)

        # Prepare → calibrate → convert. Silence the torch.ao.quantization
        # deprecation warning — it's noise for users, tracked as a v0.3 TODO.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=_TORCH_AO_WARN, category=DeprecationWarning
            )
            prepared, convert, mode_notes = self._prepare(model, context)

            samples_seen = 0
            with torch.no_grad():
                for batch in context.calibration_data:
                    if samples_seen >= self.config.calibration_samples:
                        break
                    if isinstance(batch, (list, tuple)):
                        x = batch[0]
                    else:
                        x = batch
                    x = x.to(context.device)
                    prepared(x)
                    samples_seen += x.shape[0]

            quantized = convert(prepared)

        size_after = _compute_model_size(quantized)

        duration = time.time() - start

        report = StageReport(
            stage_name=self.name,
            technique="ptq_static_int8",
            duration_seconds=duration,
            param_count_before=profile_before.total_params,
            param_count_after=profile_before.total_params,
            flops_before=profile_before.total_flops,
            flops_after=profile_before.total_flops,  # INT8 FLOPs ≈ same count, faster execution
            size_bytes_before=profile_before.size_bytes,
            size_bytes_after=size_after,
            notes=[
                f"Static quantization with {self.config.calibration_method} calibration.",
                f"Calibrated on {samples_seen} samples.",
                *mode_notes,
            ],
        )

        return quantized, report

    def _prepare(
        self, model: nn.Module, context: StageContext
    ) -> tuple[nn.Module, Callable[[nn.Module], nn.Module], list[str]]:
        """Insert observers. Returns (prepared model, convert function, notes)."""
        backend = torch.backends.quantized.engine
        exclude = self.config.exclude_layers

        known = dict(model.named_modules())
        unknown = [name for name in exclude if name not in known]
        if unknown:
            raise ValueError(f"exclude_layers not found in model: {', '.join(unknown)}")

        mapping = get_default_qconfig_mapping(backend)
        for name in exclude:
            mapping.set_module_name(name, None)
        example = torch.randn(*context.input_shape, device=context.device)
        try:
            return prepare_fx(copy.deepcopy(model), mapping, (example,)), convert_fx, []
        except Exception as e:
            reason = f"{type(e).__name__}: {e}".splitlines()[0]

        if exclude:
            raise ValueError(
                "exclude_layers needs a model that torch.fx can trace. "
                f"Tracing failed with {reason}"
            )

        wrapped = _QuantWrapper(model)
        wrapped.qconfig = torch.quantization.get_default_qconfig(backend)
        wrapped = _try_fuse(wrapped)
        return (
            torch.quantization.prepare(wrapped, inplace=False),
            torch.quantization.convert,
            [f"Used eager mode because torch.fx tracing failed ({reason})."],
        )


class _QuantWrapper(nn.Module):
    """Wraps a model with QuantStub/DeQuantStub for static quantization."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.quant = torch.quantization.QuantStub()
        self.model = model
        self.dequant = torch.quantization.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.model(x)
        x = self.dequant(x)
        return x


def _set_qengine() -> None:
    """Set quantization engine to an available backend."""
    supported = torch.backends.quantized.supported_engines
    if "x86" in supported:
        torch.backends.quantized.engine = "x86"
    elif "qnnpack" in supported:
        torch.backends.quantized.engine = "qnnpack"


def _try_fuse(model: nn.Module) -> nn.Module:
    """Try to fuse Conv+BN+ReLU patterns. Returns model unchanged if fusion fails."""
    try:
        # Build fusion list by scanning for sequential patterns
        fuse_list = []
        modules = dict(model.named_modules())
        names = list(modules.keys())

        for i, name in enumerate(names):
            mod = modules[name]
            if isinstance(mod, nn.Conv2d) and i + 1 < len(names):
                next_name = names[i + 1]
                next_mod = modules[next_name]
                if isinstance(next_mod, nn.BatchNorm2d):
                    if i + 2 < len(names) and isinstance(modules[names[i + 2]], nn.ReLU):
                        fuse_list.append([name, next_name, names[i + 2]])
                    else:
                        fuse_list.append([name, next_name])

        if fuse_list:
            model = torch.quantization.fuse_modules(model, fuse_list)
    except Exception:
        pass  # Fusion is best-effort
    return model
