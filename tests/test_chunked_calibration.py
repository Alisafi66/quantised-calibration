"""Chunked calibration must see the same data as a single pass.

The histogram calibrators hold every intermediate output of the whole
calibration sample before merging, which exhausts memory on a 6-layer encoder
at 512 rows. Folding one chunk at a time bounds the memory, but only helps if
the resulting ranges are the ones a single pass would have produced.

Entropy is exact under chunking and is asserted here. Percentile is not: its
histogram bins are fixed by the first chunk, so later values are placed into
those bins rather than widening them. That is asserted too, because a
difference that is known and bounded is a caveat, while one that is
discovered later is a retraction.
"""
from __future__ import annotations

import hashlib
import pathlib

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnxruntime.quantization import CalibrationMethod  # noqa: E402

from qcal.onnx_quant import quantise_int8, quantise_int8_chunked  # noqa: E402


class _Reader:
    """A calibration reader over dense rows, consumed once."""

    def __new__(cls, features, batch=16):
        from onnxruntime.quantization import CalibrationDataReader

        class _R(CalibrationDataReader):
            def __init__(self):
                self.batches = [{"features": features[i:i + batch]}
                                for i in range(0, len(features), batch)]
                self.i = 0

            def get_next(self):
                if self.i >= len(self.batches):
                    return None
                self.i += 1
                return self.batches[self.i - 1]

            def rewind(self):
                self.i = 0

        return _R()


def _linear_graph(path: pathlib.Path, n_features=256, n_classes=4) -> pathlib.Path:
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(0)
    w = numpy_helper.from_array(
        rng.normal(0, 0.2, (n_features, n_classes)).astype(np.float32), "W")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["features", "W"], ["logits"], name="m")],
        "t",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT,
                                       [None, n_features])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT,
                                       [None, n_classes])],
        initializer=[w])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, str(path))
    return path


def _sample(n=192, n_features=256):
    rng = np.random.default_rng(1)
    x = np.abs(rng.normal(0, 0.05, (n, n_features))).astype(np.float32)
    x[rng.random(x.shape) < 0.9] = 0.0
    x[0, 0] = 40.0          # the outlier a fixed scale has to cope with
    return x


def _digest(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_entropy_chunking_is_exact(tmp_path):
    fp32 = _linear_graph(tmp_path / "fp32.onnx")
    x = _sample()
    one = quantise_int8(fp32, tmp_path / "one.onnx", _Reader(x),
                        calibrate_method=CalibrationMethod.Entropy)
    many = quantise_int8_chunked(
        fp32, tmp_path / "many.onnx",
        [_Reader(x[i:i + 48]) for i in range(0, len(x), 48)],
        CalibrationMethod.Entropy)
    assert _digest(one) == _digest(many), (
        "chunked entropy calibration produced a different graph from a single "
        "pass, so the chunking is not transparent and the arms are not "
        "comparable with the published MinMax arm")


def test_percentile_chunking_is_declared_approximate(tmp_path):
    fp32 = _linear_graph(tmp_path / "fp32.onnx")
    x = _sample()
    extra = {"CalibPercentile": 99.9}
    one = quantise_int8(fp32, tmp_path / "one.onnx", _Reader(x),
                        calibrate_method=CalibrationMethod.Percentile,
                        calib_extra=extra)
    many = quantise_int8_chunked(
        fp32, tmp_path / "many.onnx",
        [_Reader(x[i:i + 48]) for i in range(0, len(x), 48)],
        CalibrationMethod.Percentile, calib_extra=extra)
    # Not an aspiration: this records the behaviour the docstring warns about,
    # so that a future release making chunking exact is noticed rather than
    # leaving a caveat in the thesis that is no longer true.
    assert _digest(one) != _digest(many), (
        "chunked percentile now matches a single pass; the caveat in "
        "quantise_int8_chunked and in the findings sheet can be removed")


def test_percentile_setting_actually_changes_the_graph(tmp_path):
    """Two percentiles must not produce the same arm.

    create_calibrator reads snake_case keys, while CalibPercentile is the name
    quantize_static translates. Passing the untranslated name through meant the
    option was ignored and every percentile arm was the 99.999 default under a
    different label, which looks exactly like a real result.
    """
    fp32 = _linear_graph(tmp_path / "fp32.onnx")
    x = _sample()
    graphs = {}
    for pct in (90.0, 99.999):
        out = tmp_path / f"p{pct}.onnx"
        quantise_int8_chunked(
            fp32, out, [_Reader(x[i:i + 48]) for i in range(0, len(x), 48)],
            CalibrationMethod.Percentile,
            calib_extra={"CalibPercentile": pct})
        graphs[pct] = _digest(out)
    assert graphs[90.0] != graphs[99.999], (
        "two very different percentiles produced the same graph, so the "
        "setting is being ignored and the arms are not distinct")


def test_unknown_calibration_option_is_refused(tmp_path):
    fp32 = _linear_graph(tmp_path / "fp32.onnx")
    x = _sample()
    with pytest.raises(ValueError, match="unknown calibration option"):
        quantise_int8_chunked(
            fp32, tmp_path / "bad.onnx", [_Reader(x)],
            CalibrationMethod.Percentile,
            calib_extra={"Percentile": 99.9})
