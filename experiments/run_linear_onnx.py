"""Q1(c): the linear baseline through the same backend as the transformer.

The published RQ1 comparison quantises the TF-IDF classifier by simulation in
NumPy while the transformer passes through ONNX Runtime, so a difference
between the two could be the toolchain rather than model capacity.  This runner
removes that confound: the linear classifier is exported to ONNX and quantised
by the same static MatMul-only path, with activation scales calibrated on the
same 512-row sample, and scored through the same runtime.

It also tests the mechanism directly.  The explanation offered for the INT8
coverage loss is that static activation scales are set by a few extreme
features, which is a property of transformer encoders (Dettmers et al., 2022).
TF-IDF features are non-negative, bounded and sparse, with no such channels.
If the explanation holds, the linear model should lose nothing at INT8 static,
and static should not differ from dynamic.  A loss here of the same size as the
transformer's would refute it.

Run:  python experiments/run_linear_onnx.py --variant long_tailed
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from qcal.data import read_jsonl  # noqa: E402
from qcal.models import TfidfLinear, softmax  # noqa: E402
from qcal.onnx_quant import (assert_quantised, quantise_int8,  # noqa: E402
                             quantise_int8_dynamic, quantise_weight_only)

PROC = pathlib.Path("data/processed")
GRAPHS = pathlib.Path("models/linear")
PROBS = pathlib.Path("results/probs/linear")
RAW = pathlib.Path("results/raw")

# What each arm changes, mirroring the transformer's decomposition so the two
# are read side by side. `route` names the operators assert_quantised expects.
ARMS = {
    "int8_static": dict(
        activations="static", route="static",
        build=lambda fp32, out, ctx: quantise_int8(fp32, out, ctx["reader"])),
    "int8_dynamic": dict(
        activations="dynamic", route="dynamic",
        build=lambda fp32, out, ctx: quantise_int8_dynamic(
            fp32, out, exclude_classifier=False)),
    "int8_weight_only": dict(
        activations="float", route="weight_only",
        build=lambda fp32, out, ctx: quantise_weight_only(
            fp32, out, bits=8, block_size=128)),
}


def say(*parts) -> None:
    print(*parts, flush=True)


class DenseReader:
    """Feeds the PTQ calibration sample to the static quantiser, once.

    Subclassing is deferred to call time so that importing this module does not
    require onnxruntime.quantization.
    """

    def __new__(cls, *args, **kwargs):
        from onnxruntime.quantization import CalibrationDataReader

        class _Reader(CalibrationDataReader):
            def __init__(self, features: np.ndarray, batch_size: int = 32):
                self.batches = [{"features": features[i:i + batch_size]}
                                for i in range(0, len(features), batch_size)]
                self.i = 0

            def get_next(self):
                if self.i >= len(self.batches):
                    return None
                self.i += 1
                return self.batches[self.i - 1]

            def rewind(self):
                self.i = 0

        return _Reader(*args, **kwargs)


def build_linear_graph(coef: np.ndarray, intercept: np.ndarray,
                       out: pathlib.Path) -> pathlib.Path:
    """Write the fitted classifier as a single MatMul, producing unbiased logits.

    skl2onnx converts LogisticRegression to one fused `LinearClassifier` node
    from the ai.onnx.ml domain.  ONNX Runtime's quantiser acts on `MatMul` and
    leaves that node untouched, so a graph exported that way passes through
    quantisation unchanged and every arm scores the float model.  The graph is
    therefore written out explicitly.

    The intercept is deliberately not a node.  `quant_pre_process` fuses
    `MatMul` followed by `Add` into a single `Gemm`, which the MatMul-only
    configuration then skips, producing the same silent float graph.  The
    intercept is added after the session instead, which also matches the
    transformer, where biases stay in float beside the quantised matrix
    multiplications.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    n_features, n_classes = coef.shape[1], coef.shape[0]
    w = numpy_helper.from_array(np.ascontiguousarray(coef.T, dtype=np.float32), "W")
    graph = helper.make_graph(
        nodes=[helper.make_node("MatMul", ["features", "W"], ["logits"],
                                name="classifier")],
        name="tfidf_linear",
        inputs=[helper.make_tensor_value_info("features", TensorProto.FLOAT,
                                              [None, n_features])],
        outputs=[helper.make_tensor_value_info("logits", TensorProto.FLOAT,
                                               [None, n_classes])],
        initializer=[w])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out))
    return out


def features_in_batches(model: TfidfLinear, text: list[str], batch: int = 256):
    """Dense TF-IDF rows, a batch at a time.

    The vocabulary is 50,000 wide, so the test split is 1.5 GB dense. Nothing
    larger than one batch is ever held.
    """
    for i in range(0, len(text), batch):
        yield np.asarray(model.vec.transform(text[i:i + batch]).todense(),
                         dtype=np.float32)


def run_graph(path: pathlib.Path, model: TfidfLinear, text: list[str],
              batch: int = 256) -> np.ndarray:
    """Logits from a graph, batch by batch, on CPU, with the intercept added."""
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    out = np.concatenate([sess.run(None, {name: x})[0]
                          for x in features_in_batches(model, text, batch)])
    return out + model.clf.intercept_.astype(np.float32)


def check_graph_matches_sklearn(path: pathlib.Path, model: TfidfLinear,
                                text: list[str]) -> float:
    """Confirm the written graph is the model that was fitted.

    A transcription error in the weight matrix, a transposed coefficient or a
    missing intercept would produce a working graph with wrong numbers, which
    would be read as a quantisation effect.
    """
    ours = softmax(run_graph(path, model, text))
    theirs = model.clf.predict_proba(model.vec.transform(text))
    gap = float(np.abs(ours - theirs).max())
    if gap > 1e-4:
        raise SystemExit(
            f"the FP32 graph disagrees with scikit-learn by {gap:.2e}; the "
            f"export is wrong and the arms built from it cannot be trusted.")
    return gap


def main(variant: str, seed: int, batch: int) -> None:
    train_name = "train_balanced" if variant == "balanced" else f"train_{variant}"
    train = read_jsonl(PROC / f"{train_name}.jsonl", train_name)
    test = read_jsonl(PROC / "test.jsonl", "test")
    cal = read_jsonl(PROC / "prob_calib.jsonl", "prob_calib")
    ptq = read_jsonl(PROC / "ptq_calib.jsonl", "ptq_calib")

    say(f"\n{variant}: fitting TF-IDF linear on {len(train.text):,} rows")
    t0 = time.time()
    model = TfidfLinear(seed=seed).fit(train.text, train.label)
    say(f"  fitted in {time.time() - t0:.0f}s, "
        f"vocabulary {len(model.vec.vocabulary_):,}")

    GRAPHS.mkdir(parents=True, exist_ok=True)
    fp32 = build_linear_graph(model.clf.coef_, model.clf.intercept_,
                              GRAPHS / f"{variant}_fp32.onnx")
    gap = check_graph_matches_sklearn(fp32, model, test.text[:512])
    say(f"  graph agrees with scikit-learn to {gap:.2e}")

    ptq_features = np.concatenate(list(features_in_batches(model, ptq.text, 64)))
    say(f"  calibration sample {ptq_features.shape[0]} rows "
        f"by {ptq_features.shape[1]:,} features")

    graphs = {"fp32": fp32}
    for arm, spec in ARMS.items():
        out = GRAPHS / f"{variant}_{arm}.onnx"
        spec["build"](fp32, out, {"reader": DenseReader(ptq_features)})
        found = assert_quantised(out, spec["route"], f"{variant} {arm}")
        size = out.stat().st_size / 1e6
        graphs[arm] = out
        say(f"  built {arm:17s} {size:6.2f} MB  {found}")

    PROBS.mkdir(parents=True, exist_ok=True)
    for split, data in (("test", test), ("prob_calib", cal)):
        payload = {"label": data.label}
        for arm, graph in graphs.items():
            t0 = time.time()
            payload[arm] = softmax(run_graph(graph, model, data.text, batch))
            acc = float((payload[arm].argmax(1) == data.label).mean())
            say(f"  scored {arm:17s} {split:10s} acc {acc:.4f}  "
                f"({time.time() - t0:.0f}s)")
        np.savez_compressed(PROBS / f"{variant}_{split}.npz", **payload)

    rows = []
    probs = np.load(PROBS / f"{variant}_test.npz")
    for arm in graphs:
        pred = probs[arm].argmax(1)
        rows.append({"arm": arm,
                     "macro_f1": float(f1_score(test.label, pred, average="macro")),
                     "accuracy": float((pred == test.label).mean())})
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / f"linear_onnx_{variant}.json").write_text(json.dumps(
        {"variant": variant, "seed": seed, "backend": "onnxruntime",
         "vocabulary": len(model.vec.vocabulary_), "arms": rows}, indent=2))
    say(f"\nwrote {PROBS}/{variant}_*.npz and {RAW}/linear_onnx_{variant}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default="long_tailed",
                    choices=["balanced", "long_tailed", "lt_r3", "lt_r10", "lt_r100"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    main(a.variant, a.seed, a.batch)
