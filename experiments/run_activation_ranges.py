"""The activation structure that static calibration has to cope with.

Static quantisation sets one scale per tensor from a calibration sample, so a
single extreme value fixes the step size for every other value in that tensor.
Dettmers et al. (2022) report that transformer encoders develop such features
systematically.  TF-IDF features are non-negative, bounded by construction and
sparse, so the same mechanism has nothing to act on.

This measures both rather than asserting either.  For every tensor entering a
quantised matrix multiplication it reports the ratio of the largest absolute
value to the median absolute value, which is what decides how much of the
integer grid the typical value is left with.

Run:  python experiments/run_activation_ranges.py --rows 64
"""
from __future__ import annotations

import argparse
import json
import pathlib
import tempfile
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from qcal.data import read_jsonl  # noqa: E402
from qcal.models import TfidfLinear  # noqa: E402

PROC = pathlib.Path("data/processed")
RAW = pathlib.Path("results/raw")
MODELS = pathlib.Path("models")


def say(*parts) -> None:
    print(*parts, flush=True)


def expose_matmul_inputs(src: pathlib.Path, out: pathlib.Path) -> list[str]:
    """Add every MatMul activation operand to the graph's outputs.

    An operand that is an initializer is a weight, and its range is known
    exactly without running anything, so only the inputs that are produced by
    another node are exposed.
    """
    import onnx
    from onnx import helper

    model = onnx.load(str(src))
    weights = {i.name for i in model.graph.initializer}
    wanted: list[str] = []
    for node in model.graph.node:
        if node.op_type != "MatMul":
            continue
        for name in node.input:
            if name not in weights and name not in wanted:
                wanted.append(name)
    existing = {o.name for o in model.graph.output}
    for name in wanted:
        if name not in existing:
            model.graph.output.append(helper.make_empty_tensor_value_info(name))
    onnx.save(model, str(out))
    return wanted


def ratios(stats: dict) -> dict:
    """Largest absolute value against the median absolute value."""
    return {k: (v["max"] / v["median"] if v["median"] > 0 else float("inf"))
            for k, v in stats.items()}


def summarise(name: str, values: np.ndarray) -> dict:
    a = np.abs(values.ravel())
    nz = a[a > 0]
    return {"tensor": name,
            "max": float(a.max()),
            "median": float(np.median(nz)) if nz.size else 0.0,
            "p99_9": float(np.percentile(a, 99.9)),
            "nonzero_fraction": float(nz.size / a.size)}


def transformer_ranges(rows: int, variant: str, seed: int) -> list[dict]:
    import onnxruntime as ort
    from transformers import AutoTokenizer
    from run_scheme_decomposition import check_graph_is_the_published_one

    fp32 = MODELS / f"{variant}_seed{seed}" / "fp32.onnx"
    if not fp32.exists():
        raise SystemExit(f"{fp32} is absent; export it before measuring.")

    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def encode(texts):
        enc = tok(list(texts), truncation=True, padding="max_length",
                  max_length=128, return_tensors="np")
        return enc["input_ids"], enc["attention_mask"]

    test = read_jsonl(PROC / "test.jsonl", "test")
    t_ids, t_mask = encode(test.text[:512])
    check_graph_is_the_published_one(fp32, variant, seed, t_ids, t_mask,
                                     test.label)

    exposed = pathlib.Path(tempfile.gettempdir()) / "fp32_exposed.onnx"
    names = expose_matmul_inputs(fp32, exposed)
    say(f"  exposed {len(names)} activation operands of MatMul nodes")

    ptq = read_jsonl(PROC / "ptq_calib.jsonl", "ptq_calib")
    ids, mask = encode(ptq.text[:rows])

    sess = ort.InferenceSession(str(exposed), providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs() if o.name in names]
    acc: dict[str, dict] = {}
    for i in range(0, rows, 8):
        feeds = {"input_ids": np.asarray(ids[i:i + 8], dtype=np.int64),
                 "attention_mask": np.asarray(mask[i:i + 8], dtype=np.int64)}
        for name, value in zip(out_names, sess.run(out_names, feeds)):
            a = np.abs(np.asarray(value).ravel())
            nz = a[a > 0]
            prev = acc.setdefault(name, {"max": 0.0, "pool": []})
            prev["max"] = max(prev["max"], float(a.max()))
            if nz.size:
                prev["pool"].append(np.random.default_rng(0).choice(
                    nz, size=min(nz.size, 20_000), replace=False))
    rows_out = []
    for name, v in acc.items():
        pool = np.concatenate(v["pool"]) if v["pool"] else np.zeros(1)
        rows_out.append({"tensor": name, "max": v["max"],
                         "median": float(np.median(pool)),
                         "p99_9": float(np.percentile(pool, 99.9))})
    return rows_out


def linear_ranges(rows: int, variant: str) -> list[dict]:
    train = read_jsonl(PROC / f"train_{variant}.jsonl", f"train_{variant}")
    ptq = read_jsonl(PROC / "ptq_calib.jsonl", "ptq_calib")
    model = TfidfLinear(seed=0).fit(train.text, train.label)
    X = np.asarray(model.vec.transform(ptq.text[:rows]).todense(), dtype=np.float32)
    return [summarise("tfidf_features", X)]


def main(rows: int, variant: str, seed: int) -> None:
    say(f"TF-IDF features, {rows} calibration rows")
    lin = linear_ranges(rows, variant)
    for r in lin:
        say(f"  max {r['max']:.4f}  median(nonzero) {r['median']:.4f}  "
            f"ratio {r['max'] / r['median']:6.1f}  "
            f"nonzero {r['nonzero_fraction']:.4%}")

    say(f"\nDistilBERT activations entering MatMul, {rows} calibration rows")
    tr = transformer_ranges(rows, variant, seed)
    r_all = [t["max"] / t["median"] for t in tr if t["median"] > 0]
    worst = max(tr, key=lambda t: t["max"] / t["median"] if t["median"] > 0 else 0)
    say(f"  {len(tr)} tensors   ratio median {np.median(r_all):6.1f}   "
        f"max {max(r_all):6.1f}  ({worst['tensor']})")

    out = {"rows": rows, "variant": variant, "seed": seed,
           "tfidf": lin, "transformer": tr,
           "tfidf_ratio": lin[0]["max"] / lin[0]["median"],
           "transformer_ratio_median": float(np.median(r_all)),
           "transformer_ratio_max": float(max(r_all))}
    RAW.mkdir(parents=True, exist_ok=True)
    # Named by variant and seed. A single filename would let a sweep over
    # seeds overwrite itself and leave only the last one standing, which is
    # the sort of silent loss this script already guards against upstream.
    name = f"activation_ranges_{variant}_seed{seed}.json"
    (RAW / name).write_text(json.dumps(out, indent=2))
    say(f"\nwrote {RAW}/{name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--variant", default="balanced")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.rows, a.variant, a.seed)
