"""Did the NumPy simulation mislead? Measure it against the real backend.

Before Q1(c), the linear baseline was quantised by simulating the integer grid
in NumPy, because a TF-IDF classifier had no ONNX graph worth quantising. That
simulation has now been replaced by a real export through ONNX Runtime, which
raises a question the replacement does not answer: was the simulation wrong,
or merely unverified?

Both are run here on the same model, the same splits and the same calibration
sample, and compared arm by arm. A simulation that agrees with the backend was
a sound instrument that happened to be unverified. One that disagrees was a
confound, and the size of the disagreement is the size of the error the
earlier results carried.

Run:  python experiments/run_simulation_check.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
from qcal.data import read_jsonl  # noqa: E402
from qcal.metrics import (aurc, coverage_and_precision,  # noqa: E402
                          expected_calibration_error,
                          threshold_for_target_precision)
from qcal.models import TfidfLinear, softmax  # noqa: E402
from qcal.quantise import quantise_linear_model  # noqa: E402
from run_linear_onnx import features_in_batches  # noqa: E402

PROC = pathlib.Path("data/processed")
PROBS = pathlib.Path("results/probs/linear")
RAW = pathlib.Path("results/raw")
TARGET = 0.95

# The simulation has one INT8 arm: per-channel symmetric weights with
# activation scales taken from the PTQ sample, which is what int8_static is.
PAIRS = [("fp32", "fp32"), ("int8", "int8_static")]


def say(*parts) -> None:
    print(*parts, flush=True)


def simulate(model: TfidfLinear, text: list[str], precision: str,
             act_sample: np.ndarray, batch: int = 256) -> np.ndarray:
    """Probabilities from the simulated grid, batched so nothing is held whole."""
    coef, intercept, quantise_activations = quantise_linear_model(
        model.clf.coef_, model.clf.intercept_, precision, act_sample)
    out = [softmax(quantise_activations(X.astype(float)) @ coef.T + intercept)
           for X in features_in_batches(model, text, batch)]
    return np.concatenate(out)


def measure(prob: np.ndarray, label: np.ndarray, threshold: float) -> dict:
    conf, correct = prob.max(1), (prob.argmax(1) == label).astype(float)
    cov, prec = coverage_and_precision(conf, correct, threshold)
    return {"accuracy": float(correct.mean()), "coverage": 100 * cov,
            "delivered_precision": prec,
            "ece": expected_calibration_error(conf, correct),
            "aurc": aurc(conf, correct)}


def main(variants: list[str]) -> None:
    test = read_jsonl(PROC / "test.jsonl", "test")
    cal = read_jsonl(PROC / "prob_calib.jsonl", "prob_calib")
    ptq = read_jsonl(PROC / "ptq_calib.jsonl", "ptq_calib")

    report = {}
    for variant in variants:
        name = "train_balanced" if variant == "balanced" else f"train_{variant}"
        train = read_jsonl(PROC / f"{name}.jsonl", name)
        model = TfidfLinear(seed=0).fit(train.text, train.label)
        act = np.concatenate(list(features_in_batches(model, ptq.text, 64))
                             ).astype(float)

        sim_cal = simulate(model, cal.text, "fp32", act)
        th = threshold_for_target_precision(
            sim_cal.max(1), (sim_cal.argmax(1) == cal.label).astype(float),
            TARGET)

        onnx = np.load(PROBS / f"{variant}_test.npz")
        if not np.array_equal(onnx["label"], test.label):
            raise SystemExit(
                f"{variant}: the ONNX file's labels do not match the test "
                f"split, so the two runs are not on the same rows.")

        rows = []
        for sim_name, onnx_name in PAIRS:
            s = measure(simulate(model, test.text, sim_name, act),
                        test.label, th)
            o = measure(onnx[onnx_name], test.label, th)
            rows.append({"arm": sim_name, "onnx_arm": onnx_name,
                         "simulated": s, "onnx": o,
                         "coverage_gap": s["coverage"] - o["coverage"],
                         "accuracy_gap": s["accuracy"] - o["accuracy"],
                         "ece_gap": s["ece"] - o["ece"]})
        report[variant] = {"threshold": th, "arms": rows}

        say(f"\n{'=' * 74}\n{variant.upper().replace('_', '-')}   simulated "
            f"against ONNX Runtime, threshold {th:.4f}\n{'=' * 74}")
        say(f"{'arm':10} {'source':11} {'acc':>8} {'coverage':>10} "
            f"{'ECE':>8} {'AURC':>8}")
        for r in rows:
            for src, m in (("simulated", r["simulated"]), ("onnx", r["onnx"])):
                say(f"{r['arm'] if src == 'simulated' else '':10} {src:11} "
                    f"{m['accuracy']:8.4f} {m['coverage']:9.2f}% "
                    f"{m['ece']:8.4f} {m['aurc']:8.4f}")
            say(f"{'':10} {'gap':11} {r['accuracy_gap']:+8.4f} "
                f"{r['coverage_gap']:+9.2f}  {r['ece_gap']:+8.4f}")

    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / "simulation_check.json"
    out.write_text(json.dumps({"target": TARGET, "variants": report}, indent=2))
    say(f"\nwrote {out}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variants", nargs="+",
                    default=["balanced", "long_tailed"])
    main(ap.parse_args().variants)
