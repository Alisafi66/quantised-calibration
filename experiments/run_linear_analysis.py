"""Q1(c): what the linear baseline loses when the threshold is carried.

Reads the probability matrices written by run_linear_onnx.py and applies the
protocol used for the transformer: the threshold is fitted once on the FP32
model's calibration split at a 95 per cent delivered-precision target, then
carried unchanged to each quantised arm.

The linear model is deterministic given its training split, so there is no
seed spread to pair over.  Intervals come from resampling the evaluation set,
which measures what the figure would do on another sample of the same corpus,
and the comparison against the transformer is therefore between point
estimates rather than between paired differences.

Run:  python experiments/run_linear_analysis.py --variant long_tailed
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from qcal.metrics import (aurc, bootstrap_ci, coverage_and_precision,  # noqa: E402
                          expected_calibration_error,
                          threshold_for_target_precision)

PROBS = pathlib.Path("results/probs/linear")
RAW = pathlib.Path("results/raw")
TARGET = 0.95
ARM_ORDER = ["fp32", "int8_static", "int8_dynamic", "int8_weight_only"]
ACTIVATIONS = {"fp32": "float", "int8_static": "static",
               "int8_dynamic": "dynamic", "int8_weight_only": "float"}


def conf_corr(prob: np.ndarray, label: np.ndarray):
    return prob.max(1), (prob.argmax(1) == label).astype(float)


def main(variant: str) -> None:
    cal = np.load(PROBS / f"{variant}_prob_calib.npz")
    test = np.load(PROBS / f"{variant}_test.npz")
    missing = [a for a in ARM_ORDER if a not in test.files or a not in cal.files]
    if missing:
        raise SystemExit(
            f"{variant}: arms {missing} are absent from the probability files. "
            f"Rebuild them with run_linear_onnx.py rather than analysing a "
            f"partial set, which would report a decomposition of a different "
            f"experiment.")
    for name, f in (("test", test), ("prob_calib", cal)):
        for arm in ARM_ORDER:
            if len(f[arm]) != len(f["label"]):
                raise SystemExit(
                    f"{variant} {name}: arm {arm} has {len(f[arm])} rows against "
                    f"{len(f['label'])} labels.")

    th = threshold_for_target_precision(*conf_corr(cal["fp32"], cal["label"]), TARGET)
    if not np.isfinite(th):
        raise SystemExit(
            f"the FP32 linear model cannot deliver {TARGET:.0%} precision at any "
            f"coverage on {variant}, so no threshold can be carried. That is a "
            f"finding about the model, not a failure of the analysis.")

    label = test["label"]
    base_cov, base_prec = coverage_and_precision(*conf_corr(test["fp32"], label), th)

    rows = []
    for arm in ARM_ORDER:
        conf, correct = conf_corr(test[arm], label)
        cov, prec = coverage_and_precision(conf, correct, th)
        rows.append({
            "arm": arm,
            "activations": ACTIVATIONS[arm],
            "accuracy": float(correct.mean()),
            "coverage": 100 * cov,
            "delta_coverage": 100 * (cov - base_cov),
            "delivered_precision": prec,
            "ece": expected_calibration_error(conf, correct),
            "aurc": aurc(conf, correct),
            "coverage_ci95": [100 * v for v in bootstrap_ci(
                lambda c, k: coverage_and_precision(c, k, th)[0], conf, correct)],
        })

    print(f"{'=' * 78}\n{variant.upper().replace('_', '-')}   TF-IDF linear through "
          f"ONNX Runtime, threshold carried from FP32\n"
          f"target {TARGET:.0%} delivered precision, threshold {th:.4f}\n{'=' * 78}")
    print(f"{'arm':18} {'activations':12} {'acc':>7} {'coverage':>10} "
          f"{'dC (pp)':>9} {'precision':>10} {'ECE':>8} {'AURC':>8}")
    for r in rows:
        print(f"{r['arm']:18} {r['activations']:12} {r['accuracy']:7.4f} "
              f"{r['coverage']:9.2f}% {r['delta_coverage']:+9.2f} "
              f"{r['delivered_precision']:10.4f} {r['ece']:8.4f} {r['aurc']:8.4f}")

    static = next(r for r in rows if r["arm"] == "int8_static")
    dynamic = next(r for r in rows if r["arm"] == "int8_dynamic")
    print(f"\nFP32 answers {base_cov:.2%} of inputs at {base_prec:.4f} delivered "
          f"precision.\nStatic INT8 changes coverage by "
          f"{static['delta_coverage']:+.2f} points, dynamic by "
          f"{dynamic['delta_coverage']:+.2f}.\nThe activation scale source is "
          f"worth {static['delta_coverage'] - dynamic['delta_coverage']:+.2f} "
          f"points here.")

    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / f"linear_onnx_analysis_{variant}.json"
    out.write_text(json.dumps(
        {"variant": variant, "target": TARGET, "threshold": th,
         "backend": "onnxruntime", "fp32_coverage": 100 * base_cov,
         "fp32_delivered_precision": base_prec, "arms": rows}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default="long_tailed")
    main(ap.parse_args().variant)
