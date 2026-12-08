"""What each calibrator costs, against the published MinMax arm.

Reads the probability matrices written by run_calibration_methods.py beside
the published ones, applies the threshold fitted once on the full-precision
calibration split at a 95 per cent delivered-precision target, and carries it
unchanged to every arm.

Each arm is paired with the FP32 model trained from the same seed, so the
quantity tested is the per-seed difference and the variation between training
runs cancels.

Run:  python experiments/run_calibration_analysis.py --variant long_tailed
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from qcal.metrics import (coverage_and_precision,  # noqa: E402
                          expected_calibration_error,
                          threshold_for_target_precision)

PROBS = pathlib.Path("results/probs")
CALIB = PROBS / "calib"
RAW = pathlib.Path("results/raw")
TARGET = 0.95

# arm -> (which file holds it, the key inside that file)
SOURCE = {
    "int8_static": ("published", "int8"),
    "int8_entropy": ("calib", "int8_entropy"),
    "int8_pct_999": ("calib", "int8_pct_999"),
    "int8_pct_99999": ("calib", "int8_pct_99999"),
}
LABEL = {"int8_static": "MinMax (published)", "int8_entropy": "Entropy",
         "int8_pct_999": "Percentile 99.9",
         "int8_pct_99999": "Percentile 99.999"}


def load(variant: str, seed: int, split: str, which: str):
    base = PROBS if which == "published" else CALIB
    return np.load(base / f"{variant}_seed{seed}_{split}.npz")


def conf_corr(prob: np.ndarray, label: np.ndarray):
    return prob.max(1), (prob.argmax(1) == label).astype(float)


def arm_series(variant: str, arm: str, seeds: list[int]):
    """Per-seed coverage, delivered precision and ECE under the carried
    threshold.

    Delivered precision is reported beside coverage because coverage alone can
    be raised by answering more inputs wrongly, which looks like a recovery and
    is the opposite of one.
    """
    which, key = SOURCE[arm]
    cov, ece, dcov, prec, acc = [], [], [], [], []
    for seed in seeds:
        base_cal = load(variant, seed, "prob_calib", "published")
        base_test = load(variant, seed, "test", "published")
        th = threshold_for_target_precision(
            *conf_corr(base_cal["fp32"], base_cal["label"]), TARGET)

        src = load(variant, seed, "test", which)
        label = src["label"]
        if not np.array_equal(label, base_test["label"]):
            raise SystemExit(
                f"{variant} seed {seed}: the {which} file's labels do not "
                f"match the published file's, so the two were written from "
                f"different row orders and pairing them is meaningless.")
        if key not in src.files:
            raise KeyError(
                f"{variant} seed {seed}: {key} is not in "
                f"{src.zip.filename}. Build it before analysing, rather than "
                f"reporting a set of arms that differs by seed.")
        conf, correct = conf_corr(src[key], label)
        c, p = coverage_and_precision(conf, correct, th)
        f, _ = coverage_and_precision(*conf_corr(base_test["fp32"], label), th)
        cov.append(100 * c)
        dcov.append(100 * (c - f))
        prec.append(p)
        acc.append(float(correct.mean()))
        ece.append(expected_calibration_error(conf, correct))
    return (np.array(cov), np.array(dcov), np.array(ece), np.array(prec),
            np.array(acc))


def paired(d: np.ndarray) -> dict:
    t = stats.ttest_1samp(d, 0.0)
    same = int(max((d > 0).sum(), (d < 0).sum()))
    return dict(mean=float(d.mean()), t=float(t.statistic),
                p=float(t.pvalue), same_sign=f"{same}/{len(d)}")


def main(variant: str, seeds: list[int]) -> None:
    series, missing = {}, []
    for arm in SOURCE:
        try:
            series[arm] = arm_series(variant, arm, seeds)
        except FileNotFoundError as exc:
            missing.append((arm, exc.filename or str(exc)))
        except KeyError as exc:
            missing.append((arm, str(exc.args[0])))

    t_crit = stats.t.ppf(0.975, len(seeds) - 1)
    print(f"{'=' * 86}\n{variant.upper().replace('_', '-')}   calibration "
          f"method, coverage at a {TARGET:.0%} target, {len(seeds)} seeds\n"
          f"threshold fitted on FP32 and carried unchanged, "
          f"t critical {t_crit:.3f}\n{'=' * 86}")
    if missing:
        print("not measured yet:")
        for arm, why in missing:
            print(f"  {arm:16} {why}")
        print()

    if "int8_static" not in series:
        raise SystemExit("the published MinMax arm is absent; nothing to "
                         "compare against.")

    print(f"{'arm':16} {'calibrator':20} {'acc':>7} {'coverage':>9} "
          f"{'dC':>8} {'delivered':>10} {'ECE':>8}")
    rows = []
    for arm, (cov, dcov, ece, prec, acc) in series.items():
        st = paired(dcov)
        kept = prec.mean() >= TARGET - 0.005
        print(f"{arm:16} {LABEL[arm]:20} {acc.mean():7.4f} {cov.mean():8.2f}% "
              f"{st['mean']:+8.2f} {prec.mean():10.4f} {ece.mean():8.4f}"
              f"{'' if kept else '   PROMISE BROKEN'}")
        rows.append({"arm": arm, "calibrator": LABEL[arm],
                     "accuracy": float(acc.mean()),
                     "coverage": float(cov.mean()),
                     "delivered_precision": float(prec.mean()),
                     "keeps_promise": bool(kept),
                     "delta_vs_fp32": st, "ece": float(ece.mean())})

    base = series["int8_static"][1]
    promise = {a: v[3].mean() >= TARGET - 0.005 for a, v in series.items()}
    print(f"\n{'contrast against MinMax':40} {'recovered':>11} {'t':>7} "
          f"{'signs':>7}")
    contrasts = []
    for arm, (_, dcov, _, _, _) in series.items():
        if arm == "int8_static":
            continue
        st = paired(dcov - base)
        if st["mean"] > 0 and abs(st["t"]) > t_crit and not promise[arm]:
            # Coverage bought by answering more inputs wrongly is not a
            # recovery. The threshold encodes a promise, and an arm that
            # misses it has changed what is being measured.
            verdict = "coverage up but promise broken"
        elif st["mean"] > 0 and abs(st["t"]) > t_crit:
            verdict = "recovers"
        elif st["mean"] < 0 and abs(st["t"]) > t_crit:
            verdict = "worse"
        else:
            verdict = "no detectable difference"
        print(f"{LABEL[arm] + ' against MinMax':40} {st['mean']:+11.2f} "
              f"{st['t']:7.2f} {st['same_sign']:>7}   {verdict}")
        contrasts.append({"arm": arm, "against": "int8_static",
                          "recovered_pp": st, "verdict": verdict})

    print(f"\nThe published MinMax arm loses {base.mean():+.2f} points while "
          f"still delivering its\npromised precision. An arm whose coverage "
          f"rises but whose delivered precision\nfalls below "
          f"{TARGET:.0%} has not recovered anything: it answers more inputs "
          f"and gets\nmore of them wrong, which is the failure the threshold "
          f"exists to prevent.")

    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / f"calibration_methods_{variant}.json"
    out.write_text(json.dumps({"variant": variant, "seeds": seeds,
                               "target": TARGET, "arms": rows,
                               "contrasts": contrasts}, indent=2) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default="long_tailed")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    main(a.variant, a.seeds)
