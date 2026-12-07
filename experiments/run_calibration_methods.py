"""Is it static calibration, or only this static calibrator?

F2 attributes 82 per cent of the INT8 coverage loss to activation scales fixed
from a calibration sample. Every arm behind that figure used MinMax, which
takes the literal largest value observed, so a single extreme activation sets
the step size for its whole tensor. F9 measured those extremes: the worst
DistilBERT tensor presents a value 929 times its own median.

That invites an obvious objection. MinMax is the crudest calibrator available,
and ONNX Runtime ships two that exist to resist exactly this: Entropy, which
chooses the range that best preserves the distribution, and Percentile, which
clips a fixed fraction of the tail. If either recovers the coverage, the
finding narrows to "MinMax is fragile" and the practical advice becomes "use a
robust calibrator". If neither does, the finding widens from one calibrator to
the whole static family, which is a larger claim than the thesis currently
makes.

Everything else is held fixed: the same FP32 graphs, the same 512-row sample,
the same MatMul-only coverage, per-channel weights, and the same threshold
carried from full precision.

Run on the machine holding the FP32 graphs:
    python experiments/run_calibration_methods.py --variant long_tailed
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from onnxruntime.quantization import CalibrationMethod  # noqa: E402
from qcal.onnx_quant import (EncodedReader, assert_quantised,  # noqa: E402
                             model_size_mb, quantise_int8_chunked, run_session)
from run_scheme_decomposition import (check_graph_is_the_published_one,  # noqa: E402
                                      encode_splits, say, softmax, tokeniser)

PROC = pathlib.Path("data/processed")
MODELS = pathlib.Path("models")
OUT = pathlib.Path("results/probs/calib")

# One property varies: how the activation range is read off the sample.
# `int8_static` is the published MinMax arm and is not rebuilt; it is named
# here because every contrast is against it.
ARMS: dict[str, dict] = {
    "int8_static": dict(method="MinMax", published=True),
    "int8_entropy": dict(
        method="Entropy",
        calibrate_method=CalibrationMethod.Entropy, calib_extra=None),
    "int8_pct_999": dict(
        method="Percentile 99.9",
        calibrate_method=CalibrationMethod.Percentile,
        calib_extra={"CalibPercentile": 99.9}),
    "int8_pct_9999": dict(
        method="Percentile 99.99",
        calibrate_method=CalibrationMethod.Percentile,
        calib_extra={"CalibPercentile": 99.99}),
    "int8_pct_99999": dict(
        method="Percentile 99.999",
        calibrate_method=CalibrationMethod.Percentile,
        calib_extra={"CalibPercentile": 99.999}),
}
NEW_ARMS = [a for a, spec in ARMS.items() if not spec.get("published")]


def build(fp32: pathlib.Path, out: pathlib.Path, spec: dict,
          calib: tuple, chunk: int) -> pathlib.Path:
    """One arm: static INT8 on the MatMuls, differing only in the calibrator.

    The calibration sample is split into chunks of `chunk` rows. Entropy and
    Percentile hold every intermediate output of the whole sample before
    merging, which for this encoder at 512 rows exhausts memory and kills the
    run inside the calibrator. Folding one chunk at a time bounds the memory
    while the histogram still sees all 512 rows.

    Fresh readers per arm, because a CalibrationDataReader is consumed once
    and a reused one would calibrate the next arm on nothing.
    """
    ids, mask = calib
    readers = [EncodedReader(ids[i:i + chunk], mask[i:i + chunk])
               for i in range(0, len(ids), chunk)]
    return quantise_int8_chunked(fp32, out, readers,
                                 spec["calibrate_method"],
                                 calib_extra=spec["calib_extra"])


def run_seed(cfg: dict, variant: str, seed: int, arms: list[str],
             splits: dict, calib: tuple, keep_graphs: bool,
             chunk: int) -> dict:
    graph_dir = MODELS / f"{variant}_seed{seed}"
    fp32 = graph_dir / "fp32.onnx"
    if not fp32.exists():
        raise SystemExit(
            f"no {fp32}. The FP32 graphs stay on the machine that trained "
            f"them, so run this there, or re-run "
            f"experiments/train_transformer.py --variant {variant} "
            f"--seeds {seed} to recreate it.")

    say(f"\n[{variant} seed {seed}] {model_size_mb(fp32):.1f} MB fp32")
    test, test_ids, test_mask = splits["test"]
    check_graph_is_the_published_one(fp32, variant, seed, test_ids, test_mask,
                                     test.label)

    graphs, sizes = {}, {}
    for arm in arms:
        spec = ARMS[arm]
        out = graph_dir / f"{arm}.onnx"
        t0 = time.time()
        build(fp32, out, spec, calib, chunk)
        found = assert_quantised(out, "static", f"{variant} seed {seed} {arm}")
        sizes[arm] = round(model_size_mb(out), 2)
        graphs[arm] = out
        say(f"  built {arm:16s} {spec['method']:18s} {sizes[arm]:6.1f} MB  "
            f"{(time.time() - t0) / 60:4.1f} min  {found}")

    records = {}
    for split, (data, ids, mask) in splits.items():
        payload: dict[str, np.ndarray] = {"label": data.label}
        for arm, graph in graphs.items():
            t0 = time.time()
            payload[arm] = softmax(run_session(graph, ids, mask))
            say(f"  scored {arm:16s} {split:10s} "
                f"{(time.time() - t0) / 60:4.1f} min")
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"{variant}_seed{seed}_{split}.npz"
        if path.exists():
            # Arms are often produced in separate runs, so a later run adds to
            # this file rather than replacing it. Without this, running two
            # arms and then two more would leave only the last two, with
            # nothing to say so.
            prior = np.load(path)
            if not np.array_equal(prior["label"], payload["label"]):
                raise SystemExit(
                    f"{path.name} holds a different label vector. Delete it "
                    f"and rebuild every arm rather than mixing two row orders.")
            kept = [k for k in prior.files if k != "label" and k not in payload]
            for k in kept:
                payload[k] = prior[k]
            if kept:
                say(f"  kept {len(kept)} arm(s) already in {path.name}: "
                    f"{', '.join(sorted(kept))}")
        np.savez_compressed(path, **payload)
        records[split] = str(path)
        say(f"  wrote {path.name}  ({path.stat().st_size / 1024:.0f} KB, "
            f"n={len(data):,})")

    if not keep_graphs:
        for graph in graphs.values():
            graph.unlink(missing_ok=True)
        say(f"  removed {len(graphs)} quantised graph(s); pass --keep-graphs "
            f"to retain them")

    return dict(variant=variant, seed=seed, arms=arms, sizes_mb=sizes,
                probs=records)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--variant", default="long_tailed")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--arms", nargs="+", default=NEW_ARMS,
                    choices=NEW_ARMS, metavar="ARM",
                    help=f"default: {' '.join(NEW_ARMS)}")
    ap.add_argument("--keep-graphs", action="store_true")
    ap.add_argument("--calib-chunk", type=int, default=32,
                    help="calibration rows folded into the histogram at a "
                         "time; lower it if the calibrator runs out of memory")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    seeds = args.seeds if args.seeds is not None else cfg["seed_list"]

    say(f"calibration methods on {args.variant}, seeds {seeds}")
    say(f"arms: {', '.join(f'{a} ({ARMS[a]['method']})' for a in args.arms)}")
    say(f"against the published int8_static, which is MinMax")
    say(f"calibration folded {args.calib_chunk} rows at a time\n")

    encode = tokeniser(cfg)
    splits = encode_splits(encode)
    ptq = splits.get("ptq_calib")
    if ptq is None:
        from qcal.data import read_jsonl
        data = read_jsonl(PROC / "ptq_calib.jsonl", "ptq_calib")
        calib = encode(data.text)
        say(f"  encoded {'ptq_calib':10s} n={len(data):,}")
    else:
        calib = ptq[1], ptq[2]

    t0 = time.time()
    records = [run_seed(cfg, args.variant, s, args.arms, splits, calib,
                        args.keep_graphs, args.calib_chunk) for s in seeds]

    manifest = OUT / f"manifest_calib_{args.variant}.json"
    manifest.write_text(json.dumps(
        {"variant": args.variant, "seeds": seeds,
         "arms": {a: {k: v for k, v in ARMS[a].items()
                      if k in ("method", "calib_extra")} for a in args.arms},
         "baseline": "int8_static (MinMax), from the published probabilities",
         "calibration_chunk_rows": args.calib_chunk,
         "note": ("Entropy is unaffected by chunking; Percentile bins are set "
                  "by the first chunk, so its arms are chunked percentile."),
         "runs": records}, indent=2) + "\n")
    say(f"\n{len(records)} seed(s) in {(time.time() - t0) / 60:.1f} min")
    say(f"manifest: {manifest}")
    say(f"\nPush {OUT}/ and this manifest, then run "
        f"experiments/run_calibration_analysis.py on any machine.")


if __name__ == "__main__":
    main()
