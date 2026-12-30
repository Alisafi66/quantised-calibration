"""Which tensors carry the loss that static calibration causes?

The mechanism is established at the level of the model: transformer
activations are outlier-heavy, and recomputing the activation scales per input
returns 82 per cent of the coverage that static INT8 loses.  It does not follow
that the tensors with the worst outliers are the tensors doing the damage.
This tests that.

Every MatMul activation operand is ranked by the ratio of its largest absolute
value to its median, which is what decides how much of the integer grid the
typical value keeps.  Static INT8 is then applied with the worst `k` nodes left
in floating point, for a sweep of `k`.  If the ranking is the cause, a small
`k` recovers most of the loss and the curve is steep at the left.  If the loss
is spread across all 48, the curve is a straight line and no subset explains
it.

Needs the FP32 graphs, which stay on the machine that trained them.

Run:  python experiments/run_tensor_attribution.py --variant long_tailed
"""
from __future__ import annotations

import argparse
import json
import pathlib
import tempfile
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from qcal.metrics import (coverage_and_precision,  # noqa: E402
                          threshold_for_target_precision)
from qcal.onnx_quant import (EncodedReader, assert_quantised,  # noqa: E402
                             quantise_int8, run_session)
from run_activation_ranges import expose_matmul_inputs  # noqa: E402
from run_scheme_decomposition import (check_graph_is_the_published_one,  # noqa: E402
                                      encode_splits, say, softmax, tokeniser)

PROC = pathlib.Path("data/processed")
MODELS = pathlib.Path("models")
PROBS = pathlib.Path("results/probs")
OUT = PROBS / "attribution"
RAW = pathlib.Path("results/raw")
TARGET = 0.95
SWEEP = [0, 1, 2, 4, 8, 16, 32, 48]


def operand_ratios(fp32: pathlib.Path, ids: np.ndarray,
                   mask: np.ndarray) -> dict[str, float]:
    """Max over median absolute value, per MatMul activation operand."""
    import onnxruntime as ort

    exposed = (pathlib.Path(tempfile.gettempdir())
               / "fp32_attribution_exposed.onnx")
    names = expose_matmul_inputs(fp32, exposed)
    sess = ort.InferenceSession(str(exposed), providers=["CPUExecutionProvider"])
    wanted = [o.name for o in sess.get_outputs() if o.name in names]

    peak: dict[str, float] = {}
    pool: dict[str, list] = {}
    rng = np.random.default_rng(0)
    for i in range(0, len(ids), 8):
        feeds = {"input_ids": np.asarray(ids[i:i + 8], dtype=np.int64),
                 "attention_mask": np.asarray(mask[i:i + 8], dtype=np.int64)}
        for name, value in zip(wanted, sess.run(wanted, feeds)):
            a = np.abs(np.asarray(value).ravel())
            nz = a[a > 0]
            peak[name] = max(peak.get(name, 0.0), float(a.max()))
            if nz.size:
                pool.setdefault(name, []).append(
                    rng.choice(nz, size=min(nz.size, 20_000), replace=False))
    exposed.unlink(missing_ok=True)

    ratios = {}
    for name, hi in peak.items():
        med = float(np.median(np.concatenate(pool[name]))) if name in pool else 0.0
        ratios[name] = hi / med if med > 0 else float("inf")
    return ratios


def rank_nodes(fp32: pathlib.Path,
               ratios: dict[str, float]) -> list[tuple[str, float]]:
    """MatMul nodes ordered by the worst outlier ratio among their activations.

    `nodes_to_exclude` names nodes, while the ratios are measured on operands,
    so a node inherits the worst ratio of the operands it consumes."""
    import onnx

    g = onnx.load(str(fp32), load_external_data=False).graph
    inits = {i.name for i in g.initializer}
    ranked = []
    for n in g.node:
        if n.op_type not in ("MatMul", "Gemm"):
            continue
        acts = [i for i in n.input if i not in inits and i in ratios]
        if acts:
            ranked.append((n.name, max(ratios[a] for a in acts)))
    return sorted(ranked, key=lambda kv: -kv[1])


def score(graph: pathlib.Path, ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return softmax(run_session(graph, ids, mask))


def run_seed(variant: str, seed: int, splits: dict, calib: tuple,
             sweep: list[int], keep_graphs: bool) -> dict:
    graph_dir = MODELS / f"{variant}_seed{seed}"
    fp32 = graph_dir / "fp32.onnx"
    if not fp32.exists():
        raise SystemExit(
            f"no {fp32}. The FP32 graphs stay on the machine that trained "
            f"them, so run this there, or re-run "
            f"experiments/train_transformer.py --variant {variant} "
            f"--seeds {seed} to recreate it.")

    test, test_ids, test_mask = splits["test"]
    say(f"\n[{variant} seed {seed}]")
    check_graph_is_the_published_one(fp32, variant, seed, test_ids, test_mask,
                                     test.label)

    ratios = operand_ratios(fp32, *calib)
    ranked = rank_nodes(fp32, ratios)
    say(f"  {len(ranked)} MatMul nodes ranked, worst ratio "
        f"{ranked[0][1]:.1f} ({ranked[0][0]}), median "
        f"{np.median([r for _, r in ranked]):.1f}")

    OUT.mkdir(parents=True, exist_ok=True)
    npz = OUT / f"{variant}_seed{seed}_test.npz"
    probs: dict[str, np.ndarray] = {}
    for k in sweep:
        # Excluding every ranked node leaves nothing quantised, so the graph
        # comes back float and is FP32 by another name rather than a point on
        # the sweep. assert_quantised refuses it, correctly, which is why the
        # bound is not k > len(ranked).
        if k >= len(ranked):
            say(f"  k={k} excludes all {len(ranked)} nodes, which is FP32; "
                "skipped")
            continue
        exclude = [name for name, _ in ranked[:k]]
        out = graph_dir / f"attribution_top{k}.onnx"
        quantise_int8(fp32, out, EncodedReader(*calib),
                      nodes_to_exclude=exclude)
        counts = assert_quantised(out, "static", f"top{k}")
        probs[f"top{k}"] = score(out, test_ids, test_mask)
        say(f"  k={k:2d}  excluded {len(exclude):2d}  "
            + ", ".join(f"{op} {n}" for op, n in sorted(counts.items())))
        if not keep_graphs:
            out.unlink(missing_ok=True)
        # Written after every point. The sweep is slow enough that losing it
        # to a failure at the last step costs a night.
        np.savez_compressed(npz, label=test.label, **probs)

    return {"ranked": [{"node": n, "ratio": r} for n, r in ranked]}


def measured_sweep(variant: str, seeds: list[int],
                   sweep: list[int]) -> list[int]:
    """The requested points that were actually written, for every seed.

    A point the run skipped, such as one that excludes every ranked node and
    so quantises nothing, is absent from the archive. Asking for it here would
    throw away a completed sweep over a point that was never measurable.
    """
    have = None
    for seed in seeds:
        keys = set(np.load(OUT / f"{variant}_seed{seed}_test.npz").files)
        have = keys if have is None else (have & keys)
    return [k for k in sweep if f"top{k}" in (have or set())]


def coverage_series(variant: str, seeds: list[int],
                    sweep: list[int]) -> dict[str, np.ndarray]:
    """Coverage per seed at the threshold carried from full precision."""
    series: dict[str, list[float]] = {f"top{k}": [] for k in sweep}
    series["fp32"] = []
    for seed in seeds:
        base_cal = np.load(PROBS / f"{variant}_seed{seed}_prob_calib.npz")
        base_test = np.load(PROBS / f"{variant}_seed{seed}_test.npz")
        conf = base_cal["fp32"].max(1)
        corr = (base_cal["fp32"].argmax(1) == base_cal["label"]).astype(float)
        th = threshold_for_target_precision(conf, corr, TARGET)

        src = np.load(OUT / f"{variant}_seed{seed}_test.npz")
        label = src["label"]
        if not np.array_equal(label, base_test["label"]):
            raise SystemExit(
                f"{variant} seed {seed}: the attribution file's labels do not "
                f"match the published file's, so pairing them would be "
                f"meaningless.")
        for key in list(series):
            prob = base_test["fp32"] if key == "fp32" else src[key]
            c, _ = coverage_and_precision(
                prob.max(1), (prob.argmax(1) == label).astype(float), th)
            series[key].append(100 * c)
    return {k: np.array(v) for k, v in series.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--variant", default="long_tailed")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--sweep", type=int, nargs="+", default=SWEEP)
    ap.add_argument("--keep-graphs", action="store_true")
    ap.add_argument("--analyse-only", action="store_true",
                    help="read probabilities already written and report")
    ap.add_argument("--rank-only", action="store_true",
                    help="compute and store the node ranking alone, without "
                         "quantising or scoring; needs the graphs")
    a = ap.parse_args()

    cfg = yaml.safe_load(pathlib.Path(a.config).read_text())
    seeds = a.seeds or cfg["seed_list"]
    sweep = sorted(set(a.sweep))

    if a.rank_only:
        # The ranking needs the graphs but neither quantises nor scores, so it
        # is minutes rather than hours. Kept separable because the sweep that
        # computes it is long enough to be worth not repeating.
        encode = tokeniser(cfg)
        from qcal.data import read_jsonl
        ptq = read_jsonl(PROC / "ptq_calib.jsonl", "ptq_calib")
        calib = encode(ptq.text[:cfg["quantisation"]["calibration_samples"]])
        out = RAW / f"tensor_attribution_{a.variant}.json"
        stored = json.loads(out.read_text()) if out.exists() else {}
        ranking = {}
        for seed in seeds:
            fp32 = MODELS / f"{a.variant}_seed{seed}" / "fp32.onnx"
            ranked = rank_nodes(fp32, operand_ratios(fp32, *calib))
            ranking[str(seed)] = [{"node": n, "ratio": r} for n, r in ranked]
            say(f"  seed {seed}: {len(ranked)} nodes, worst "
                f"{ranked[0][0]} at {ranked[0][1]:.1f}")
        stored["ranking"] = ranking
        RAW.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(stored, indent=2))
        say(f"\nwrote ranking into {out}")
        return

    if not a.analyse_only:
        encode = tokeniser(cfg)
        splits = encode_splits(encode)
        from qcal.data import read_jsonl
        ptq = read_jsonl(PROC / "ptq_calib.jsonl", "ptq_calib")
        calib = encode(ptq.text[:cfg["quantisation"]["calibration_samples"]])
        ranked = {}
        for seed in seeds:
            ranked[seed] = run_seed(a.variant, seed, splits, calib, sweep,
                                    a.keep_graphs)["ranked"]
    else:
        ranked = {}

    measured = measured_sweep(a.variant, seeds, sweep)
    if measured != sweep:
        missing = [k for k in sweep if k not in measured]
        say(f"  not measured, so not reported: k={missing}")
    sweep = measured
    series = coverage_series(a.variant, seeds, sweep)
    base = series["fp32"]
    full = series[f"top{sweep[0]}"] if sweep[0] == 0 else None

    say(f"\n{'=' * 64}\n{a.variant.upper().replace('_', '-')}   coverage at a "
        f"{TARGET:.0%} precision target, threshold carried from FP32\n"
        f"{'=' * 64}")
    say(f"  {'excluded':>8s} {'coverage':>9s} {'vs FP32':>9s} {'recovered':>10s}")
    say(f"  {'FP32':>8s} {base.mean():9.2f}")
    rows = []
    for k in sweep:
        cov = series[f"top{k}"]
        delta = (cov - base).mean()
        rec = ("" if full is None or k == 0
               else f"{100 * (cov - full).mean() / abs((full - base).mean()):9.1f}%")
        say(f"  {k:8d} {cov.mean():9.2f} {delta:9.2f} {rec:>10s}")
        rows.append({"k": k, "coverage": float(cov.mean()),
                     "vs_fp32": float(delta),
                     "per_seed": [float(x) for x in cov]})

    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / f"tensor_attribution_{a.variant}.json"
    if not ranked and out.exists():
        # --analyse-only does not compute a ranking, and an empty one must not
        # replace a stored one that cost the graphs to produce.
        ranked = json.loads(out.read_text()).get("ranking", {})
    out.write_text(json.dumps(
        {"variant": a.variant, "seeds": seeds, "target": TARGET,
         "fp32_coverage": float(base.mean()), "sweep": rows,
         "ranking": ranked}, indent=2))
    say(f"\nwrote {RAW}/tensor_attribution_{a.variant}.json")


if __name__ == "__main__":
    main()
