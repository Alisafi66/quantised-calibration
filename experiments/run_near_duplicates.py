"""Near-duplicate texts within and across the splits.

`tests/test_data.py` asserts that no row appears verbatim in two splits. That
leaves near-duplicates: the same wire story filed twice with a changed headline
is two distinct strings and passes the exact check.  They matter in two ways.
Within a split they inflate absolute accuracy.  Across training and test they
are leakage, and would make every model at every precision look better than it
is.

Every comparison reported in the dissertation is a paired within-seed
difference, so a duplicate appears in both arms and largely cancels.  This
measures the rate rather than assuming it.

MinHash over word 5-grams, banded so that candidate pairs are found without
comparing every pair, then exact Jaccard on the shingle sets to confirm.

Run:  python experiments/run_near_duplicates.py
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from qcal.data import read_jsonl  # noqa: E402

PROC = pathlib.Path("data/processed")
RAW = pathlib.Path("results/raw")
SPLITS = ["train_balanced", "prob_calib", "ptq_calib", "test"]

# A Mersenne prime small enough that a * h + b cannot overflow uint64, since
# NumPy wraps silently and a wrapped product is no longer a permutation.
MERSENNE = (1 << 31) - 1
WORD = re.compile(r"[a-z0-9]+")


def say(*parts) -> None:
    print(*parts, flush=True)


def gram_hash(gram: str) -> int:
    """Stable across processes, which Python's own `hash` is not."""
    return int.from_bytes(
        hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "big")


def shingles(text: str, width: int) -> np.ndarray:
    """Hashes of the text's overlapping word n-grams, reduced into the field."""
    words = WORD.findall(text.lower())
    if len(words) < width:
        grams = [" ".join(words)] if words else [""]
    else:
        grams = [" ".join(words[i:i + width])
                 for i in range(len(words) - width + 1)]
    return np.unique(np.array([gram_hash(g) % MERSENNE for g in grams],
                              dtype=np.uint64))


def signatures(sets: list[np.ndarray], perms: int, rng) -> np.ndarray:
    """One MinHash signature per document, `perms` rows deep."""
    a = rng.integers(1, MERSENNE, size=perms).astype(np.uint64)
    b = rng.integers(0, MERSENNE, size=perms).astype(np.uint64)
    sig = np.empty((len(sets), perms), dtype=np.uint64)
    for i, s in enumerate(sets):
        h = (a[None, :] * s[:, None] + b[None, :]) % MERSENNE
        sig[i] = h.min(axis=0)
    return sig


def candidates(sig: np.ndarray, bands: int) -> set[tuple[int, int]]:
    """Pairs agreeing on at least one band, which is what makes this tractable.

    Comparing all pairs of 128,000 documents is eight billion comparisons.
    Banding reduces it to the pairs that already collide somewhere."""
    rows = sig.shape[1] // bands
    out: set[tuple[int, int]] = set()
    for band in range(bands):
        block = sig[:, band * rows:(band + 1) * rows]
        keys = [bytes(r) for r in np.ascontiguousarray(block).view(np.uint8)
                .reshape(len(block), -1)]
        buckets: dict[bytes, list[int]] = {}
        for i, k in enumerate(keys):
            buckets.setdefault(k, []).append(i)
        for members in buckets.values():
            if 1 < len(members) <= 50:
                out.update(itertools.combinations(sorted(members), 2))
    return out


def jaccard(x: np.ndarray, y: np.ndarray) -> float:
    inter = np.intersect1d(x, y, assume_unique=True).size
    return inter / (x.size + y.size - inter)


def main(width: int, perms: int, bands: int, threshold: float) -> None:
    rng = np.random.default_rng(0)
    texts, owner = [], []
    for name in SPLITS:
        split = read_jsonl(PROC / f"{name}.jsonl", name)
        texts.extend(split.text)
        owner.extend([name] * len(split.text))
        say(f"  {name:16s} {len(split.text):>7,d} rows")
    owner = np.array(owner)

    say(f"\nshingling {len(texts):,d} texts into word {width}-grams")
    sets = [shingles(t, width) for t in texts]

    say(f"minhashing, {perms} permutations in {bands} bands")
    sig = signatures(sets, perms, rng)

    pairs = candidates(sig, bands)
    say(f"{len(pairs):,d} candidate pairs to verify")

    confirmed = [(i, j, s) for i, j in pairs
                 if (s := jaccard(sets[i], sets[j])) >= threshold]
    say(f"{len(confirmed):,d} pairs at Jaccard >= {threshold}")

    within: dict[str, int] = {n: 0 for n in SPLITS}
    across: dict[str, int] = {}
    for i, j, _ in confirmed:
        if owner[i] == owner[j]:
            within[owner[i]] += 1
        else:
            key = " / ".join(sorted((owner[i], owner[j])))
            across[key] = across.get(key, 0) + 1

    say("\nwithin a split")
    for name in SPLITS:
        n = int((owner == name).sum())
        say(f"  {name:16s} {within[name]:>6,d} pairs   "
            f"{within[name] / n:.4%} of its rows")

    say("\nacross splits")
    if across:
        for key, n in sorted(across.items(), key=lambda kv: -kv[1]):
            say(f"  {key:34s} {n:>6,d} pairs")
    else:
        say("  none")

    # Pairs overstate the exposure: one story refiled four times is six pairs
    # but four rows. What bounds the effect is how many rows are touched.
    touched: dict[str, set[int]] = {n: set() for n in SPLITS}
    for i, j, _ in confirmed:
        if owner[i] != owner[j]:
            touched[owner[i]].add(i)
            touched[owner[j]].add(j)
    say("\nrows with a near-duplicate in another split")
    for name in SPLITS:
        n = int((owner == name).sum())
        say(f"  {name:16s} {len(touched[name]):>6,d} rows   "
            f"{len(touched[name]) / n:.4%}")

    worst = sorted(confirmed, key=lambda p: -p[2])[:5]
    out = {
        "shingle_width": width, "permutations": perms, "bands": bands,
        "threshold": threshold,
        "rows": {n: int((owner == n).sum()) for n in SPLITS},
        "candidate_pairs": len(pairs),
        "confirmed_pairs": len(confirmed),
        "within_split": within,
        "across_splits": across,
        "rows_touched_across_splits": {n: len(touched[n]) for n in SPLITS},
        "examples": [{"jaccard": round(s, 4),
                      "splits": [owner[i], owner[j]],
                      "a": texts[i][:200], "b": texts[j][:200]}
                     for i, j, s in worst],
    }
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / "near_duplicates.json").write_text(json.dumps(out, indent=2))
    say(f"\nwrote {RAW}/near_duplicates.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--width", type=int, default=5)
    ap.add_argument("--permutations", type=int, default=128)
    ap.add_argument("--bands", type=int, default=32)
    ap.add_argument("--threshold", type=float, default=0.8)
    a = ap.parse_args()
    main(a.width, a.permutations, a.bands, a.threshold)
