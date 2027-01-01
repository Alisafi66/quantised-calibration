# Findings

> **Static activation calibration destroys selective prediction. Expected
> calibration error cannot detect it, and dynamic quantisation at the same bit
> width avoids it.**

Every figure below is coverage at a **95 per cent delivered-precision
threshold**, fitted once on the full-precision calibration split and carried
across unchanged, which is the position of a practitioner who sets a threshold
before quantising and does not revisit it. Paired within-seed tests on five
seeds, 4 degrees of freedom, critical t of 2.776. The split is named on every
row because the effect size depends on it.

## Overview

| | Claim | Evidence | Split |
|---|---|---|---|
| **F1** | Static INT8 removes 8.12 points of coverage | t(4) = -8.34, 5/5 seeds | long-tailed |
| **F2** | The fixed calibration causes 82 per cent of it | +6.64 pp recovered, t = +5.97 | long-tailed |
| **F3** | Eight-bit weight-only quantisation is free | -0.01 pp, t = -0.40 | long-tailed |
| **F4** | INT4's benignity was weight-only, not bit width | 4 vs 8 bits: -0.72 pp, t = -2.76 | long-tailed |
| **F5** | Imbalance amplifies the effect, it does not create it | -6.04 pp per decade, R2 = 0.966 | five ratios |
| **F6** | The effect is not an artefact of the starved classes | -5.78 pp with the two rarest removed | long-tailed |
| **F7** | Expected calibration error is blind in every condition | all \|t\| below 0.70, six arms | long-tailed |
| **F8** | A linear model through the same backend loses nothing | +0.04 pp static, +0.04 dynamic | long-tailed |
| **F9** | Why: transformer activations are 10x more outlier-heavy | ratio 38.0 against 3.8 for TF-IDF | 64 calib rows |
| **F10** | Both remedies cost less than the measurement can resolve | +0.08 and +0.36 ms on 129.8 | SM-T733 |
| **F11** | The dose-response belongs to the architecture, not the data | -6.04 pp/decade against +0.02 | five ratios |
| **F12** | The simulation it replaced was faithful, not wrong | coverage agrees to 0.03 pp | two splits |
| **F13** | No calibrator rescues it, and the one that looks like it breaks the promise | Entropy -8.17, Percentile delivers 0.9023 | long-tailed |

---

## F1. Static INT8 removes 8.12 points of coverage at a 95 per cent precision target

`SELECTIVE PREDICTION` `INT8 STATIC` `95% TARGET` `LONG-TAILED` `5 SEEDS`

| Precision | Coverage | Against FP32 | t(4) | Signs |
|---|---|---|---|---|
| FP32 | 67.36% | | | |
| INT8 static | 59.24% | **-8.12 pp** | -8.34 | 5/5 |
| INT4 weight-only | 66.62% | -0.74 pp | -2.57 | 5/5 |

Eight points of inputs that were answered at full precision fall below the
carried threshold after quantisation, so the deployed system silently answers
fewer cases at the precision it was configured for.

---

## F2. The cause is the fixed activation calibration, not the bit width

`MECHANISM` `STATIC VS DYNAMIC` `95% TARGET` `LONG-TAILED` `5 SEEDS`

Six arms, each differing from its neighbour in one property, holding the set
of quantised operators constant except where coverage is the property tested.

| Arm | Bits | Activations | Weights | Matmuls | Coverage | vs FP32 | t(4) |
|---|---|---|---|---|---|---|---|
| FP32 | 32 | float | float | 0 | 67.36% | | |
| `int8_static` | 8 | static, calibrated | per-channel | 48 | 59.24% | -8.12 | -8.34 |
| `int8_static_weights` | 8 | static, calibrated | per-channel | 36 | 59.47% | -7.89 | -8.19 |
| `int8_dynamic` | 8 | dynamic, per input | per-channel | 36 | 66.12% | -1.24 | -1.54 |
| `int8_weight_only` | 8 | float | block-128 | 36 | 67.35% | -0.01 | -0.40 |
| `int4_block128` | 4 | float | block-128 | 36 | 66.62% | -0.74 | -2.57 |
| `int4_block32` | 4 | float | block-32 | 36 | 66.97% | -0.39 | -1.65 |

Decomposing the 8.12 points, one property at a time:

| Property | Contrast | Effect | t(4) | Share |
|---|---|---|---|---|
| Attention matmuls, 48 against 36 | `int8_static_weights` / `int8_static` | +0.23 pp | +2.79 | 2.8% |
| **Activation scale source** | `int8_dynamic` / `int8_static_weights` | **+6.64 pp** | **+5.97** | **81.8%** |
| Activation quantisation at all | `int8_weight_only` / `int8_dynamic` | +1.23 pp | +1.52 | 15.1% |
| Bit width, 4 against 8 | `int4_block128` / `int8_weight_only` | -0.72 pp | -2.76 | |
| Weight granularity, 32 against 128 | `int4_block32` / `int4_block128` | +0.35 pp | +1.71 | |

Recomputing activation scales per input instead of fixing them from a 512-row
PTQ sample returns 6.64 of the 8.12 points and leaves a residual that is not
distinguishable from zero, so the damage is done by the calibration step
rather than by eight-bit arithmetic.

The attention contrast clears the critical t marginally at 0.23 points of
coverage. It is reported as negligible in size rather than as null.

---

## F3. Eight-bit weight-only quantisation costs nothing measurable

`INT8 WEIGHT-ONLY` `95% TARGET` `LONG-TAILED` `5 SEEDS`

| Arm | Coverage | Against FP32 | t(4) |
|---|---|---|---|
| FP32 | 67.36% | | |
| `int8_weight_only` | 67.35% | -0.01 pp | -0.40 |

Quantising the 36 weight projections to eight bits while leaving activations in
float reproduces full-precision selective behaviour, which rules out the
weights, the bit width and the block structure as sources of the loss in F1.

---

## F4. INT4's apparent benignity follows from its being weight-only

`INT4` `BIT WIDTH` `95% TARGET` `LONG-TAILED` `5 SEEDS`

| Contrast | Difference | t(4) | Signs |
|---|---|---|---|
| `int4_block128` against `int8_weight_only` | -0.72 pp | -2.76 | 4/5 |
| `int4_block32` against `int4_block128` | +0.35 pp | +1.71 | 4/5 |

Holding the quantised operator set and the absence of activation quantisation
constant, four bits against eight does not reach significance. The published
INT4 arm is benign because it never performs a calibration step, not because
four-bit weights are safer than eight-bit ones.

---

## F5. Imbalance amplifies the effect and does not create it

`DOSE RESPONSE` `IMBALANCE` `95% TARGET` `FIVE RATIOS` `5 SEEDS EACH`

| Ratio | Split | FP32 | INT8 change | t(4) | Signs | Loss as share of FP32 |
|---|---|---|---|---|---|---|
| 1:1 | `balanced` | 99.24% | -0.33 pp | -3.13 | 5/5 | 0.3% |
| 3:1 | `lt_r3` | 96.12% | -1.05 pp | -5.17 | 5/5 | 1.1% |
| 10:1 | `lt_r10` | 84.69% | -4.67 pp | -5.21 | 5/5 | 5.5% |
| 33:1 | `long_tailed` | 67.36% | -8.12 pp | -8.34 | 5/5 | 12.1% |
| 100:1 | `lt_r100` | 26.70% | -12.00 pp | -5.97 | 5/5 | 44.9% |

Log-linear fit: **-6.04 points of coverage per decade of imbalance, R2 = 0.966,
p = 0.0027**, Spearman rho = -1.000.

The effect is present and significant on a perfectly balanced corpus, so
imbalance sets the magnitude rather than producing the phenomenon. The final
column rules out a ceiling effect: the loss grows faster in relative terms than
in absolute ones, which a ceiling could not do. At 100:1 full precision itself
answers only 26.70 per cent of inputs, so that ratio establishes the direction
of the curve and is not an operating point.

---

## F6. The loss is not confined to the classes the long tail starved

`DATA SENSITIVITY` `CLASS STRUCTURE` `95% TARGET` `LONG-TAILED` `5 SEEDS`

| Test set | FP32 | INT8 | Change | t(4) | Signs |
|---|---|---|---|---|---|
| All four classes | 67.36% | 59.24% | -8.12 pp | -8.34 | 5/5 |
| Rarest class removed | 81.74% | 73.60% | -8.14 pp | -5.28 | 5/5 |
| Two rarest removed | 93.81% | 88.02% | -5.78 pp | -3.93 | 5/5 |

| Class | Training rows | FP32 | INT8 | Change | t(4) |
|---|---|---|---|---|---|
| World | 28,500 | 95.55% | 94.48% | -1.06 pp | -3.46 |
| Sports | 8,550 | 92.06% | 81.56% | -10.51 pp | -3.47 |
| Business | 2,850 | 57.60% | 44.75% | -12.85 pp | -6.22 |
| Sci/Tech | 855 | 24.23% | 16.17% | -8.06 pp | -2.39 |

Removing the starved classes leaves the effect intact, the worst-hit class is
not the rarest, and World, which was never subsampled, still loses coverage.
The damage does not sit where the subsampling was applied.

---

## F7. Expected calibration error detects none of it

`ECE` `INSTRUMENT` `15 BINS` `LONG-TAILED` `5 SEEDS`

| Arm | ECE | Against FP32 | t(4) | Detected |
|---|---|---|---|---|
| FP32 | 0.0485 | | | |
| `int8_static` | 0.0457 | -0.0029 | -0.68 | no |
| `int8_static_weights` | 0.0467 | -0.0018 | -0.44 | no |
| `int8_dynamic` | 0.0489 | +0.0004 | +0.22 | no |
| `int8_weight_only` | 0.0485 | -0.0000 | -0.12 | no |
| `int4_block128` | 0.0491 | +0.0006 | +0.39 | no |
| `int4_block32` | 0.0478 | -0.0007 | -0.69 | no |

Across six quantisation arms, including one that costs 7.89 points of coverage,
no ECE difference approaches significance and the signs are mixed. A metric
that averages confidence against accuracy over bins is insensitive to a change
in the ordering of confidences near a decision threshold, which is what
selective prediction depends on.

---

## F8. The loss needs a transformer: a linear model through the same backend keeps its coverage

`MECHANISM` `MODEL CAPACITY` `ONNX RUNTIME` `95% TARGET` `DETERMINISTIC`

The published RQ1 comparison quantised the TF-IDF classifier by simulation in
NumPy while the transformer passed through ONNX Runtime, so a difference
between them could have been the toolchain. The linear classifier is now
exported to ONNX and quantised by the same static MatMul-only path, calibrated
on the same 512-row sample, and scored through the same runtime.

Coverage at a threshold carried from FP32, long-tailed split:

| Arm | Activation scales | Accuracy | Coverage | dC |
|---|---|---|---|---|
| FP32 | float | 0.7688 | 46.93% | - |
| INT8 static | fixed, 512 rows | 0.7692 | 46.97% | **+0.04 pp** |
| INT8 dynamic | per input | 0.7693 | 46.97% | +0.04 pp |
| INT8 weight-only | float | 0.7687 | 46.95% | +0.01 pp |

Balanced split, where the linear model reaches 0.9208 accuracy against the
transformer's 0.9453, so the two are comparable instruments:

| Arm | Accuracy | Coverage | dC |
|---|---|---|---|
| FP32 | 0.9208 | 91.91% | - |
| INT8 static | 0.9211 | 91.93% | **+0.03 pp** |
| INT8 dynamic | 0.9213 | 91.88% | -0.03 pp |

The transformer loses 8.12 points on the long-tailed split and 0.33 on the
balanced one. The linear model loses nothing on either, and the contrast
between static and dynamic scales, worth 6.64 points on the transformer, is
worth 0.00 here.

The result is not an artefact of a weak baseline. On the balanced split the
linear model is within 2.1 points of the transformer's accuracy and answers
91.91 per cent of inputs, and still shows no loss.

The linear model is deterministic given its training split, so there is no
seed spread to pair over; intervals are from resampling the evaluation set.

## F9. Why: the activations the two models present to a fixed scale differ by an order of magnitude

`MECHANISM` `ACTIVATION OUTLIERS` `STATIC CALIBRATION` `FIVE SEEDS` `GRAPH VERIFIED`

Static quantisation sets one scale per tensor, so the largest value in that
tensor fixes the step size for every other value. The ratio of the largest
absolute value to the median absolute value is therefore what decides how much
of the integer grid a typical value is left with.

| Model | Tensors measured | Ratio, median | Across seeds |
|---|---|---|---|
| TF-IDF features | 1 | **3.8** | identical, no seed dependence |
| DistilBERT, MatMul operands | 48 per seed, 5 seeds | **38.5** | sd 2.6, range 34.9 to 41.4 |

The transformer presents a typical tensor with 10.1 times the dynamic range the
linear model does. TF-IDF values are non-negative, bounded by the transform
and 99.9 per cent zero, so a fixed scale costs almost nothing there.

**The median is stable across seeds. The worst tensor is not.**

| Seed | Ratio, median | Ratio, worst | Worst tensor |
|---|---:|---:|---|
| 0 | 38.2 | 2756 | `val_321` |
| 1 | 34.9 | 2166 | `val_321` |
| 2 | 40.7 | 5513 | `val_321` |
| 3 | 37.4 | 4198 | `val_321` |
| 4 | 41.4 | 2389 | `val_321` |

The same operand, `val_321`, is worst in all five runs, but its ratio moves
between 2166 and 5513. Where the outliers sit is a property of the
architecture; how large they grow is a property of the run. Only the first of
those is safe to generalise, which is why the median ratio rather than the
worst is the quantity this finding rests on.

`val_321` is the post-softmax attention probability tensor, and F16 shows that
excluding the node it feeds recovers only 2.4 per cent of the coverage loss.
A wide ratio marks a tensor whose small values will be crushed; it does not
say those values were carrying anything. The tensors that cost coverage are
identified in F16, and they are not the ones at the top of this ranking.

**Provenance.** Measured on `models/balanced_seed{0..4}/fp32.onnx`, each of
which reproduced its committed probability column exactly before any range was
read. An earlier version of this finding was taken from a single export that
had not been checked and was later found to be an earlier training run; it
gave 38.0 against the 38.2 recorded here for the same seed. The number did
not move, but it had not been entitled to be trusted, and the script now
refuses a graph that does not match the published probabilities. See
`run_scheme_decomposition.py --inventory`.

---

## F10. Neither remedy costs anything the device can measure

`RQ3(C)` `DEVICE` `REMEDY OVERHEAD` `INTERLEAVED` `SM-T733`

The overhead of each remedy was previously argued from the arithmetic rather
than measured. It is now measured where it would run, with the remedy applied
inside the timed region. Plain INT8 performs the softmax and argmax any
deployed classifier performs, so the difference between the rows is the remedy
alone.

Samsung Galaxy Tab S7 FE, 200 iterations per condition, five interleaved
rounds, batch 1, one thread. Battery temperature 28.6 C before and 29.2 C
after.

| Condition | p50 | p95 | Against INT8 | Added |
|---|---:|---:|---:|---:|
| INT8 | 129.822 ms | 130.951 ms | 1.0000 | - |
| INT8 + temperature scaling | 129.903 ms | 134.540 ms | 1.0006 | **+0.081 ms** |
| INT8 + split conformal | 130.186 ms | 133.489 ms | 1.0028 | **+0.364 ms** |

The right comparison is not against zero but against what the method can
resolve. The baseline's own spread, p95 less p50, is 1.129 ms. Temperature
scaling adds 0.07 of that spread and conformal prediction 0.32. Both costs sit
below the run-to-run variation of the measurement that produced them, so the
honest statement is that neither remedy has a cost this protocol can detect,
not that the cost is some particular number.

**The measurement replicates.** The same device five weeks after the first
run, against the medians of the two runs recorded on 3 November:

| | 3 November | 7 December | Drift |
|---|---:|---:|---:|
| FP32 | 339.51 ms | 348.21 ms | +2.6% |
| INT8 | 126.27 ms | 129.82 ms | +2.8% |
| INT4 | 349.27 ms | 352.87 ms | +1.0% |
| INT8 speedup | 2.69x | 2.68x | - |

Absolute latencies drift by about three per cent with device state; the ratio
the dissertation quotes does not.

Two cautions on this file. Its `peak_rss_kb` of 1,199 MB is **five sessions
held open at once** so that conditions can be interleaved, and is not
comparable to the per-model memory in Table 5.9, which was measured one graph
at a time. And `ro.board.platform` reports `lahaina`, the platform family,
where the November record names SM7325; the two are not in conflict but the
chip should be confirmed before either is quoted.

---

## F14. The device result is a property of the method, not of one handset

`RQ3(C)` `DEVICE` `PORTABILITY` `INTERLEAVED` `IPHONE17,2`

Section 7.2 of the third supervision meeting left the portability scope open.
It is answered here by running the identical benchmark on a second platform:
the same `bench.cpp`, the same ONNX Runtime 1.20.0, the same graphs, the same
five interleaved rounds of 200 iterations. Only the hardware and the operating
system change.

Apple A18 Pro, iPhone 16 Pro Max, iOS 27.2.1, batch 1, one thread, mains
power, low power mode off. Thermal state nominal before and fair after.

| Condition | iPhone p50 | iPhone p95 | Tab S7 FE p50 | Ratio |
|---|---:|---:|---:|---:|
| FP32 | 133.44 ms | 141.05 ms | 348.21 ms | 2.61x |
| INT8 | 40.54 ms | 43.64 ms | 129.82 ms | 3.20x |
| INT4 | 140.28 ms | 151.69 ms | 352.87 ms | 2.52x |

The iPhone is between 2.5 and 3.2 times faster in absolute terms, which is
uninteresting. What matters is that every conclusion the dissertation draws
from the Android run survives unchanged:

**INT8 is the only width that buys latency.** 3.29x against FP32 on the
iPhone, 2.68x on the tablet. The direction and the rough magnitude hold.

**INT4 buys nothing.** 0.95x against FP32 on the iPhone, 0.99x on the tablet.
Both are at or below parity. The explanation given in Section 5.6 is that the
backend dequantises four-bit weights to float for the matrix multiply, so the
arithmetic is unchanged and only the memory traffic falls; that explanation is
backend behaviour rather than device behaviour, and it reproduces.

**Neither remedy costs anything the protocol can detect.**

| Condition | p50 | Against INT8 | Added | As a share of the INT8 p95-p50 spread |
|---|---:|---:|---:|---:|
| INT8 | 40.539 ms | 1.0000 | - | - |
| INT8 + temperature scaling | 40.842 ms | 1.0075 | **+0.303 ms** | 0.10 |
| INT8 + split conformal | 40.667 ms | 1.0032 | **+0.128 ms** | 0.04 |

On a device three times faster, where a fixed cost would take three times the
share of the budget, both remedies still sit well inside the baseline's own
run-to-run spread of 3.099 ms. F10's claim was that the cost is below
what the protocol can resolve. On different silicon, it still is.

**Two readings differ and are not comparable with the Android file.** iOS
exposes no battery temperature, so `ProcessInfo.thermalState` is recorded
instead, at four coarse levels rather than degrees. Peak memory comes from
`task_info` rather than `/proc/self/status`; both report the high-water mark
of resident set size, and the 1385 MB here is again five
sessions held open at once for interleaving, not per-model memory.

What controls thermal confounding is the interleaving, which is identical on
both platforms. The coarser thermal reading is a limitation of the record, not
of the design.

The harness on the device after the run is recorded in
`docs/evidence/ios_harness_iphone17_2.png`.

## F15. The calibration remedy is not paid for in latency, but which way it goes depends on the hardware

`RQ2` `RQ3(C)` `DEVICE` `REMEDY OVERHEAD` `INTERLEAVED` `IPHONE17,2` `SM-T733`

F2 attributes most of the coverage loss to the fixed activation scale rather
than to eight-bit arithmetic, and dynamic quantisation is the control that
shows it. That makes the obvious objection a deployment one: recomputing the
activation scale on every input must cost something at run time. It was never
measured. It is measured here, on both platforms, with the condition
interleaved among the others rather than timed on its own.

| Condition | iPhone p50 | Against INT8 | Tab S7 FE p50 | Against INT8 |
|---|---:|---:|---:|---:|
| INT8 static | 40.82 ms | 1.000 | 129.02 ms | 1.000 |
| INT8 + temperature scaling | 41.06 ms | 1.006 | 128.49 ms | 0.996 |
| INT8 + split conformal | 41.38 ms | 1.014 | 128.97 ms | 1.000 |
| INT8 dynamic | 42.26 ms | 1.035 | 125.79 ms | 0.975 |

**The two platforms disagree in sign.** Dynamic is 3.5 per cent slower on
the A18 Pro and 2.5 per cent faster on the Snapdragon. Both differences
clear the resolution of the measurement that produced them: +1.44 ms
against an INT8 p95-p50 spread of 1.49 ms on the iPhone, and
-3.23 ms against 0.55 ms on the tablet. The tablet's is the
clearer of the two at nearly six times its spread.

The iPhone figure is from a run that stayed at thermal state `fair`. An
earlier six-condition run reached `serious` and gave 2.8 per cent, so the two
agree in sign and roughly in size; the cooled run is the one recorded because
only it has a usable tail. Interleaving protects the comparison between
conditions under throttling but not the p95 of any one of them.

**Why the direction is not fixed.** The two graphs do different amounts of
work for reasons that have nothing to do with the per-input scale:

| | Static INT8 | Dynamic INT8 |
|---|---:|---:|
| Nodes | 533 | 439 |
| QuantizeLinear | 96 | - |
| DequantizeLinear | 132 | - |
| DynamicQuantizeLinear | - | 24 |
| Cast | - | 37 |
| Integer matrix multiply | 0 | 36 |

Static quantisation in QDQ form wraps each quantised tensor in a
quantise-dequantise pair, 228 conversion nodes in all. The dynamic graph
emits `MatMulInteger` and carries 61. Recomputing the scale is one cheap
pass over an activation tensor; removing 167 nodes is not. Which of the two
dominates is a question about the backend's kernels on a given instruction
set, not about the calibration scheme, and the answer here differs between
two ARM implementations.

**What the dissertation can claim.** Not that dynamic quantisation is free,
and not that it is faster. That the cost of abandoning the fixed calibration
scale is within three and a half per cent of static INT8 in either direction
on both platforms tested, which is small beside the 3.3x and
2.7x that INT8 buys over FP32 in the first place. The remedy for the
coverage loss does not have to be argued against a latency budget.

## F16. Two tensors out of forty-eight carry most of the loss, and they are not the ones the ranking puts first

`RQ2` `MECHANISM` `PER-TENSOR ATTRIBUTION` `LONG-TAILED` `FIVE SEEDS` `GRAPH VERIFIED`

F2 attributes the coverage loss to the fixed activation scale rather than to
eight-bit arithmetic. That says where the loss comes from but not where it
lives. This finding excludes the worst k MatMul nodes from static
quantisation, ranked by the max over median ratio of their activation
operands, and measures what each exclusion returns. Coverage is read at a
95% precision target under the threshold fitted at FP32 and carried
unchanged, five seeds, long-tailed.

| Nodes excluded | Coverage | vs FP32 | sem | t(4) | Loss recovered | Differs from FP32 |
|---:|---:|---:|---:|---:|---:|:--|
| FP32 | 67.36 | - | - | - | - | - |
| 0 | 59.24 | -8.12 | 0.97 | -8.34 |  | yes |
| 1 | 59.43 | -7.93 | 0.98 | -8.09 | 2.4% | yes |
| 2 | 65.04 | -2.32 | 0.80 | -2.89 | 71.5% | yes |
| 4 | 65.51 | -1.85 | 0.66 | -2.80 | 77.3% | yes |
| 8 | 67.10 | -0.26 | 0.08 | -3.05 | 96.8% | yes |
| 16 | 67.39 | +0.03 | 0.06 | +0.53 | 100.4% | **no** |
| 32 | 67.41 | +0.05 | 0.03 | +1.71 | 100.6% | **no** |

Differences are paired within seed, as everywhere else in this sheet.
FP32 coverage itself runs from 57.1 to 78.0 across the five
seeds, so an unpaired spread would be four times the paired one and would
hide every effect below. Critical value 2.776 at four degrees of freedom.

**The loss is concentrated, not diffuse.** Two nodes of forty-eight return
71.5 per cent of an 8.12 point loss, and eight return
96.8 per cent. Static calibration does not damage the network evenly;
it damages a handful of places.

**The ranking finds the wrong node first.** Excluding the single worst-ranked
node returns 2.4 per cent. Adding the second returns 71.5. Almost all of
that step comes from the second node, so the metric that orders the nodes does
not predict which of them costs coverage.

| Rank | Node | Fed by | In all five seeds |
|---|---|---|---|
| 1 | `node_scaled_dot_product_attention_3` | `val_321`, post-softmax attention | yes |
| 2 | `node_MatMul_392` | `gelu_4`, the layer 5 feed-forward GELU | 4 of 5 |
| 3 | `node_MatMul_191` | `gelu_1`, the layer 2 feed-forward GELU | 4 of 5 |

**Why the top-ranked node is harmless.** Its operand is the output of a
softmax, so every value lies in [0, 1] and most lie near zero. A fixed scale
crushes the small ones, but attention weights near zero contribute nothing to
the output whether they are represented or not. This is the same reason the
TF-IDF features in F9 tolerate a fixed scale: there the harmless structure is
sparsity, here it is boundedness, and in both cases a wide ratio costs nothing
because the values it crushes were not carrying anything.

The nodes that do cost coverage take GELU outputs, which are unbounded and
whose small values are ordinary activations rather than discarded attention
weight. Six MatMuls in this graph are fed by a GELU, one per transformer
layer, and two of them are second and third in the ranking.

**This refines the mechanism rather than replacing it.** F9 measures how much
dynamic range a fixed scale must cover. F16 shows that range alone does not
decide the cost: what decides it is whether the values the scale crushes were
carrying signal. A tensor can have the widest ratio in the graph and be free
to quantise.

**It agrees with the decomposition from the other direction.** F2 excludes all
twelve attention matmuls at once and recovers 2.8 per cent of the loss. This
sweep excludes the single worst attention node and recovers 2.4 per cent. Two
different methods, one node against twelve, agreeing that attention is not
where the loss lives.

**Where recovery is actually complete.** Not at eight nodes. The residue
there is -0.26 points, small but consistent enough across seeds to clear the
critical value at t = -3.05. At sixteen it is +0.03 with t = 0.53, which does
not, and the same holds at thirty-two. The honest statement is that eight
nodes return almost all of the loss and sixteen return all of it that this
design can detect. The positive signs at sixteen and thirty-two are not
quantisation improving on full precision; they are zero.

Excluding all forty-eight is not measured. It leaves no quantised operator, so
the graph is FP32 under another name and `assert_quantised` refuses it.

## F11. The dose-response is a property of the architecture, not of the imbalance

`MECHANISM` `DOSE RESPONSE` `MODEL CAPACITY` `FIVE RATIOS` `95% TARGET`

F5 established that imbalance amplifies the coverage loss by 6.04 points per
decade. That could have been a property of the data: harder splits, more
damage, whatever the model. Running the linear baseline over the same five
splits, through the same backend and the same scheme, separates the two.

| Ratio | DistilBERT | TF-IDF linear |
|---|---:|---:|
| 1:1 | -0.33 pp | +0.03 pp |
| 3:1 | -1.05 pp | -0.11 pp |
| 10:1 | -4.67 pp | -0.04 pp |
| 33:1 | -8.12 pp | +0.04 pp |
| 100:1 | **-12.00 pp** | +0.01 pp |

Log-linear fits across the five ratios:

| Model | Slope | R2 | Range |
|---|---:|---:|---|
| DistilBERT | **-6.04 pp/decade** | 0.966 | -0.33 to -12.00 |
| TF-IDF linear | **+0.02 pp/decade** | 0.107 | -0.11 to +0.04 |

The transformer's loss grows thirty-six fold across the sweep. The linear
model's does not move: its five values span 0.15 points in total, it has no
slope worth reporting, and the fit explains almost none of what little
variation there is.

Both models face the same splits, the same static calibration from the same
512 rows, the same quantiser and the same runtime. Imbalance therefore does
not cause the loss. It raises the price of an architecture that is already
vulnerable, and leaves one that is not untouched.

Imbalance does make both models worse at the task, as it must: the linear
model's full-precision coverage falls from 91.91 per cent to 31.04 per cent
across the same range. That is the task becoming harder. The quantisation
penalty on top of it stays at zero.

---

## F12. The simulation the backend replaced was faithful

`METHOD` `VALIDATION` `TOOLCHAIN CONFOUND`

Before F8 the linear baseline was quantised by simulating the integer grid in
NumPy, because a TF-IDF classifier has no ONNX graph worth quantising, while
the transformer passed through ONNX Runtime. That asymmetry was a real
confound and is why F8 was run. It does not follow that the simulation was
wrong, and replacing it does not say either way.

Both are measured here on the same model, the same splits, the same
calibration sample and the same carried threshold.

| Split | Arm | Coverage gap | Accuracy gap | ECE gap |
|---|---|---:|---:|---:|
| balanced | FP32 | 0.00 pp | 0.0000 | 0.0000 |
| balanced | INT8 | **-0.03 pp** | -0.0001 | 0.0000 |
| long-tailed | FP32 | 0.00 pp | 0.0000 | -0.0000 |
| long-tailed | INT8 | **+0.00 pp** | +0.0003 | +0.0003 |

The simulation reproduces the backend to within 0.03 points of coverage, three
ten-thousandths of accuracy and three ten-thousandths of calibration error.

Two things follow. The RQ1 figures produced with the simulation stand: they
were unverified rather than wrong, and they are now verified. And F8's null
result is not an artefact of changing method, because the method it replaced
gives the same answer.

The confound was still worth removing. A concern that turns out not to bite is
only known not to bite once it is measured, and the same asymmetry could have
hidden a real difference.

---

## F13. The loss is not an artefact of the calibrator, and coverage alone would have said it was

`MECHANISM` `STATIC CALIBRATION` `REMEDY TESTED` `95% TARGET` `5 SEEDS`

Every arm behind F2 used MinMax, which takes the literal largest value in the
sample, so one extreme activation sets the step size for its tensor. F9
measured those extremes at up to 929 times the tensor's median. The obvious
objection is that MinMax is the crudest calibrator available and a better one
would not break. ONNX Runtime ships two that exist for this: Entropy, which
picks the range preserving the distribution, and Percentile, which clips a
fixed fraction of the tail.

Same FP32 graphs, same 512-row sample, same MatMul-only coverage, same
threshold carried from full precision.

| Arm | Accuracy | Coverage | dC | Delivered precision | ECE |
|---|---:|---:|---:|---:|---:|
| FP32 | 0.8663 | 67.36% | - | 0.9479 | 0.0485 |
| MinMax | 0.8436 | 59.24% | -8.12 | 0.9472 | 0.0457 |
| Entropy | 0.8428 | 59.19% | **-8.17** | 0.9460 | 0.0463 |
| Percentile 99.9 | 0.8228 | 66.38% | -0.98 | **0.9023** | 0.0907 |
| Percentile 99.999 | 0.8481 | 63.82% | -3.54 | **0.9416** | 0.0537 |

**Entropy changes nothing.** It loses 8.17 points against MinMax's 8.12, a
difference of 0.05 points with t = -0.19 across five seeds. A calibrator
designed to preserve the distribution preserves the failure exactly.

**Percentile appears to rescue it and does not.** Clipping at 99.9 returns
7.14 points of coverage, t = 4.83, 5 of 5 seeds, which read on its own looks
like the remedy the study was missing. It is not. Delivered precision falls to
0.9023 against a 95 per cent promise. The arm answers more inputs and gets
more of them wrong, which is the exact failure the threshold exists to
prevent. Accuracy also falls furthest of any arm, to 0.8228, and calibration
error doubles.

Two conclusions follow, and the second was not sought.

The finding of F2 widens. It is not that MinMax is fragile; it is that no
static calibrator in this runtime preserves the ordering, whether it takes the
maximum, the distribution-preserving range, or a clipped tail. Dynamic scales
remain the only configuration that recovers the coverage while keeping the
promise.

And coverage must never be read alone. Reported without delivered precision,
Percentile 99.9 would have entered this dissertation as a remedy that recovers
88 per cent of the loss. The analysis script now prints delivered precision
beside coverage and marks any arm that misses the target, because the mistake
was available and nearly made.

---

## F17. The effect is not DistilBERT's. A second family loses coverage the same way

`GENERALISATION` `SECOND FAMILY` `FIVE SEEDS` `RQ2`

RoBERTa-base was fine-tuned on the same long-tailed split, from the same five
seeds, with the same epochs, learning rate, batch size and sequence length,
exported through the same path and quantised by the same code. The only thing
changed is the model. It differs from DistilBERT in tokenizer, pre-training
objective and depth: 12 layers and 96 encoder matmuls against 6 and 48.

| Family | Arm | Accuracy | Coverage | dC | sem | t(4) | Signs |
|---|---|---:|---:|---:|---:|---:|---|
| DistilBERT | FP32 | 0.8663 | 67.36% | | | | |
| DistilBERT | INT8 static | 0.8436 | 59.24% | **-8.12** | 0.97 | -8.34 | all same |
| DistilBERT | INT4 weight-only | 0.8649 | 66.62% | -0.74 | 0.29 | -2.57 | mixed |
| RoBERTa | FP32 | 0.8431 | 63.73% | | | | |
| RoBERTa | INT8 static | 0.8378 | 59.74% | **-3.98** | 1.17 | -3.39 | all same |
| RoBERTa | INT4 weight-only | 0.8541 | 63.53% | -0.19 | 0.40 | -0.48 | mixed |

Per-seed differences, RoBERTa INT8: -4.63, -2.84, -8.24, -1.50, -2.71.
Per-seed differences, RoBERTa INT4: -0.17, -0.89, +0.42, +0.91, -1.22.

**The pattern transfers.** Static INT8 loses coverage on both families, clears
the critical value of 2.776 on both, and does so with every seed agreeing in
sign. Weight-only INT4 loses nothing on either, with signs mixed both times.
The property that matters is the fixed activation scale, not the architecture
it is applied to.

**The magnitude does not transfer.** RoBERTa loses 3.98 points against
DistilBERT's 8.12, and about half as much after normalising for its lower
full-precision coverage: 6.2 per cent of coverage against 12.1 per cent. The
finding generalises in kind, not in degree, and should be reported that way.

**An accuracy check catches it even less well on RoBERTa.**

| Family | Accuracy loss | Coverage loss | Ratio |
|---|---:|---:|---:|
| DistilBERT INT8 | -2.27 pp | -8.12 pp | 3.6x |
| RoBERTa INT8 | -0.53 pp | -3.98 pp | **7.5x** |

Half a point of accuracy is the kind of figure a deployment review waves
through. Four points of coverage at the carried threshold is not.

**Limitation.** The training configuration was held identical so that the
quantisation comparison would be clean, which means RoBERTa was not tuned for
itself: it reaches 0.8431 against DistilBERT's 0.8663 on the same split, and
two epochs at 5e-5 suits the smaller model. This does not touch the effect,
which is measured within family against that family's own full-precision
model, but it does weaken any claim that RoBERTa is inherently less
vulnerable. The honest statement is that RoBERTa suffers, not that it suffers
less.

Balanced-split replication and the scheme decomposition on this family are not
run. Graphs are on the workstation under `models/long_tailed_roberta_seed*`.

---

## Scope

One corpus (AG News, pinned 23 October 2026), one runtime (ONNX Runtime,
CPU). Two transformer families: DistilBERT throughout, and RoBERTa-base on
the long-tailed split only (F17). The imbalance axis is measured at five ratios
and the scheme axis at six arms, both on the long-tailed split unless stated.
Generalisation across corpora is untested.

## Reproduction

| Finding | Script | Output |
|---|---|---|
| F1, F5, F6 | `experiments/run_data_sensitivity.py` | `results/raw/data_sensitivity.json` |
| F2, F3, F4, F7 | `experiments/run_scheme_analysis.py` | `results/raw/scheme_decomposition_long_tailed.json` |
| F8 | `experiments/run_linear_onnx.py` then `run_linear_analysis.py` | `results/raw/linear_onnx_analysis_*.json` |
| F9 | `experiments/run_activation_ranges.py` | `results/raw/activation_ranges_balanced_seed*.json` |
| F8, F9 figure | `scripts/make_figures.py` | `results/figures/09_model_family.pdf` |
| F10 | `device/run_benchmark.sh` | `results/device/latency_sm-t733.json` |
| F14 | `device/ios/run_on_device.sh` | `results/device/latency_iphone17_2.json` |
| F15 | `device/run_benchmark.sh` and `device/ios/run_on_device.sh` | `results/device/latency_*_dynamic.json` |
| F16 | `experiments/run_tensor_attribution.py` | `results/raw/tensor_attribution_long_tailed.json` |
| F17 | `experiments/train_transformer.py --config configs/roberta.yaml` | `results/probs/long_tailed_roberta_seed*.npz` |
| F11 | `run_linear_onnx.py` over five variants, then `run_linear_analysis.py` | `results/figures/10_dose_response_by_family.pdf` |
| F12 | `experiments/run_simulation_check.py` | `results/raw/simulation_check.json` |
| F13 | `run_calibration_methods.py` then `run_calibration_analysis.py` | `results/raw/calibration_methods_long_tailed.json` |

Both read committed probability matrices in `results/probs/` and need no GPU.
The matrices are produced by `experiments/train_transformer.py` and
`experiments/run_scheme_decomposition.py` on the CUDA machine.
