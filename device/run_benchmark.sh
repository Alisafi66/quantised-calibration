#!/usr/bin/env bash
# Measure inference latency for each precision on an Android device, and what
# each remedy adds on top of it.
#
# Conditions are interleaved inside one process so that thermal drift affects
# all of them equally, and the device temperature is recorded either side of
# the run so that a drifting measurement can be identified rather than
# silently averaged in.
#
# The remedy conditions reuse the INT8 graph. What they add is arithmetic after
# inference, timed in place: temperature scaling divides the logits by a fitted
# scalar before the softmax, and split conformal prediction compares each class
# probability against the calibrated quantile. Plain INT8 performs the softmax
# and argmax a deployed classifier must do anyway, so the difference between
# the conditions is the remedy and nothing else.
#
# The device profile is read from the device rather than written here, because
# the same script now runs on more than one handset.
set -euo pipefail

ADB="${ADB:-$HOME/Library/Android/sdk/platform-tools/adb}"
REMOTE=/data/local/tmp/qcal
MODELS="${1:-models/balanced_seed0}"
TEMPERATURE="${TEMPERATURE:-1.37}"
QHAT="${QHAT:-0.90}"

prop() { "$ADB" shell getprop "$1" 2>/dev/null | tr -d '\r'; }
temp() { "$ADB" shell dumpsys battery 2>/dev/null | grep temperature | tr -d '\r ' | cut -d: -f2; }

if ! "$ADB" get-state >/dev/null 2>&1; then
  echo "no device: enable USB debugging, connect it, and authorise this host" >&2
  exit 1
fi

# The output is named after the device rather than defaulting to one file.
# `results/device/latency.json` holds the tablet run the dissertation quotes,
# and a second handset writing to that name would destroy it silently.
SLUG=$(prop ro.product.model | tr 'A-Z ' 'a-z_' | tr -cd 'a-z0-9_-')
OUT="${2:-results/device/latency_${SLUG:-unknown}.json}"
if [ -e "$OUT" ] && [ "${FORCE:-0}" != "1" ]; then
  echo "$OUT already exists. Pass a different path, or FORCE=1 to replace it." >&2
  exit 1
fi

for m in fp32 int8 int4 int8_dynamic; do
  [ -f "$MODELS/$m.onnx" ] || { echo "missing $MODELS/$m.onnx" >&2; exit 1; }
done

"$ADB" shell "mkdir -p $REMOTE"
"$ADB" push -q device/bench "$REMOTE/" >/dev/null
"$ADB" push -q device/ort/lib/libonnxruntime.so "$REMOTE/" >/dev/null
"$ADB" shell "chmod 755 $REMOTE/bench"
for m in fp32 int8 int4 int8_dynamic; do "$ADB" push -q "$MODELS/$m.onnx" "$REMOTE/" >/dev/null; done

MODEL_NAME=$(prop ro.product.model)
START=$(temp)
echo "device: $MODEL_NAME"
echo "device temperature before: $(echo "scale=1; $START/10" | bc) C"
RESULT=$("$ADB" shell "cd $REMOTE && LD_LIBRARY_PATH=. ./bench \
    --iters 200 --warmup 20 --rounds 5 --batch 1 --threads 1 \
    --temperature $TEMPERATURE --qhat $QHAT \
    fp32=fp32.onnx int8=int8.onnx int4=int4.onnx \
    int8_temperature=int8.onnx,temperature \
    int8_conformal=int8.onnx,conformal \
    int8_dynamic=int8_dynamic.onnx" | tr -d '\r')
END=$(temp)
echo "device temperature after:  $(echo "scale=1; $END/10" | bc) C"

mkdir -p "$(dirname "$OUT")"
MANUFACTURER=$(prop ro.product.manufacturer) \
MODEL="$MODEL_NAME" \
SOC=$(prop ro.board.platform) \
RELEASE=$(prop ro.build.version.release) \
SDK=$(prop ro.build.version.sdk) \
python3 - "$OUT" "$START" "$END" <<PY
import json, os, sys
out, start, end = sys.argv[1], int(sys.argv[2]) / 10, int(sys.argv[3]) / 10
data = json.loads('''$RESULT''')
data["device"] = {
    "model": f"{os.environ['MANUFACTURER']} {os.environ['MODEL']}".strip(),
    "soc": os.environ.get("SOC") or "unknown",
    "android": f"{os.environ['RELEASE']} (API {os.environ['SDK']})",
    "power": "mains, USB connected",
    "temperature_c_before": start,
    "temperature_c_after": end,
}
base = data["conditions"].get("int8", {}).get("p50_ms")
if base:
    data["remedy_overhead"] = {
        name: {"p50_ms": c["p50_ms"],
               "ratio_against_int8": round(c["p50_ms"] / base, 4),
               "added_ms": round(c["p50_ms"] - base, 4)}
        for name, c in data["conditions"].items()
        if c.get("remedy") not in (None, "none")
    }
open(out, "w").write(json.dumps(data, indent=2) + "\n")
print("written", out)
for name, v in data.get("remedy_overhead", {}).items():
    print(f"  {name:20s} {v['p50_ms']:8.3f} ms  "
          f"{v['ratio_against_int8']:.4f}x  {v['added_ms']:+.3f} ms")
PY
