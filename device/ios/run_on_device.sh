#!/usr/bin/env bash
# Build, install and run the benchmark on a connected iPhone, then bring the
# result back. The equivalent of device/run_benchmark.sh on Android.
#
# Signing needs an Apple ID in Xcode's Accounts settings. Adding one is the
# only step this script cannot do.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
GRAPHS="${1:-$ROOT/models/balanced_seed0}"
BUNDLE="com.alisafi.ortbench"

UDID="$(xcodebuild -project "$HERE/OrtBench.xcodeproj" -scheme OrtBench \
  -showdestinations 2>/dev/null \
  | grep -E "platform:iOS, arch" | head -1 | sed -E 's/.*id:([^,]+),.*/\1/')"
DEV="$(xcrun devicectl list devices 2>/dev/null \
  | awk '/connected/ {print $(NF-3)}' | head -1)"
[ -n "$UDID" ] && [ -n "$DEV" ] || { echo "no connected iPhone"; exit 1; }
echo "device $DEV ($UDID)"

for g in fp32 int8 int4; do
  [ -f "$GRAPHS/$g.onnx" ] || { echo "missing $GRAPHS/$g.onnx"; exit 1; }
done

echo "building"
xcodebuild -project "$HERE/OrtBench.xcodeproj" -scheme OrtBench \
  -configuration Release -destination "id=$UDID" \
  -derivedDataPath "$HERE/build" -allowProvisioningUpdates build \
  >/dev/null

APP="$HERE/build/Build/Products/Release-iphoneos/OrtBench.app"
echo "installing"
xcrun devicectl device install app --device "$DEV" "$APP" >/dev/null

echo "copying graphs, half a gigabyte over USB"
for g in fp32 int8 int4; do
  xcrun devicectl device copy to --device "$DEV" \
    --domain-type appDataContainer --domain-identifier "$BUNDLE" \
    --source "$GRAPHS/$g.onnx" --destination "Documents/$g.onnx" >/dev/null
  echo "  $g.onnx"
done

echo "running"
xcrun devicectl device process launch --device "$DEV" --console \
  --terminate-existing "$BUNDLE" --autorun

mkdir -p "$ROOT/results/device"
xcrun devicectl device info details --device "$DEV" >/dev/null 2>&1 || true
for f in $(xcrun devicectl device info files --device "$DEV" \
            --domain-type appDataContainer --domain-identifier "$BUNDLE" \
            --username mobile Documents 2>/dev/null \
          | grep -o 'latency_[^ ]*\.json' | sort -u); do
  xcrun devicectl device copy from --device "$DEV" \
    --domain-type appDataContainer --domain-identifier "$BUNDLE" \
    --source "Documents/$f" --destination "$ROOT/results/device/$f" >/dev/null
  echo "wrote results/device/$f"
done
