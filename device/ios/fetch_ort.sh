#!/usr/bin/env bash
# The ONNX Runtime iOS framework, fetched rather than committed, at the same
# version the Android harness links against so that the two platforms run one
# runtime and a difference between them cannot be a difference of version.
#
# Taken from the NuGet package rather than from the CocoaPods archive. Both
# carry the same build, but as of December 2026 `download.onnxruntime.ai`
# presents a certificate whose only subject name is `*.azureedge.net`, so no
# correct TLS client can verify it.
set -euo pipefail

V="${1:-1.20.0}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="$HERE/ort"

if [ -d "$DEST/onnxruntime.xcframework" ]; then
  echo "already present: $DEST/onnxruntime.xcframework ($(cat "$DEST/VERSION"))"
  exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "fetching Microsoft.ML.OnnxRuntime $V from nuget.org"
curl -sSLf --max-time 600 -o "$TMP/ort.nupkg" \
  "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$V/microsoft.ml.onnxruntime.$V.nupkg"

unzip -oq "$TMP/ort.nupkg" "runtimes/ios/native/onnxruntime.xcframework.zip" -d "$TMP"
unzip -oq "$TMP/runtimes/ios/native/onnxruntime.xcframework.zip" -d "$TMP/fw"

mkdir -p "$DEST"
cp -R "$TMP/fw/onnxruntime.xcframework" "$DEST/"
echo "$V" > "$DEST/VERSION"

echo "wrote $DEST/onnxruntime.xcframework"
ls "$DEST/onnxruntime.xcframework"
