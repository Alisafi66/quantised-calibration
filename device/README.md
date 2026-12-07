# On-device benchmark

Measures inference latency for each precision on an Android device through
ONNX Runtime, with conditions interleaved so that thermal drift affects them
equally.

## Running it from Windows

The phone may be plugged into the machine with the GPU rather than the one the
binary was built on. Nothing needs compiling there: the stripped arm64 binary
is committed, 773 KB, statically linked against libstdc++.

Two things that machine needs:

```powershell
# Google's platform-tools, for adb
Invoke-WebRequest https://dl.google.com/android/repository/platform-tools-latest-windows.zip -OutFile $env:TEMP\pt.zip
Expand-Archive $env:TEMP\pt.zip -DestinationPath $env:USERPROFILE -Force
$env:ADB = "$env:USERPROFILE\platform-tools\adb.exe"
```

```powershell
# the ONNX Runtime Android library, fetched from Maven rather than committed
$V = "1.20.0"
# saved as .zip because PowerShell 5.1's Expand-Archive refuses any other
# extension, although an .aar is a zip
Invoke-WebRequest "https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/$V/onnxruntime-android-$V.aar" -OutFile $env:TEMP\ort.zip
Expand-Archive -LiteralPath $env:TEMP\ort.zip -DestinationPath $env:TEMP\ortaar -Force
New-Item -ItemType Directory -Force device\ort\lib | Out-Null
Copy-Item $env:TEMP\ortaar\jni\arm64-v8a\libonnxruntime.so device\ort\lib\
```

Then, from the repository root:

```powershell
$env:TEMPERATURE="1.37"; $env:QHAT="0.90"
.\device\run_benchmark.ps1 -Models models\balanced_seed0
```

`run_benchmark.ps1` does what the shell script does and writes the same JSON,
including the `remedy_overhead` block. The runtime version must match the one
the binary was linked against, which is why it is pinned above.

## Building

The ONNX Runtime Android library is fetched from Maven rather than committed,
since it is 17 MB and versioned independently of this project.

```bash
V=1.20.0
curl -sLo /tmp/ort.aar \
  "https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/${V}/onnxruntime-android-${V}.aar"
unzip -oq /tmp/ort.aar -d /tmp/ortaar
mkdir -p device/ort/lib && cp -r /tmp/ortaar/headers device/ort/include
cp /tmp/ortaar/jni/arm64-v8a/libonnxruntime.so device/ort/lib/

NDK=$HOME/Library/Android/sdk/ndk/28.2.13676358
$NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android29-clang++ \
  -std=c++17 -O2 -fPIE -pie -static-libstdc++ \
  -Idevice -Idevice/ort/include -Ldevice/ort/lib -lonnxruntime \
  -Wl,-rpath,'$ORIGIN' -o device/bench device/bench.cpp
```

`-static-libstdc++` is required: a stock Android image has no `libc++_shared.so`
and the binary will not link on the device without it.

## Running

Enable USB debugging on the device, connect it, authorise the host, then:

```bash
./device/run_benchmark.sh models/balanced_seed0 results/device/latency.json
```

The script pushes the binary, the runtime and the three graphs, records the
battery temperature either side of the run, and writes the results with the
device profile attached. The profile is read from the device with `getprop`,
so the same script serves more than one handset without editing.

Latency depends on graph structure rather than on weight values, so one seed is
sufficient.

## Remedy overhead

RQ3(c) asks what each remedy costs where it would run. Two conditions reuse the
INT8 graph and add the remedy's arithmetic after inference, inside the timed
region:

| Condition | What it adds |
|---|---|
| `int8` | softmax and argmax, which any deployed classifier performs |
| `int8_temperature` | a division of every logit by the fitted scalar, before the softmax |
| `int8_conformal` | a comparison of every class probability against the calibrated quantile |

Because the plain INT8 condition already performs the decision, the difference
between the rows is the remedy and nothing else. The temperature and the
quantile change what is decided, never how much arithmetic it takes, so they
are parameters rather than fixed constants and the measured cost does not
depend on their values:

```bash
TEMPERATURE=1.37 QHAT=0.90 ./device/run_benchmark.sh models/balanced_seed0
```

The output is named after the device it ran on, for example
`results/device/latency_sm-t733.json`. The script refuses to overwrite an
existing file unless `FORCE=1` is set, because `results/device/latency.json`
holds the tablet run the dissertation quotes and a second handset writing to
that name would destroy it silently.

The script writes a `remedy_overhead` block giving each remedy's median
latency, its ratio against plain INT8 and the milliseconds it adds.

## Checking the arithmetic without a device

The decision is in `decide.h` so that it can be compiled on the host, where
`device/test_decide.cpp` checks it against its own definitions: that the
predicted class is the argmax, that temperature cannot change which class wins,
that a confident row yields a singleton conformal set and a uniform row yields
all four labels, and that subtracting the peak keeps large logits finite.

`tests/test_device_decide.py` runs that check with the rest of the suite and
skips when no host compiler is present. A benchmark that timed the wrong
arithmetic would report a plausible cost for an operation nobody performs.

## iOS

The same ONNX graphs run under onnxruntime-objc on iOS, but the harness here
is Android only: it depends on `adb` for deployment and on
`dumpsys battery` for the temperature either side of the run. An iPhone
measurement needs a small Xcode project embedding the three graphs, the same
interleaved loop, and a thermal reading from `ProcessInfo.thermalState`, which
is coarser than the battery temperature used here and should be reported as
such.
