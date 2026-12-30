# iOS benchmark harness

The same measurement as the Android harness, on an iPhone. `bench.cpp` and
`decide.h` are compiled from the repository root unchanged, so a difference
between the two platforms cannot be a difference between two implementations
of the benchmark.

The app is apparatus, not a product: one screen, a Run button, and a JSON file
written to its Documents directory.

## What differs from Android, and why it must be reported

| | Android | iOS |
|---|---|---|
| Deployment | `adb push` | the app's Documents container |
| Thermal reading | `dumpsys battery`, degrees | `ProcessInfo.thermalState`, four levels |
| Peak memory | `/proc/self/status`, `VmHWM` | `task_info`, `resident_size_max` |

The thermal difference is the one that matters for the write-up. iOS exposes
no battery temperature, so drift cannot be quantified the way it is on the
tablet. What controls thermal confounding is the round-robin interleaving of
conditions across five rounds, and that is identical on both platforms, so the
comparison stands; the coarser reading is a limitation of the record, not of
the design.

Peak memory is the same quantity under a different name: both report the
high-water mark of resident set size.

## Build

The runtime is fetched rather than committed, at the version the Android
harness links against.

```bash
./device/ios/fetch_ort.sh
```

The Xcode project is generated from `project.yml` and committed, so XcodeGen
is needed only to change it.

```bash
cd device/ios && xcodegen generate
```

Confirm it compiles for a real device without signing anything:

```bash
xcodebuild -project device/ios/OrtBench.xcodeproj -scheme OrtBench \
  -sdk iphoneos -destination 'generic/platform=iOS' \
  -configuration Release build CODE_SIGNING_ALLOWED=NO
```

To install on a handset, open the project in Xcode, set the signing team on
the OrtBench target, and run. A free Apple ID provisions for seven days,
which is long enough for a measurement run.

## Running

One command does the whole measurement, which keeps the run reproducible
rather than depending on a finger on a button:

```bash
./device/ios/run_on_device.sh models/balanced_seed0
```

It builds, installs, copies the graphs, launches with `--autorun`, and brings
`latency_<model>.json` back into `results/device/`. Everything below is what
it does, for when a step needs doing by hand.

The app reads `fp32.onnx`, `int8.onnx` and `int4.onnx` from its Documents
directory and refuses to run until all three are there. They are not bundled:
at 256, 133 and 116 MB they would make a half-gigabyte app and a slow build.

```bash
xcrun devicectl list devices
```

```bash
xcrun devicectl device copy to --device <device-id> \
  --domain-type appDataContainer --domain-identifier com.alisafi.ortbench \
  --source models/balanced_seed0/fp32.onnx --destination Documents/fp32.onnx
```

Repeat for `int8.onnx` and `int4.onnx`. `UIFileSharingEnabled` is set, so the
files can also be dragged into the app's folder in Finder.

Press Run. The app performs the same five conditions as the shell script,
interleaved identically, and writes `latency_<model>.json` to Documents with
the device profile and both thermal readings attached. Retrieve it the same
way, with `copy from`.

The idle timer is disabled while the app is open, because a screen lock
mid-run would change the thermal and scheduling conditions it is measuring.
