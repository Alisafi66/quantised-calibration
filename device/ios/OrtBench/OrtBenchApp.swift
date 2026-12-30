import SwiftUI
import UIKit

// The iOS counterpart of device/run_benchmark.sh. It supplies what the shell
// script supplies on Android: the conditions, the thermal reading either side
// of the run, and the device profile attached to the result.
//
// iOS exposes no battery temperature, so ProcessInfo's thermal state stands in
// its place. It is four coarse levels rather than degrees and must be reported
// as such.

private let graphs = ["fp32.onnx", "int8.onnx", "int4.onnx", "int8_dynamic.onnx"]

private func documents() -> URL {
    FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
}

private func thermalState() -> String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal:  return "nominal"
    case .fair:     return "fair"
    case .serious:  return "serious"
    case .critical: return "critical"
    @unknown default: return "unknown"
    }
}

private func deviceProfile() -> [String: Any] {
    var name = systemInfoMachine()
    if name.isEmpty { name = "unknown" }
    return [
        "model": name,
        "system": "\(UIDevice.current.systemName) \(UIDevice.current.systemVersion)",
        "processors": ProcessInfo.processInfo.processorCount,
        "memory_mb": ProcessInfo.processInfo.physicalMemory / (1024 * 1024),
        "low_power_mode": ProcessInfo.processInfo.isLowPowerModeEnabled,
    ]
}

private func systemInfoMachine() -> String {
    var info = utsname()
    uname(&info)
    return withUnsafePointer(to: &info.machine) {
        $0.withMemoryRebound(to: CChar.self, capacity: 1) { String(cString: $0) }
    }
}

struct Settings {
    var iterations = 200
    var warmup = 20
    var rounds = 5
    var batch = 1
    var threads = 1
    var temperature = 1.37
    var qhat = 0.90
}

func runBenchmark(_ s: Settings) -> (ok: Bool, text: String, file: URL?) {
    let dir = documents()
    let missing = graphs.filter { !FileManager.default.fileExists(
        atPath: dir.appendingPathComponent($0).path) }
    guard missing.isEmpty else {
        return (false, "missing from Documents: \(missing.joined(separator: ", "))\n\n"
                + "Copy the graphs in over USB:\n"
                + "  xcrun devicectl device copy to --device <id> \\\n"
                + "    --source models/balanced_seed0/fp32.onnx \\\n"
                + "    --destination fp32.onnx --domain-type appDataContainer \\\n"
                + "    --domain-identifier <bundle-id>", nil)
    }

    func path(_ g: String) -> String { dir.appendingPathComponent(g).path }

    let before = thermalState()
    let args = [
        "--iters", "\(s.iterations)", "--warmup", "\(s.warmup)",
        "--rounds", "\(s.rounds)", "--batch", "\(s.batch)",
        "--threads", "\(s.threads)",
        "--temperature", "\(s.temperature)", "--qhat", "\(s.qhat)",
        "fp32=\(path("fp32.onnx"))",
        "int8=\(path("int8.onnx"))",
        "int4=\(path("int4.onnx"))",
        "int8_temperature=\(path("int8.onnx")),temperature",
        "int8_conformal=\(path("int8.onnx")),conformal",
        "int8_dynamic=\(path("int8_dynamic.onnx"))",
    ]
    let raw = BenchBridge.run(withArguments: args)
    let after = thermalState()

    guard let data = raw.data(using: .utf8),
          var body = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    else { return (false, raw, nil) }

    var profile = deviceProfile()
    profile["thermal_state_before"] = before
    profile["thermal_state_after"] = after
    profile["thermal_note"] =
        "iOS exposes no battery temperature; ProcessInfo.thermalState is four "
        + "coarse levels and is not comparable with the Android reading in degrees."
    body["device"] = profile

    if let conditions = body["conditions"] as? [String: Any],
       let int8 = (conditions["int8"] as? [String: Any])?["p50_ms"] as? Double {
        var overhead: [String: Any] = [:]
        for key in ["int8_temperature", "int8_conformal", "int8_dynamic"] {
            if let c = conditions[key] as? [String: Any],
               let p50 = c["p50_ms"] as? Double {
                overhead[key] = ["p50_ms": p50,
                                 "ratio_against_int8": p50 / int8,
                                 "added_ms": p50 - int8]
            }
        }
        body["remedy_overhead"] = overhead
    }

    let model = (profile["model"] as? String ?? "ios").lowercased()
    let out = dir.appendingPathComponent("latency_\(model).json")
    guard let pretty = try? JSONSerialization.data(
            withJSONObject: body, options: [.prettyPrinted, .sortedKeys]),
          (try? pretty.write(to: out)) != nil
    else { return (false, raw, nil) }

    return (true, String(data: pretty, encoding: .utf8) ?? raw, out)
}

struct ContentView: View {
    @State private var settings = Settings()
    @State private var output = ""
    @State private var running = false
    @State private var wrote: URL?

    private func start() {
        guard !running else { return }
        running = true
        output = "running, this takes a few minutes"
        DispatchQueue.global(qos: .userInitiated).async {
            let r = runBenchmark(settings)
            DispatchQueue.main.async {
                output = r.text
                wrote = r.file
                running = false
                print(r.text)
                if CommandLine.arguments.contains("--autorun") { exit(r.ok ? 0 : 1) }
            }
        }
    }

    var body: some View {
        NavigationStack {
            VStack(alignment: .leading, spacing: 12) {
                LabeledContent("Device", value: systemInfoMachine())
                LabeledContent("Thermal", value: thermalState())
                LabeledContent("Graphs in Documents",
                               value: graphs.filter {
                                   FileManager.default.fileExists(
                                       atPath: documents().appendingPathComponent($0).path)
                               }.joined(separator: ", "))

                Button(running ? "Running" : "Run benchmark") { start() }
                .buttonStyle(.borderedProminent)
                .disabled(running)

                if let wrote { Text("wrote \(wrote.lastPathComponent)").font(.footnote) }

                ScrollView {
                    Text(output).font(.system(.caption, design: .monospaced))
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .textSelection(.enabled)
                }
            }
            .padding()
            .navigationTitle("ORT bench")
            .onAppear {
                // devicectl passes trailing arguments through to the app, which
                // lets the whole measurement run from one command.
                if CommandLine.arguments.contains("--autorun") { start() }
            }
        }
    }
}

@main
struct OrtBenchApp: App {
    init() { UIApplication.shared.isIdleTimerDisabled = true }
    var body: some Scene { WindowGroup { ContentView() } }
}
