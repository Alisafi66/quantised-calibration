# Measure inference latency and remedy overhead on an Android device, from Windows.
#
# The same measurement as run_benchmark.sh, for the machine the phone is
# plugged into. The arm64 binary is committed, so nothing is compiled here.
#
#   $env:TEMPERATURE="1.37"; $env:QHAT="0.90"
#   .\device\run_benchmark.ps1 -Models models\balanced_seed0
[CmdletBinding()]
param(
  [string]$Models = "models\balanced_seed0",
  [string]$Out = "",
  [switch]$Force
)
$ErrorActionPreference = "Stop"

function Find-Adb {
  if ($env:ADB -and (Test-Path $env:ADB)) { return $env:ADB }
  $candidates = @(
    "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe",
    "$env:USERPROFILE\AppData\Local\Android\Sdk\platform-tools\adb.exe",
    "$env:ProgramFiles\Android\platform-tools\adb.exe",
    "$env:USERPROFILE\platform-tools\adb.exe"
  )
  foreach ($c in $candidates) { if (Test-Path $c) { return $c } }
  $onPath = Get-Command adb.exe -ErrorAction SilentlyContinue
  if ($onPath) { return $onPath.Source }
  throw "adb.exe not found. Install Google's platform-tools and set `$env:ADB to its path."
}

$Adb = Find-Adb
$Remote = "/data/local/tmp/qcal"
$Temperature = if ($env:TEMPERATURE) { $env:TEMPERATURE } else { "1.37" }
$Qhat = if ($env:QHAT) { $env:QHAT } else { "0.90" }

function Prop([string]$name) { (& $Adb shell getprop $name).Trim() }
function BatteryTemp {
  $line = (& $Adb shell dumpsys battery) -split "`n" | Where-Object { $_ -match "temperature" }
  if ($line) { [int](($line -split ":")[1].Trim()) } else { -1 }
}

$state = & $Adb get-state 2>$null
if ($LASTEXITCODE -ne 0) {
  throw "no device: enable USB debugging, connect it, and accept the prompt on the phone."
}

foreach ($m in @("fp32", "int8", "int4")) {
  $p = Join-Path $Models "$m.onnx"
  if (-not (Test-Path $p)) { throw "missing $p" }
}
if (-not (Test-Path "device\bench")) { throw "missing device\bench" }
if (-not (Test-Path "device\ort\lib\libonnxruntime.so")) {
  throw "missing device\ort\lib\libonnxruntime.so. See device/README.md for the one-line fetch."
}

# The output is named after the device rather than defaulting to one file.
# results/device/latency.json holds the tablet run the dissertation quotes, and
# a second handset writing to that name would destroy it silently.
$ModelName = Prop "ro.product.model"
if (-not $Out) {
  $slug = ($ModelName.ToLower() -replace "[^a-z0-9_-]", "_")
  $Out = "results\device\latency_$slug.json"
}
if ((Test-Path $Out) -and (-not $Force)) {
  throw "$Out already exists. Pass -Out with another path, or -Force to replace it."
}

& $Adb shell "mkdir -p $Remote" | Out-Null
& $Adb push device\bench "$Remote/" | Out-Null
& $Adb push device\ort\lib\libonnxruntime.so "$Remote/" | Out-Null
& $Adb shell "chmod 755 $Remote/bench" | Out-Null
foreach ($m in @("fp32", "int8", "int4")) {
  Write-Host "pushing $m.onnx"
  & $Adb push (Join-Path $Models "$m.onnx") "$Remote/" | Out-Null
}

$start = BatteryTemp
Write-Host "device: $ModelName"
Write-Host ("device temperature before: {0:N1} C" -f ($start / 10))

$cmd = "cd $Remote && LD_LIBRARY_PATH=. ./bench " +
       "--iters 200 --warmup 20 --rounds 5 --batch 1 --threads 1 " +
       "--temperature $Temperature --qhat $Qhat " +
       "fp32=fp32.onnx int8=int8.onnx int4=int4.onnx " +
       "int8_temperature=int8.onnx,temperature int8_conformal=int8.onnx,conformal"
$raw = (& $Adb shell $cmd) -join "`n"
$end = BatteryTemp
Write-Host ("device temperature after:  {0:N1} C" -f ($end / 10))

$data = $raw | ConvertFrom-Json
$data | Add-Member -NotePropertyName device -NotePropertyValue ([ordered]@{
  model                = ((Prop "ro.product.manufacturer") + " " + $ModelName).Trim()
  soc                  = $(if (Prop "ro.board.platform") { Prop "ro.board.platform" } else { "unknown" })
  android              = (Prop "ro.build.version.release") + " (API " + (Prop "ro.build.version.sdk") + ")"
  power                = "mains, USB connected"
  temperature_c_before = [math]::Round($start / 10, 1)
  temperature_c_after  = [math]::Round($end / 10, 1)
})

$base = $data.conditions.int8.p50_ms
if ($base) {
  $overhead = [ordered]@{}
  foreach ($p in $data.conditions.PSObject.Properties) {
    if ($p.Value.remedy -and $p.Value.remedy -ne "none") {
      $overhead[$p.Name] = [ordered]@{
        p50_ms               = $p.Value.p50_ms
        ratio_against_int8   = [math]::Round($p.Value.p50_ms / $base, 4)
        added_ms             = [math]::Round($p.Value.p50_ms - $base, 4)
      }
    }
  }
  $data | Add-Member -NotePropertyName remedy_overhead -NotePropertyValue $overhead
}

New-Item -ItemType Directory -Force -Path (Split-Path $Out) | Out-Null
$data | ConvertTo-Json -Depth 8 | Set-Content -Path $Out -Encoding utf8
Write-Host "written $Out"
if ($data.remedy_overhead) {
  foreach ($p in $data.remedy_overhead.PSObject.Properties) {
    "{0,-20} {1,8:N3} ms  {2:N4}x  {3,+0:N3} ms" -f `
      $p.Name, $p.Value.p50_ms, $p.Value.ratio_against_int8, $p.Value.added_ms | Write-Host
  }
}
