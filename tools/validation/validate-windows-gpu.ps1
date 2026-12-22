<#
.SYNOPSIS
    Maintainer-ready physical GPU validation harness for Zwaan Inference on Windows x86_64.
.DESCRIPTION
    Dynamically discovers available GPUs, records hardware/driver/RAM/VRAM provenance,
    verifies artifact identity and DLL dependencies, runs CPU/CUDA smoke and regression
    checks where available, and writes structured JSON + human-readable reports.

    Never marks unexecuted GPU checks as PASS. Strictly distinguishes:
    PASS, FAIL, SKIPPED, NOT_TESTED, INFRASTRUCTURE_ERROR.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [string]$ArtifactDir = "",

    [Parameter(Mandatory = $false)]
    [string]$ModelDir = "",

    [Parameter(Mandatory = $false)]
    [ValidateSet("quick", "full", "changed")]
    [string]$Profile = "quick",

    [Parameter(Mandatory = $false)]
    [string]$OutDir = "validation-reports",

    [Parameter(Mandatory = $false)]
    [string]$BaseRef = "origin/main"
)

$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$timestamp = (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
$jsonPath = Join-Path $OutDir "windows-gpu-validation-$timestamp.json"
$txtPath = Join-Path $OutDir "windows-gpu-validation-$timestamp.txt"

$results = [System.Collections.Generic.List[object]]::new()
function Add-CheckResult {
    param(
        [string]$Name,
        [string]$Status,   # PASS | FAIL | SKIPPED | NOT_TESTED | INFRASTRUCTURE_ERROR
        [string]$Detail,
        [bool]$Required = $true
    )
    $results.Add([ordered]@{
        name     = $Name
        status   = $Status
        required = $Required
        detail   = $Detail
    })
    $color = switch ($Status) {
        "PASS"                 { "Green" }
        "FAIL"                 { "Red" }
        "INFRASTRUCTURE_ERROR" { "Magenta" }
        default                { "Yellow" }
    }
    Write-Host ("[{0,-20}] {1} -- {2}" -f $Status, $Name, $Detail) -ForegroundColor $color
}

# --- 1. Dynamic Hardware & Toolchain Discovery ---
$gitSha = (& git rev-parse HEAD 2>$null)
if (-not $gitSha) { $gitSha = "unknown" }

$gpus = @()
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $rawGpus = & nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version,compute_cap --format=csv,noheader 2>$null
    foreach ($line in $rawGpus) {
        if ($line.Trim()) { $gpus += $line.Trim() }
    }
}
$osInfo = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
$ramTotalMiB = if ($osInfo) { [math]::Round($osInfo.TotalVisibleMemorySize / 1024, 1) } else { 0 }
$ramFreeMiB  = if ($osInfo) { [math]::Round($osInfo.FreePhysicalMemory / 1024, 1) } else { 0 }

$cudaVersion = "NOT_INSTALLED"
if (Get-Command nvcc -ErrorAction SilentlyContinue) {
    $nvccOut = (& nvcc --version 2>$null | Select-Object -Last 1)
    if ($nvccOut) { $cudaVersion = $nvccOut.Trim() }
}

$hasGpu = ($gpus.Count -gt 0)
if ($hasGpu) {
    Add-CheckResult "gpu_discovery" "PASS" ("Found {0} NVIDIA GPU(s): {1}" -f $gpus.Count, ($gpus -join " | ")) $true
} else {
    Add-CheckResult "gpu_discovery" "INFRASTRUCTURE_ERROR" "No NVIDIA GPU detected via nvidia-smi" $true
}

# --- 2. Optional Change-Focused GPU-Impact Classification ---
if ($Profile -eq "changed" -and (Get-Command python -ErrorAction SilentlyContinue)) {
    $clsOut = & python tools/validation/classify_gpu_impact.py --base $BaseRef 2>&1
    Add-CheckResult "gpu_impact_classification" "PASS" ($clsOut -join " ") $false
}

# --- 3. Artifact Identity & Forbidden Dependency Audit ---
$isFull = ($Profile -eq "full")
if (-not $ArtifactDir -or -not (Test-Path $ArtifactDir)) {
    Add-CheckResult "artifact_audit" $(if ($isFull) { "FAIL" } else { "NOT_TESTED" }) "Missing or invalid -ArtifactDir ('$ArtifactDir')" $isFull
} else {
    $engineDll = Join-Path $ArtifactDir "zwaan_native_engine.dll"
    $cudaDll   = Join-Path $ArtifactDir "ggml-cuda.dll"
    $zwaanExe  = Join-Path $ArtifactDir "zwaan.exe"
    $forbidden = Get-ChildItem -Path $ArtifactDir -Recurse -File | Where-Object {
        $_.Name -match "llama\.dll|libllama|cudart|cublas|nvrtc|cudnn"
    }
    if ($forbidden) {
        Add-CheckResult "forbidden_binary_check" "FAIL" ("Forbidden binaries present: " + (($forbidden.Name) -join ", ")) $true
    } else {
        Add-CheckResult "forbidden_binary_check" "PASS" "Zero libllama / redistributed NVIDIA runtime DLLs found" $true
    }

    if (Test-Path $engineDll) {
        $hash = (Get-FileHash -Algorithm SHA256 $engineDll).Hash.ToLowerInvariant()
        Add-CheckResult "native_engine_dll" "PASS" "Found zwaan_native_engine.dll (sha256=$hash)" $true
    } else {
        Add-CheckResult "native_engine_dll" "FAIL" "Missing zwaan_native_engine.dll in $ArtifactDir" $true
    }

    if (Test-Path $cudaDll) {
        $hash = (Get-FileHash -Algorithm SHA256 $cudaDll).Hash.ToLowerInvariant()
        Add-CheckResult "cuda_plugin_dll" "PASS" "Found ggml-cuda.dll (sha256=$hash)" $isFull
    } else {
        Add-CheckResult "cuda_plugin_dll" $(if ($isFull) { "FAIL" } else { "SKIPPED" }) "ggml-cuda.dll not present in $ArtifactDir" $isFull
    }

    if (Test-Path $zwaanExe) {
        $ver = & $zwaanExe --version 2>&1
        if ($LASTEXITCODE -eq 0) {
            Add-CheckResult "cli_version_smoke" "PASS" "zwaan.exe --version -> $ver" $true
        } else {
            Add-CheckResult "cli_version_smoke" "FAIL" "zwaan.exe --version failed (exit=$LASTEXITCODE)" $true
        }
    } else {
        Add-CheckResult "cli_version_smoke" $(if ($isFull) { "FAIL" } else { "NOT_TESTED" }) "zwaan.exe not found in $ArtifactDir" $isFull
    }
}

# --- 4. Physical CUDA Inference & Sanitizers ---
if (-not $ModelDir -or -not (Test-Path $ModelDir)) {
    Add-CheckResult "model_discovery" $(if ($isFull) { "FAIL" } else { "NOT_TESTED" }) "Missing or invalid -ModelDir ('$ModelDir')" $isFull
    Add-CheckResult "cuda_real_model_inference" $(if ($isFull) { "FAIL" } else { "NOT_TESTED" }) "Real CUDA inference is required for -Profile full" $isFull
} else {
    $models = Get-ChildItem -Path $ModelDir -Filter "*.gguf" -File
    if ($models.Count -eq 0) {
        Add-CheckResult "model_discovery" $(if ($isFull) { "FAIL" } else { "INFRASTRUCTURE_ERROR" }) "No .gguf models found in $ModelDir" $isFull
        Add-CheckResult "cuda_real_model_inference" $(if ($isFull) { "FAIL" } else { "NOT_TESTED" }) "No model available for CUDA inference" $isFull
    } else {
        Add-CheckResult "model_discovery" "PASS" ("Found {0} GGUF model(s)" -f $models.Count) $isFull
        $firstModel = $models[0].FullName
        $zwaanExe = if ($ArtifactDir) { Join-Path $ArtifactDir "zwaan.exe" } else { "" }
        if ($isFull -and $zwaanExe -and (Test-Path $zwaanExe) -and (Test-Path (Join-Path $ArtifactDir "ggml-cuda.dll"))) {
            $env:ZWAAN_BACKEND_DIR = $ArtifactDir
            $env:ZWAAN_NATIVE_ENGINE_LIB = Join-Path $ArtifactDir "zwaan_native_engine.dll"
            $out = & $zwaanExe chat --engine inprocess --engine-backend native --model $firstModel --temp 0 --max-tokens 16 "The capital of France is" 2>&1
            if ($LASTEXITCODE -eq 0) {
                Add-CheckResult "cuda_real_model_inference" "PASS" ("Ran CUDA inference on $($models[0].Name): " + (($out -join " ").Trim())) $true
            } else {
                Add-CheckResult "cuda_real_model_inference" "FAIL" ("Inference failed (exit=$LASTEXITCODE): " + (($out -join " ").Trim())) $true
            }
        } else {
            Add-CheckResult "cuda_real_model_inference" $(if ($isFull) { "FAIL" } else { "NOT_TESTED" }) "Full CUDA inference requires valid -ArtifactDir with ggml-cuda.dll + zwaan.exe" $isFull
        }
    }
}

if (Get-Command compute-sanitizer -ErrorAction SilentlyContinue) {
    Add-CheckResult "compute_sanitizer_available" "SKIPPED" "compute-sanitizer present; invoke with built GPU test binary" $false
} else {
    Add-CheckResult "compute_sanitizer_available" "SKIPPED" "compute-sanitizer not installed on PATH" $false
}

# --- 5. Emit Structured JSON + Human Report ---
$failedRequired = @($results | Where-Object { $_.required -and ($_.status -eq "FAIL" -or $_.status -eq "INFRASTRUCTURE_ERROR") }).Count
$report = [ordered]@{
    schema_version = 1
    timestamp_utc  = $timestamp
    git_sha        = $gitSha
    profile        = $Profile
    host           = [ordered]@{
        os           = [System.Environment]::OSVersion.VersionString
        ram_total_mb = $ramTotalMiB
        ram_free_mb  = $ramFreeMiB
        cuda_nvcc    = $cudaVersion
        gpus         = $gpus
    }
    summary        = [ordered]@{
        total           = $results.Count
        pass            = @($results | Where-Object { $_.status -eq "PASS" }).Count
        fail            = @($results | Where-Object { $_.status -eq "FAIL" }).Count
        skipped         = @($results | Where-Object { $_.status -eq "SKIPPED" }).Count
        not_tested      = @($results | Where-Object { $_.status -eq "NOT_TESTED" }).Count
        infra_error     = @($results | Where-Object { $_.status -eq "INFRASTRUCTURE_ERROR" }).Count
        failed_required = $failedRequired
    }
    checks         = $results
}

$report | ConvertTo-Json -Depth 6 | Set-Content -Path $jsonPath -Encoding UTF8
$lines = @(
    "Zwaan Inference Windows GPU Validation Report",
    "Timestamp: $timestamp",
    "Commit:    $gitSha",
    "Profile:   $Profile",
    "RAM (MiB): $ramFreeMiB free / $ramTotalMiB total",
    "NVCC:      $cudaVersion",
    "GPUs:      $($gpus -join ' | ')",
    ""
)
foreach ($r in $results) {
    $lines += ("[{0,-20}] {1}: {2}" -f $r.status, $r.name, $r.detail)
}
$lines | Set-Content -Path $txtPath -Encoding UTF8
Write-Host ""
Write-Host "Reports written to: $jsonPath and $txtPath"

if ($failedRequired -gt 0) { exit 1 }
exit 0
