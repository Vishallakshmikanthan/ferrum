<#
.SYNOPSIS
  Owner-led end-to-end FERRUM live demo script (Phase P11-T02).
  Demonstrates:
    1. Hardware & CUDA Driver API probe (`ferrum doctor`)
    2. Offline pinned Safetensors inspection (`ferrum model inspect`)
    3. Offline local streaming generation (`ferrum run --stream`)
    4. Live loopback continuous-batching server (`ferrum serve`)
    5. Health/readiness/models/Prometheus metrics + multi-tenant prefix caching (`X-Ferrum-Tenant`)
    6. Official Python `openai` SDK streaming client (`python/client/ferrum_client.py --smoke-test`)
    7. Live concurrent SSE benchmark (`ferrum bench`)
    8. Post-drain zero-KV-leak verification (`ferrum_kv_blocks_allocated 0`) and clean shutdown.
#>
param(
    [string]$ModelDir = "models/qwen2.5-0.5b-instruct",
    [string]$Backend = "auto",
    [string]$DType = "auto",
    [int]$Port = 18090,
    [string]$PythonExe = "py"
)

$ErrorActionPreference = "Stop"
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"

if (-not (Test-Path (Join-Path $ModelDir "model.safetensors"))) {
    throw "Local model not found at '$ModelDir'. Fetch pinned Qwen2.5-0.5B-Instruct first (see docs/INSTALL.md)."
}

$ferrumExe = ".\target\release\ferrum.exe"
if (-not (Test-Path $ferrumExe)) {
    Write-Host "=== Building release ferrum CLI ==="
    cargo build --release --locked -p ferrum-cli --features cuda
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
}

Write-Host "`n=== 1. Hardware & Driver API Probe (ferrum doctor) ==="
& $ferrumExe doctor
if ($LASTEXITCODE -ne 0) { throw "ferrum doctor failed" }

Write-Host "`n=== 2. Offline Model Inspection (zero network calls) ==="
& $ferrumExe model inspect $ModelDir
if ($LASTEXITCODE -ne 0) { throw "ferrum model inspect failed" }

Write-Host "`n=== 3. Offline Streaming Generation (ferrum run --stream) ==="
& $ferrumExe run --model $ModelDir --backend $Backend --dtype $DType --prompt "Explain what a CUDA warp is in one concise sentence." --max-tokens 36 --temperature 0.0 --stream
if ($LASTEXITCODE -ne 0) { throw "ferrum run failed" }

$baseUrl = "http://127.0.0.1:$Port"
Write-Host "`n=== 4. Starting Continuous-Batching Server ($baseUrl) ==="
$proc = Start-Process -FilePath $ferrumExe -ArgumentList @(
    "serve", "--model", $ModelDir, "--host", "127.0.0.1", "--port", "$Port",
    "--backend", $Backend, "--dtype", $DType,
    "--block-size", "16", "--kv-blocks", "512",
    "--max-active", "8", "--max-batch-tokens", "256", "--prefill-chunk-size", "64"
) -PassThru -NoNewWindow

try {
    $ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        try {
            $resp = Invoke-WebRequest -Uri "$baseUrl/ready" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) { $ready = $true; break }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    if (-not $ready) { throw "ferrum serve did not become ready within 30s" }

    Write-Host "`n=== 5. Liveness, Readiness & Models ==="
    & curl.exe -sf "$baseUrl/health"; Write-Host ""
    & curl.exe -sf "$baseUrl/ready"; Write-Host ""
    & curl.exe -sf "$baseUrl/v1/models"; Write-Host ""

    Write-Host "`n=== 6. Python Official OpenAI SDK Streaming & Validation Suite ==="
    if ($PythonExe -eq "py") {
        & py -3.13 python/client/ferrum_client.py --url $baseUrl --smoke-test
    } else {
        & $PythonExe python/client/ferrum_client.py --url $baseUrl --smoke-test
    }
    if ($LASTEXITCODE -ne 0) { throw "Python OpenAI SDK smoke test failed" }

    Write-Host "`n=== 7. Concurrent HTTP/SSE Benchmark Sweep (C = 1, 2, 4) ==="
    & $ferrumExe bench --url $baseUrl --model ferrum-local --concurrency 1,2,4 --requests-per-level 4 --max-tokens 24
    if ($LASTEXITCODE -ne 0) { throw "ferrum bench failed" }

    Start-Sleep -Milliseconds 250
    Write-Host "`n=== 8. Post-Drain Prometheus Metrics & Zero-Leak Verification ==="
    $metricsText = (& curl.exe -sf "$baseUrl/metrics") -join "`n"
    $metricsText -split "`n" | Where-Object {
        $_ -match '^(ferrum_requests_total|ferrum_requests_succeeded|ferrum_active_requests|ferrum_kv_blocks_allocated|ferrum_kv_blocks_cached_evictable|ferrum_prefix_cache_block_hits_total|ferrum_scheduler_iterations_total)'
    } | ForEach-Object { Write-Host $_ }

    if ($metricsText -notmatch 'ferrum_kv_blocks_allocated 0') {
        throw "Expected ferrum_kv_blocks_allocated 0 after drain!"
    }
    if ($metricsText -notmatch 'ferrum_active_requests 0') {
        throw "Expected ferrum_active_requests 0 after drain!"
    }
}
finally {
    if ($proc -and -not $proc.HasExited) {
        Write-Host "`nStopping ferrum serve (PID $($proc.Id))..."
        Stop-Process -Id $proc.Id -Force
    }
}

Write-Host "`n=== FERRUM LIVE DEMO PASSED (0 KV LEAKS, 0 ACTIVE REQUESTS) ==="
