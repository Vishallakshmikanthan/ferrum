<#
.SYNOPSIS
  One-command local FERRUM P04 smoke test: builds `ferrum`, starts `ferrum serve`
  on loopback, runs curl + official Python `openai` SDK checks + `ferrum bench`,
  and cleanly shuts down the server.
#>
param(
    [string]$ModelDir = "models/qwen2.5-0.5b-instruct",
    [string]$Backend = "auto",
    [string]$DType = "auto",
    [int]$Port = 18080,
    [string]$PythonExe = "C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\python.exe"
)

$ErrorActionPreference = "Stop"
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"

if (-not (Test-Path (Join-Path $ModelDir "model.safetensors"))) {
    throw "Local model not found at '$ModelDir'. Fetch pinned Qwen2.5-0.5B-Instruct first: ferrum model fetch Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775"
}

$ferrumExe = ".\target\release\ferrum.exe"
if (-not (Test-Path $ferrumExe)) {
    Write-Host "Building release ferrum CLI..."
    cargo build --release --locked -p ferrum-cli --features cuda
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
}

$baseUrl = "http://127.0.0.1:$Port"
Write-Host "Starting ferrum serve on $baseUrl (backend=$Backend, dtype=$DType)..."
$proc = Start-Process -FilePath $ferrumExe -ArgumentList @(
    "serve", "--model", $ModelDir, "--host", "127.0.0.1", "--port", "$Port",
    "--backend", $Backend, "--dtype", $DType
) -PassThru -NoNewWindow

try {
    $ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        try {
            $resp = Invoke-WebRequest -Uri "$baseUrl/ready" -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                $ready = $true
                break
            }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    if (-not $ready) { throw "ferrum serve did not become ready within 30s" }

    Write-Host "`n--- 1. curl.exe /health & /v1/models ---"
    & curl.exe -sf "$baseUrl/health"; Write-Host ""
    & curl.exe -sf "$baseUrl/v1/models"; Write-Host ""

    Write-Host "`n--- 2. Python official OpenAI SDK smoke test ---"
    & $PythonExe python/client/ferrum_client.py --url $baseUrl --smoke-test
    if ($LASTEXITCODE -ne 0) { throw "Python smoke test failed" }

    Write-Host "`n--- 3. ferrum bench quick sweep (concurrency 1,2) ---"
    & $ferrumExe bench --url $baseUrl --concurrency 1,2 --requests-per-level 2 --max-tokens 24
    if ($LASTEXITCODE -ne 0) { throw "ferrum bench failed" }
}
finally {
    if ($proc -and -not $proc.HasExited) {
        Write-Host "`nStopping ferrum serve (PID $($proc.Id))..."
        Stop-Process -Id $proc.Id -Force
    }
}
Write-Host "`nSMOKE TEST PASSED!"
