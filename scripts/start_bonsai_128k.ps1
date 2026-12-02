<#
.SYNOPSIS
    Launches Ternary-Bonsai-2.5-27B at 128K context on 8 GB NVIDIA GPUs using the patched sm_86 pq2_0m build.
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$ModelPath,
    [string]$MmprojPath = "",
    [string]$BinDir = "",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8080,
    [int]$Context = 131072,
    [ValidateRange(0, 3)]
    [int]$DraftMax = 1,
    [int]$DraftWindow = 4096
)

$ErrorActionPreference = "Stop"
if (-not $BinDir) {
    $BinDir = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\build\prism-llamacpp\build-cuda-sm86\bin"))
}
$ServerExe = Join-Path $BinDir "llama-server.exe"
if (-not (Test-Path $ServerExe)) {
    throw "Missing $ServerExe. Run .\scripts\build_ggml_cuda.ps1 first."
}
if (-not (Test-Path $ModelPath)) {
    throw "Missing model file: $ModelPath"
}

$CudaBase = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
if (Test-Path $CudaBase) {
    $NewestCuda = Get-ChildItem $CudaBase -Directory | Sort-Object Name -Descending | Select-Object -First 1
    if ($NewestCuda) {
        $CudaBinX64 = Join-Path $NewestCuda.FullName "bin\x64"
        $CudaBin    = Join-Path $NewestCuda.FullName "bin"
        if (Test-Path $CudaBinX64) { $env:Path = "$CudaBinX64;$env:Path" }
        if (Test-Path $CudaBin)    { $env:Path = "$CudaBin;$env:Path" }
    }
}
$env:Path = "$BinDir;$env:Path"
Remove-Item Env:GGML_CUDA_FA_PREFILL_F16 -ErrorAction SilentlyContinue

$SrvArgs = @(
    "-m", $ModelPath,
    "--host", $HostAddr,
    "--port", "$Port",
    "-ngl", "99",
    "-fa", "on",
    "-c", "$Context",
    "-np", "1",
    "--no-warmup",
    "-ot", "token_embd\.weight=CPU",
    "-b", "256",
    "-ub", "64",
    "--load-mode", "none",
    "-ctk", "pq2_0m",
    "-ctv", "pq2_0m",
    "--temp", "1.0",
    "--top-p", "0.95",
    "--top-k", "20",
    "--min-p", "0",
    "--jinja"
)

if ($DraftMax -gt 0) {
    $SrvArgs += @(
        "-ctkd", "pq2_0m",
        "-ctvd", "pq2_0m",
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "$DraftMax",
        "--spec-draft-window", "$DraftWindow"
    )
}

if ($MmprojPath -and (Test-Path $MmprojPath)) {
    $SrvArgs += @("--mmproj", $MmprojPath, "--no-mmproj-offload")
}

Write-Host "[bonsai-128k-cuda] ctx=$Context, kv=pq2_0m (native MMA+Vec), draft-mtp=$DraftMax" -ForegroundColor Cyan
& $ServerExe @SrvArgs
exit $LASTEXITCODE
