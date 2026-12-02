<#
.SYNOPSIS
    Benchmarks KV cache types (e.g. q4_0 vs pq2_0m) in isolated llama-bench invocations
    to avoid state_read_data cache mismatches across KV formats.
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$LlamaBenchExe,
    [Parameter(Mandatory = $true)]
    [string]$ModelPath,
    [int[]]$Depths = @(0, 32768),
    [string[]]$KvTypes = @("q4_0", "pq2_0m"),
    [string]$OverrideTensors = "token_embd\.weight=CPU",
    [int]$Batch = 512,
    [int]$Ubatch = 128
)

$ErrorActionPreference = "Stop"
$BinDir = Split-Path -Parent $LlamaBenchExe
$env:Path = "$BinDir;$env:Path"

foreach ($kv in $KvTypes) {
    Write-Host "`n=== Benchmarking -ctk $kv -ctv $kv (depths: $($Depths -join ',')) ===" -ForegroundColor Cyan
    $DepthArg = ($Depths -join ",")
    & $LlamaBenchExe `
        -m $ModelPath `
        -ngl 99 `
        -ot $OverrideTensors `
        -b $Batch `
        -ub $Ubatch `
        -lm none `
        -fa 1 `
        -ctk $kv `
        -ctv $kv `
        -p 512 `
        -n 128 `
        -d $DepthArg `
        -r 1 `
        --no-warmup `
        -o md
}
