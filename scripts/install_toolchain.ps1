<#
.SYNOPSIS
    Installs CMake, Visual Studio 2022 Build Tools (C++ VCTools), and NVIDIA CUDA Toolkit via winget.
    Automatically self-elevates via UAC if launched from a standard PowerShell prompt.
#>
$ErrorActionPreference = "Stop"

$IsAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $IsAdmin) {
    Write-Host "Requesting Administrator elevation (UAC)..." -ForegroundColor Yellow
    $Proc = Start-Process -FilePath "powershell.exe" -ArgumentList @("-NoExit", "-ExecutionPolicy", "Bypass", "-File", "`"$PSCommandPath`"") -Verb RunAs -PassThru -Wait
    exit $Proc.ExitCode
}

Write-Host "Installing CMake..." -ForegroundColor Cyan
winget install --id Kitware.CMake --exact --accept-package-agreements --accept-source-agreements --silent

Write-Host "Installing Visual Studio 2022 Build Tools (Desktop C++ workload)..." -ForegroundColor Cyan
winget install --id Microsoft.VisualStudio.2022.BuildTools --exact --accept-package-agreements --accept-source-agreements --override "--wait --quiet --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"

Write-Host "Installing NVIDIA CUDA Toolkit..." -ForegroundColor Cyan
winget install --id Nvidia.CUDA --exact --accept-package-agreements --accept-source-agreements --silent

Write-Host "`nToolchain installation finished. You can close this window and continue." -ForegroundColor Green
