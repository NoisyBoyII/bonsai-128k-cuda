<#
.SYNOPSIS
    Clones PrismML-Eng/llama.cpp, applies the Ampere (sm_86) PQ2_0M MTP vector-FA patch,
    and builds ggml-cuda.dll with pq2_0m-pq2_0m enabled in GGML_CUDA_FA_QUANTS using Ninja + MSVC + CUDA.
#>
param(
    [string]$RepoUrl = "https://github.com/PrismML-Eng/llama.cpp.git",
    [string]$Commit = "HEAD",
    [string]$CudaArch = "86",
    [string]$FaQuants = "f16-f16;q8_0-q8_0;q4_0-q4_0;pq2_0m-pq2_0m",
    [string]$WorkDir = ""
)

$ErrorActionPreference = "Stop"
if (-not $WorkDir) {
    $WorkDir = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\build\prism-llamacpp"))
}

# Import MSVC x64 environment if cl.exe is not already active
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $VsWhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $VsWhere)) {
        throw "vswhere.exe not found. Run scripts\install_toolchain.ps1 first."
    }
    $VsPath = & $VsWhere -latest -products * -property installationPath
    $VcVars = Join-Path $VsPath "VC\Auxiliary\Build\vcvars64.bat"
    if (-not (Test-Path $VcVars)) {
        throw "vcvars64.bat not found at $VcVars"
    }
    Write-Host "Initializing MSVC x64 environment..." -ForegroundColor Cyan
    cmd /c "`"$VcVars`" >nul && set" | ForEach-Object {
        if ($_ -match '^([^=]+)=(.*)$') {
            Set-Item -Path "Env:$($Matches[1])" -Value $Matches[2]
        }
    }
}

# Auto-add CMake, Ninja, and CUDA Toolkit
$NinjaDir = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
if (Test-Path $NinjaDir) { $env:Path = "$NinjaDir;$env:Path" }
if (Test-Path "C:\Program Files\CMake\bin") { $env:Path = "C:\Program Files\CMake\bin;$env:Path" }

$CudaBase = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
if (Test-Path $CudaBase) {
    $NewestCuda = Get-ChildItem $CudaBase -Directory | Sort-Object Name -Descending | Select-Object -First 1
    if ($NewestCuda) {
        if (-not $env:CUDA_PATH) { $env:CUDA_PATH = $NewestCuda.FullName }
        $VerKey = "CUDA_PATH_" + ($NewestCuda.Name -replace '\.', '_' -replace '^v', 'V')
        if (-not (Test-Path "Env:$VerKey")) { Set-Item -Path "Env:$VerKey" -Value $NewestCuda.FullName }
        $env:Path = (Join-Path $NewestCuda.FullName "bin") + ";$env:Path"
    }
}

foreach ($tool in @("git", "cmake", "ninja", "cl", "nvcc")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Missing required build tool in PATH: $tool."
    }
}

if (-not (Test-Path $WorkDir)) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $WorkDir) | Out-Null
    Write-Host "Cloning $RepoUrl..." -ForegroundColor Cyan
    & git clone --depth 1 $RepoUrl $WorkDir
}

$PatchFiles = @(
    (Resolve-Path "$PSScriptRoot\..\patches\01-ampere-pq2-fa-vec.patch").Path,
    (Resolve-Path "$PSScriptRoot\..\patches\02-native-pq2-mma-prefill.patch").Path
)

Push-Location $WorkDir
try {
    if ($Commit -ne "HEAD") {
        & git fetch origin
        & git checkout $Commit
    }

    foreach ($PatchFile in $PatchFiles) {
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        & git apply --check $PatchFile 2>$null | Out-Null
        $canApply = ($LASTEXITCODE -eq 0)
        $ErrorActionPreference = $prevEap

        if ($canApply) {
            Write-Host "Applying patch: $(Split-Path -Leaf $PatchFile)" -ForegroundColor Cyan
            & git apply $PatchFile
            if ($LASTEXITCODE -ne 0) { throw "Failed to apply $PatchFile ($LASTEXITCODE)" }
        } else {
            Write-Host "Patch already applied or skipped cleanly: $(Split-Path -Leaf $PatchFile)" -ForegroundColor DarkGray
        }
    }

    $BuildDir = Join-Path $WorkDir "build-cuda-sm$CudaArch"
    if (Test-Path (Join-Path $BuildDir "CMakeCache.txt")) {
        Remove-Item $BuildDir -Recurse -Force
    }

    & cmake -G Ninja -B $BuildDir `
        -DCMAKE_BUILD_TYPE=Release `
        -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded `
        -DBUILD_SHARED_LIBS=ON `
        -DGGML_BACKEND_DL=ON `
        -DGGML_NATIVE=OFF `
        -DGGML_AVX2=ON `
        -DGGML_FMA=ON `
        -DGGML_F16C=ON `
        -DGGML_CUDA=ON `
        -DCMAKE_CUDA_ARCHITECTURES="$CudaArch" `
        -DGGML_CUDA_FA_QUANTS="$FaQuants" `
        -DLLAMA_OPENSSL=OFF `
        -DLLAMA_BUILD_TESTS=OFF `
        -DLLAMA_BUILD_EXAMPLES=OFF `
        -DLLAMA_BUILD_TOOLS=ON `
        -DLLAMA_BUILD_SERVER=ON
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)" }

    & cmake --build $BuildDir --target ggml-cuda llama-bench llama-completion llama-server
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed ($LASTEXITCODE)" }

    Write-Host "`nBuild finished. Artifacts in: $BuildDir\bin" -ForegroundColor Green
} finally {
    Pop-Location
}
