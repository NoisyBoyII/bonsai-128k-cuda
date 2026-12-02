@echo off
setlocal

set "SCRIPT_DIR=%~dp0"
set "MODEL_PATH=%BONSAI_MODEL%"

if "%MODEL_PATH%"=="" (
    if exist "%SCRIPT_DIR%..\..\models\Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf" (
        set "MODEL_PATH=%SCRIPT_DIR%..\..\models\Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf"
    ) else if exist "%SCRIPT_DIR%..\models\Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf" (
        set "MODEL_PATH=%SCRIPT_DIR%..\models\Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0-mtp.gguf"
    ) else if exist "%SCRIPT_DIR%..\..\models\Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0.gguf" (
        set "MODEL_PATH=%SCRIPT_DIR%..\..\models\Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0.gguf"
    )
)

if "%MODEL_PATH%"=="" (
    echo [ERROR] Could not find Ternary-Bonsai-2.5-27B-Uncensored model GGUF.
    echo Set BONSAI_MODEL or pass -ModelPath to start_bonsai_128k.ps1.
    pause
    exit /b 1
)

set "DRAFT_MAX=1"
echo %MODEL_PATH% | findstr /i "mtp" >nul
if errorlevel 1 set "DRAFT_MAX=0"
if not "%BONSAI_DRAFT_MAX%"=="" set "DRAFT_MAX=%BONSAI_DRAFT_MAX%"

echo Starting Bonsai 128K Server (Uncensored, native pq2_0m KV, DraftMax=%DRAFT_MAX%)...
echo Web UI: http://127.0.0.1:8080
powershell -NoExit -ExecutionPolicy Bypass -File "%SCRIPT_DIR%start_bonsai_128k.ps1" -ModelPath "%MODEL_PATH%" -DraftMax %DRAFT_MAX% %*
if errorlevel 1 pause
