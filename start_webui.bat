@echo off
REM stateswap one-click launcher (Windows): supports both pre-built Release (stateswap.exe) and source checkout (.venv)
REM Env vars:
REM   STATESWAP_BACKEND        lightning (default) | fla
REM   STATESWAP_LIGHTNING_URL  e.g. http://127.0.0.1:8001 (connect to already running rwkv_lighting_cuda)
REM   STATESWAP_LIGHTNING_DIR  folder containing rwkv_lighting_cuda.exe (auto-spawn with STATESWAP_MODEL)
REM   STATESWAP_MODEL          BlinkDL .pth/.rwkvq (lightning) or HF dir (fla)
REM   STATESWAP_PORT           8000 (default)
cd /d "%~dp0"

set BACKEND=%STATESWAP_BACKEND%
if "%BACKEND%"=="" set BACKEND=lightning
set PORT=%STATESWAP_PORT%
if "%PORT%"=="" set PORT=8000

if exist stateswap.exe (
  set RUN_CMD=stateswap.exe serve
) else if exist .venv312\Scripts\python.exe (
  set RUN_CMD=.venv312\Scripts\python.exe -m stateswap.server
) else if exist .venv\Scripts\python.exe (
  set RUN_CMD=.venv\Scripts\python.exe -m stateswap.server
) else (
  echo [stateswap] 未找到 stateswap.exe 或 .venv 虚拟环境。
  echo [stateswap] 请从 GitHub Releases 下载预编译包，或按 docs/tutorial.md 安装开发环境。
  pause
  exit /b 1
)

set EXTRA_ARGS=
if "%BACKEND%"=="lightning" (
  if "%STATESWAP_LIGHTNING_URL%"=="" (
    if "%STATESWAP_MODEL%"=="" (
      echo [stateswap] 使用默认 RWKV Lightning CUDA 后端，请二选一设置环境变量后再运行：
      echo   方式 1 ^(连接已启动的 rwkv_lighting_cuda^):
      echo     set STATESWAP_LIGHTNING_URL=http://127.0.0.1:8001
      echo   方式 2 ^(自动拉起本地 rwkv_lighting_cuda.exe^):
      echo     set STATESWAP_LIGHTNING_DIR=D:\rwkv-lightning
      echo     set STATESWAP_MODEL=D:\models\rwkv7-g1a-1.5b.pth
      echo.
      echo   RWKV Lightning CUDA 下载地址: https://github.com/Alic-Li/rwkv_lightning_cuda/releases
      echo   详见 README.md 或 docs/tutorial.md。
      pause
      exit /b 1
    )
    set EXTRA_ARGS=--model "%STATESWAP_MODEL%"
    if not "%STATESWAP_LIGHTNING_DIR%"=="" set EXTRA_ARGS=%EXTRA_ARGS% --lightning-dir "%STATESWAP_LIGHTNING_DIR%"
  ) else (
    set EXTRA_ARGS=--lightning-url "%STATESWAP_LIGHTNING_URL%"
    if not "%STATESWAP_MODEL%"=="" set EXTRA_ARGS=%EXTRA_ARGS% --model "%STATESWAP_MODEL%"
  )
) else (
  set MODEL=%STATESWAP_MODEL%
  if "%MODEL%"=="" set MODEL=models/rwkv7-1.5b-world-hf
  set EXTRA_ARGS=--model "%MODEL%"
)

echo [stateswap] backend=%BACKEND%  port=%PORT%
echo [stateswap] WebUI: http://127.0.0.1:%PORT%
start "" http://127.0.0.1:%PORT%
%RUN_CMD% --backend %BACKEND% %EXTRA_ARGS% --persona-dir personas --port %PORT%
pause
