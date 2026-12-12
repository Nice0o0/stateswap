#!/usr/bin/env bash
# stateswap 一键启动（Linux）：兼容预编译 Release（./stateswap）与源码仓库（.venv）
# 可用环境变量：
#   STATESWAP_BACKEND        lightning（默认）| fla
#   STATESWAP_LIGHTNING_URL  连接已运行的 rwkv_lighting_cuda，如 http://127.0.0.1:8001
#   STATESWAP_LIGHTNING_DIR  rwkv_lighting_cuda 解压目录（与 STATESWAP_MODEL 配合自动拉起）
#   STATESWAP_MODEL          BlinkDL .pth/.rwkvq（lightning）或 HF 目录（fla）
#   STATESWAP_PORT           8000（默认）
set -euo pipefail
cd "$(dirname "$0")"

BACKEND="${STATESWAP_BACKEND:-lightning}"
PORT="${STATESWAP_PORT:-8000}"

if [ -x ./stateswap ]; then
  CMD=(./stateswap serve)
elif [ -x .venv312/bin/python ]; then
  CMD=(.venv312/bin/python -m stateswap.server)
elif [ -x .venv/bin/python ]; then
  CMD=(.venv/bin/python -m stateswap.server)
else
  echo "[stateswap] 未找到 ./stateswap 或 .venv 虚拟环境，请下载 Release 包或按 docs/tutorial.md 安装" >&2
  exit 1
fi

EXTRA_ARGS=()
if [ "$BACKEND" = "lightning" ]; then
  if [ -z "${STATESWAP_LIGHTNING_URL:-}" ]; then
    if [ -z "${STATESWAP_MODEL:-}" ]; then
      cat >&2 <<'EOF'
[stateswap] 使用默认 RWKV Lightning CUDA 后端，请二选一配置环境变量后再运行：
  方式 1（连接已运行的 rwkv_lighting_cuda）：
    STATESWAP_LIGHTNING_URL=http://127.0.0.1:8001 ./start_webui.sh
  方式 2（自动拉起本地 rwkv_lighting_cuda）：
    STATESWAP_LIGHTNING_DIR=/path/to/rwkv-lightning STATESWAP_MODEL=/path/to/model.pth ./start_webui.sh

  RWKV Lightning CUDA 下载：https://github.com/Alic-Li/rwkv_lightning_cuda/releases
EOF
      exit 1
    fi
    EXTRA_ARGS+=(--model "$STATESWAP_MODEL")
    [ -n "${STATESWAP_LIGHTNING_DIR:-}" ] && EXTRA_ARGS+=(--lightning-dir "$STATESWAP_LIGHTNING_DIR")
  else
    EXTRA_ARGS+=(--lightning-url "$STATESWAP_LIGHTNING_URL")
    [ -n "${STATESWAP_MODEL:-}" ] && EXTRA_ARGS+=(--model "$STATESWAP_MODEL")
  fi
else
  MODEL="${STATESWAP_MODEL:-models/rwkv7-1.5b-world-hf}"
  EXTRA_ARGS+=(--model "$MODEL")
fi

echo "[stateswap] backend=$BACKEND  port=$PORT"
echo "[stateswap] WebUI: http://127.0.0.1:$PORT"
exec "${CMD[@]}" --backend "$BACKEND" "${EXTRA_ARGS[@]}" --persona-dir personas --port "$PORT"
