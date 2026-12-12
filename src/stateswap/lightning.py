"""RWKV Lightning CUDA backend (zero PyTorch / zero fla / zero Triton).

通过原生 C++17 CUDA 服务 `rwkv_lighting_cuda` 与训练器 `rwkv_state_tune`
（https://github.com/Alic-Li/rwkv_lightning_cuda）驱动 stateswap：

- 推理：直读 BlinkDL `.pth` / `.rwkvq`，原生连续批处理、CUDA Graph、FP16/W8A16/SB6 量化；
  `POST /v1/state/upload` 上传人格初始状态（由 `pth_io` 自动将 `s0.pt`/`int8`/`rank4`/混合体
  转为 `blocks.N.att.time_state` `[H, V, K]` `.pth`），`POST /state/chat/completions` 实现 O(1)
  多轮会话与毫秒级人格热切换。
- 训练：将 `data/*.json` 转为 `segments` 掩码 JSONL，调用 `rwkv_state_tune` 执行零 PyTorch
  BF16 CUDA 状态微调（支持多轮链与 Adam/Muon）。
- 两种接入方式：
  1) 外部服务：`--lightning-url http://127.0.0.1:8001`（直接连接已运行的 `rwkv_lighting_cuda`）
  2) 自动拉起：`--lightning-dir <解压目录>` + `--model <model.pth>`（自动启动并托管子进程）
"""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np

from .common import (
    MAX_CONTEXT_REPLAY,
    MAX_NEW_TOKENS_LIMIT,
    MAX_SESSIONS,
    SessionBusy,
    is_degenerate_reply,
)
from .pth_io import dump_lightning_state_pth, load_s0_file
from .safety import validate_name

LIGHTNING_RELEASES_URL = "https://github.com/Alic-Li/rwkv_lightning_cuda/releases"
LIGHTNING_INSTALL_GUIDE = (
    "未找到 RWKV Lightning CUDA 运行时（rwkv_lighting_cuda）。\n"
    f"请前往 {LIGHTNING_RELEASES_URL} 下载对应系统的 CUDA 预编译包并解压，然后二选一：\n"
    "  1) 自动拉起：stateswap serve --lightning-dir <解压目录> --model <模型.pth>\n"
    "     （或设置环境变量 STATESWAP_LIGHTNING_DIR=<解压目录>）\n"
    "  2) 连接已有服务：先自行启动 rwkv_lighting_cuda，再用\n"
    "     stateswap serve --lightning-url http://127.0.0.1:8001\n"
    "     （或设置环境变量 STATESWAP_LIGHTNING_URL）"
)

_STOP_SEQUENCES = ["\n\n", "User:"]


def _exe_names(base: str) -> list[str]:
    names = [base]
    # 上游仓库主程序名历史上拼作 rwkv_lighting_cuda（缺一个 n），两者都兼容探测
    if "lighting" in base:
        names.append(base.replace("lighting", "lightning"))
    elif "lightning" in base:
        names.append(base.replace("lightning", "lighting"))
    if os.name == "nt":
        return [f"{n}.exe" if not n.endswith(".exe") else n for n in names] + names
    return names


def find_lightning_binary(
    base_name: str,
    lightning_dir: str | Path | None = None,
    explicit_bin: str | Path | None = None,
) -> Path | None:
    """定位 `rwkv_lighting_cuda` 或 `rwkv_state_tune` 可执行文件。"""
    if explicit_bin:
        p = Path(explicit_bin)
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"指定的 Lightning 可执行文件不存在: {p}")

    search_dirs: list[Path] = []
    if lightning_dir:
        search_dirs.append(Path(lightning_dir))
    env_dir = os.environ.get("STATESWAP_LIGHTNING_DIR")
    if env_dir:
        search_dirs.append(Path(env_dir))
    cwd = Path.cwd()
    bases = [cwd]
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if exe_dir not in bases:
            bases.append(exe_dir)
    for base in bases:
        for rel in (".", "lightning", "rwkv-lightning", "rwkv_lightning_cuda", "bundle"):
            cand = base if rel == "." else (base / rel)
            if cand.is_dir():
                search_dirs.append(cand)

    candidates = _exe_names(base_name)
    for d in search_dirs:
        for name in candidates:
            p = d / name
            if p.is_file():
                return p.resolve()

    for name in candidates:
        found = shutil.which(name)
        if found:
            return Path(found).resolve()
    return None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _rep_penalty_to_alpha(rep_penalty: float) -> tuple[float, float]:
    """将 stateswap 的 rep_penalty (1.0..3.0) 映射为 Lightning 的 (alpha_presence, alpha_frequency)。"""
    excess = max(0.0, float(rep_penalty) - 1.0)
    if excess <= 1e-4:
        return 0.0, 0.0
    # 默认 rep_penalty=1.25 -> presence=0.5, frequency=0.2（温和防复读）
    return round(min(2.0, excess * 2.0), 3), round(min(1.0, excess * 0.8), 3)


def _strip_stop_suffix(text: str, matched_stop: str | None = None) -> str:
    """Lightning 的字符串停止会保留命中的停止串；剥离尾随停轮边界保持与 stateswap 语义一致。"""
    if matched_stop and text.endswith(matched_stop):
        text = text[: -len(matched_stop)]
    if "\n\n" in text:
        text = text.split("\n\n", 1)[0]
    for suffix in ("User:", "User"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
    return text


class LightningProcess:
    """托管本地 `rwkv_lighting_cuda` 子进程，随 stateswap 退出自动回收。"""

    def __init__(
        self,
        binary: Path,
        model_path: str | Path,
        vocab_path: str | Path,
        *,
        port: int | None = None,
        chunk_load: bool = True,
        wkv32: bool = False,
        state_db_path: str | Path | None = None,
        startup_timeout: float = 180.0,
    ):
        self.binary = Path(binary).resolve()
        self.model_path = Path(model_path).resolve()
        self.vocab_path = Path(vocab_path).resolve()
        if not self.model_path.exists():
            raise FileNotFoundError(f"模型文件不存在: {self.model_path}")
        if not self.vocab_path.is_file():
            # 优先尝试 Lightning 包内自带的词表
            sibling = self.binary.parent / "rwkv_vocab_v20230424.txt"
            if sibling.is_file():
                self.vocab_path = sibling
            else:
                raise FileNotFoundError(f"词表文件不存在: {self.vocab_path}")
        self.port = port or _pick_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._tmp_dir: tempfile.TemporaryDirectory | None = None
        if state_db_path is None:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix="stateswap-lightning-")
            db = Path(self._tmp_dir.name) / "rwkv_sessions.db"
        else:
            db = Path(state_db_path)

        cmd = [
            str(self.binary),
            "--model-path", str(self.model_path),
            "--vocab-path", str(self.vocab_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--state-db-path", str(db),
        ]
        if chunk_load:
            cmd.append("--chunk-load")
        if wkv32:
            cmd.append("--wkv32")

        print(f"[stateswap] 启动 Lightning CUDA 后端: {' '.join(cmd)}", flush=True)
        self.proc = subprocess.Popen(cmd, cwd=str(self.binary.parent))
        atexit.register(self.stop)
        self._wait_ready(startup_timeout)

    def _wait_ready(self, timeout: float) -> None:
        deadline = time.time() + timeout
        last_err = ""
        with httpx.Client(base_url=self.base_url, timeout=5.0) as client:
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    raise RuntimeError(
                        f"rwkv_lighting_cuda 进程异常退出（code={self.proc.returncode}）"
                    )
                try:
                    r = client.get("/v1/server/status")
                    if r.status_code == 200:
                        body = r.json()
                        status = body.get("status")
                        model_info = body.get("model") or {}
                        if status == "running" and model_info.get("loaded", True):
                            print(
                                f"[stateswap] Lightning CUDA 就绪: {self.base_url} "
                                f"(model={model_info.get('name') or model_info.get('id') or self.model_path.name})",
                                flush=True,
                            )
                            return
                except Exception as e:  # noqa: BLE001
                    last_err = str(e)
                time.sleep(0.5)
        self.stop()
        raise TimeoutError(
            f"等待 Lightning CUDA 后端就绪超时（{timeout}s，最后错误: {last_err}）"
        )

    def stop(self) -> None:
        if getattr(self, "proc", None) is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self._tmp_dir is not None:
            try:
                self._tmp_dir.cleanup()
            except OSError:
                pass
            self._tmp_dir = None


@dataclass
class LightningPersona:
    name: str
    s0: np.ndarray  # (L, H, K, V) fp32 on CPU（"none" 时为空形状 (0,0,0,0) 或零数组）
    meta: dict = field(default_factory=dict)
    file_bytes: int | None = None
    state_id: str | None = None  # 已上传至 rwkv_lighting_cuda 的 state_id
    is_baseline: bool = False

    @property
    def size_mb(self) -> float:
        if self.file_bytes is not None:
            return self.file_bytes / 1e6
        return float(self.s0.size * self.s0.itemsize) / 1e6

    @property
    def memory_mb(self) -> float:
        return float(self.s0.size * self.s0.itemsize) / 1e6


@dataclass
class LightningSession:
    session_id: str
    persona_name: str
    backend_session_id: str
    needs_init_state: bool = True
    history: list[dict] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    turns: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    last_used: float = field(default_factory=time.time)
    degenerate_streak: int = 0
    context_replay: int = 4
    estimated_memory_mb: float = 0.0

    def memory_mb(self, model=None) -> float:
        return self.estimated_memory_mb


class LightningEngine:
    """与 `Engine` 接口兼容的 RWKV Lightning CUDA 引擎（零 PyTorch 依赖）。"""

    SEED_PROMPT = "早上好呀！"
    backend = "lightning"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model_path: str | None = None,
        vocab: str | Path | None = None,
        lightning_dir: str | Path | None = None,
        lightning_bin: str | Path | None = None,
        password: str | None = None,
        personas_root: str | Path | None = None,
        wkv32: bool = False,
        chunk_load: bool = True,
        upload_dtype: str = "float32",
        client: httpx.Client | None = None,
    ):
        self.personas_root = (
            Path(personas_root).resolve() if personas_root is not None else None
        )
        self.lightning_dir = Path(lightning_dir).resolve() if lightning_dir else None
        self.password = password or os.environ.get("STATESWAP_LIGHTNING_PASSWORD")
        self.upload_dtype = upload_dtype
        self._process: LightningProcess | None = None
        self._owns_client = client is None

        resolved_url = (base_url or os.environ.get("STATESWAP_LIGHTNING_URL") or "").strip().rstrip("/")
        if not resolved_url and client is None:
            binary = find_lightning_binary(
                "rwkv_lighting_cuda",
                lightning_dir=lightning_dir,
                explicit_bin=lightning_bin,
            )
            if binary is None:
                raise RuntimeError(LIGHTNING_INSTALL_GUIDE)
            if not model_path:
                raise ValueError(
                    "使用本地 rwkv_lighting_cuda 自动拉起时必须指定 --model <模型.pth>，"
                    "或改用 --lightning-url 连接已在运行的服务。"
                )
            self.lightning_dir = binary.parent
            vocab_path = vocab or (binary.parent / "rwkv_vocab_v20230424.txt")
            self._process = LightningProcess(
                binary, model_path, vocab_path, chunk_load=chunk_load, wkv32=wkv32
            )
            resolved_url = self._process.base_url

        self.base_url = resolved_url or "http://lightning.local"
        headers: dict[str, str] = {}
        if self.password:
            headers["Authorization"] = f"Bearer {self.password}"
        self.client = client or httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(connect=10.0, read=300.0, write=60.0, pool=10.0),
        )

        self.model_dir = str(Path(model_path).resolve()) if model_path else ""
        self.remote_model_name = "rwkv_lighting_cuda"
        self.expected_shape: tuple[int, int, int, int] | None = None
        self._probe_remote()

        # 提供与 Engine.model.config 兼容的轻量属性（供 server.py 读取层数等）
        layers = self.expected_shape[0] if self.expected_shape else 24
        self.model = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=layers))
        self.personas: dict[str, LightningPersona] = {}
        self.sessions: dict[str, LightningSession] = {}
        self._lock = threading.Lock()
        self.register_persona("none", None, {"description": "S0 = 0 冷启动基线"})

    def _probe_remote(self) -> None:
        try:
            r = self.client.get("/v1/server/status")
            if r.status_code == 200:
                info = r.json()
                m = info.get("model") or {}
                if not self.model_dir and m.get("path"):
                    self.model_dir = str(m["path"])
                self.remote_model_name = str(m.get("id") or m.get("name") or self.remote_model_name)
        except Exception:  # noqa: BLE001
            # 外部服务可能仍在启动，不阻断构造；实际请求时会报错或重试
            pass

    def close(self) -> None:
        if self._owns_client:
            try:
                self.client.close()
            except Exception:  # noqa: BLE001
                pass
        if self._process is not None:
            self._process.stop()
            self._process = None

    # ---------------- persona management ----------------

    def register_persona(
        self, name: str, s0_path: str | Path | None, meta: dict | None = None
    ) -> LightningPersona | None:
        name = validate_name(name)
        if s0_path is None:
            zero_shape = self.expected_shape or (0, 0, 0, 0)
            p = LightningPersona(
                name=name,
                s0=np.zeros(zero_shape, dtype=np.float32),
                meta=meta or {},
                file_bytes=0,
                state_id=None,
                is_baseline=True,
            )
            with self._lock:
                self.personas[name] = p
            return p

        arr, file_meta = load_s0_file(s0_path)
        merged_meta = {**file_meta, **(meta or {}), "source": str(Path(s0_path).resolve())}
        file_bytes = Path(s0_path).stat().st_size
        return self.register_tensor(name, arr, merged_meta, file_bytes=file_bytes)

    def register_tensor(
        self,
        name: str,
        s0: Any,
        meta: dict | None = None,
        file_bytes: int | None = None,
    ) -> LightningPersona | None:
        name = validate_name(name)
        arr = np.ascontiguousarray(np.asarray(s0, dtype=np.float32))
        if arr.ndim != 4:
            print(f"[stateswap] 跳过人格 {name!r}：期望 4D (L,H,K,V) 张量，收到 {arr.shape}")
            return None
        if self.expected_shape is not None and tuple(arr.shape) != self.expected_shape:
            print(
                f"[stateswap] 跳过人格 {name!r}：S₀ 形状 {tuple(arr.shape)} 与当前底座 "
                f"{self.expected_shape} 不匹配"
            )
            return None
        if self.expected_shape is None:
            self.expected_shape = tuple(int(x) for x in arr.shape)
            self.model.config.num_hidden_layers = self.expected_shape[0]
            # 同步更新基线 none 的形状，便于混音兼容检查
            none_p = self.personas.get("none")
            if none_p is not None and none_p.s0.shape == (0, 0, 0, 0):
                none_p.s0 = np.zeros(self.expected_shape, dtype=np.float32)

        persona = LightningPersona(
            name=name, s0=arr, meta=meta or {}, file_bytes=file_bytes, state_id=None
        )
        with self._lock:
            self.personas[name] = persona
        return persona

    def _ensure_uploaded(self, persona: LightningPersona) -> str | None:
        """懒上传：首次使用某人格时将其转为 Lightning `.pth` 并 POST /v1/state/upload。"""
        if persona.is_baseline:
            return None
        if persona.state_id:
            return persona.state_id
        pth_bytes = dump_lightning_state_pth(persona.s0, dtype=self.upload_dtype)
        resp = self.client.post(
            "/v1/state/upload",
            files={"file": (f"{persona.name}.pth", pth_bytes, "application/octet-stream")},
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"上传人格 {persona.name!r} 到 Lightning 后端失败 "
                f"(HTTP {resp.status_code}): {resp.text[:300]}"
            )
        data = resp.json()
        state_id = data.get("state_id")
        if not state_id:
            raise RuntimeError(f"Lightning /v1/state/upload 未返回 state_id: {data}")
        persona.state_id = str(state_id)
        return persona.state_id

    def delete_persona(self, name: str) -> bool:
        with self._lock:
            p = self.personas.pop(name, None)
        if p is None:
            return False
        if p.state_id:
            try:
                self.client.request("DELETE", "/v1/state/delete", json={"state_id": p.state_id})
            except Exception:  # noqa: BLE001
                pass
        return True

    # ---------------- sessions ----------------

    def _estimate_session_mb(self, persona: LightningPersona) -> float:
        if persona.s0.size > 0:
            # WKV (fp32) + shift states (约多 1.5%)
            return round(float(persona.s0.size * 4) / 1e6 * 1.016, 3)
        if self.expected_shape:
            L, H, K, V = self.expected_shape
            return round((L * H * K * V * 4) / 1e6 * 1.016, 3)
        return 0.0

    def _delete_backend_session(self, backend_sid: str) -> None:
        try:
            self.client.post("/state/delete", json={"session_id": backend_sid})
        except Exception:  # noqa: BLE001
            pass

    def _prune_sessions(self) -> None:
        evicted: LightningSession | None = None
        with self._lock:
            if len(self.sessions) < MAX_SESSIONS:
                return
            oldest_id = min(self.sessions.values(), key=lambda s: s.last_used).session_id
            evicted = self.sessions.pop(oldest_id, None)
        if evicted is not None:
            self._delete_backend_session(evicted.backend_session_id)

    def new_session(
        self, persona_name: str = "none", context_replay: int = 4, seed: bool | str = False
    ) -> LightningSession:
        if persona_name not in self.personas:
            raise KeyError(f"unknown persona: {persona_name}")
        self._prune_sessions()
        persona = self.personas[persona_name]
        session_id = uuid.uuid4().hex[:12]
        backend_sid = f"ss-{session_id}-{uuid.uuid4().hex[:6]}"
        session = LightningSession(
            session_id=session_id,
            persona_name=persona_name,
            backend_session_id=backend_sid,
            needs_init_state=True,
            context_replay=context_replay,
            estimated_memory_mb=self._estimate_session_mb(persona),
        )
        with self._lock:
            self.sessions[session_id] = session
        if seed:
            self._seed_session(session, seed)
        return session

    def _seed_session(self, session: LightningSession, seed: bool | str) -> None:
        if isinstance(seed, str):
            prompt = f"User: {self.SEED_PROMPT}\n\nAssistant: {seed}\n\n"
            persona = self.personas[session.persona_name]
            state_id = self._ensure_uploaded(persona)
            body: dict[str, Any] = {
                "session_id": session.backend_session_id,
                "contents": [prompt],
                "stream": False,
                "max_tokens": 1,
                "temperature": 0.0,
                "top_p": 1.0,
                "stop": _STOP_SEQUENCES,
            }
            if state_id:
                body["state_id"] = state_id
            r = self.client.post("/state/chat/completions", json=body)
            if r.status_code != 200:
                raise RuntimeError(f"seed 写入失败 (HTTP {r.status_code}): {r.text[:200]}")
            session.needs_init_state = False
        else:
            self.chat(
                session.session_id,
                self.SEED_PROMPT,
                max_new_tokens=96,
                temperature=0.0,
                top_p=1.0,
                rep_penalty=1.0,
                no_repeat_ngram=8,
            )
        session.history.clear()
        session.turns = 0

    def swap_persona(
        self, session_id: str, persona_name: str, keep_context: bool = False
    ) -> dict:
        t0 = time.perf_counter()
        session = self.sessions[session_id]
        if not session.lock.acquire(blocking=False):
            raise SessionBusy(f"session {session_id} is busy")
        try:
            if persona_name not in self.personas:
                raise KeyError(f"unknown persona: {persona_name}")
            persona = self.personas[persona_name]
            # 预先确保人格已上传（若是第一次用到），不计入旧缓存泄漏
            self._ensure_uploaded(persona)
            old_bsid = session.backend_session_id
            session.backend_session_id = f"ss-{session_id}-{uuid.uuid4().hex[:6]}"
            session.needs_init_state = True
            session.persona_name = persona_name
            session.estimated_memory_mb = self._estimate_session_mb(persona)
            session.degenerate_streak = 0
            if not keep_context:
                session.history = []
            self._delete_backend_session(old_bsid)
            return {
                "swapped_to": persona_name,
                "keep_context": keep_context,
                "latency_ms": (time.perf_counter() - t0) * 1000,
            }
        finally:
            session.lock.release()

    def drop_session(self, session_id: str) -> None:
        with self._lock:
            s = self.sessions.pop(session_id, None)
        if s is not None:
            self._delete_backend_session(s.backend_session_id)

    def session_state_stats(self, session_id: str) -> dict:
        """Lightning 后端暂不通过 HTTP 暴露每层实时 WKV 状态张量：
        展示人格 S₀ 各层静态范数作为解剖面板数据源。"""
        session = self.sessions[session_id]
        persona = self.personas.get(session.persona_name)
        if persona is None or persona.s0.ndim != 4 or persona.s0.shape[0] == 0:
            n_layers = int(getattr(self.model.config, "num_hidden_layers", 24))
            return {
                "persona": session.persona_name,
                "turns": session.turns,
                "layers": [{"i": i, "norm": 0.0, "cos_s0": 0.0} for i in range(n_layers)],
                "note": "lightning backend: baseline or unregistered persona",
            }
        layers = []
        for i in range(persona.s0.shape[0]):
            norm = float(np.linalg.norm(persona.s0[i]))
            layers.append({
                "i": i,
                "norm": round(norm, 2),
                "cos_s0": 1.0 if session.turns == 0 and norm > 1e-12 else 0.0,
            })
        return {
            "persona": session.persona_name,
            "turns": session.turns,
            "layers": layers,
            "note": "lightning backend: showing S0 static layer norms (live recurrent state stats unavailable over HTTP)",
        }

    # ---------------- generation ----------------

    def _build_session_prompt(self, session: LightningSession, user_text: str) -> str:
        prompt = f"User: {user_text}\n\nAssistant: "
        # 仅在新建/换人格/重置后的首轮回放有界历史（其余轮次 Lightning 已在状态缓存里续推）
        if session.needs_init_state and session.context_replay > 0 and session.history:
            replayed = session.history[-2 * session.context_replay :]
            prefix = "".join(
                ("User: " if m["role"] == "user" else "Assistant: ") + m["content"] + "\n\n"
                for m in replayed
            )
            prompt = prefix + prompt
        return prompt

    def chat(
        self,
        session_id: str,
        user_text: str,
        max_new_tokens: int = 512,
        temperature: float = 1.0,
        top_p: float = 0.9,
        rep_penalty: float = 1.25,
        no_repeat_ngram: int = 8,
        guard: bool = True,
    ) -> dict:
        chunks = list(
            self.chat_stream(
                session_id,
                user_text,
                max_new_tokens,
                temperature,
                top_p,
                rep_penalty,
                no_repeat_ngram,
                guard=guard,
            )
        )
        return chunks[-1]

    def chat_stream(
        self,
        session_id: str,
        user_text: str,
        max_new_tokens: int = 512,
        temperature: float = 1.0,
        top_p: float = 0.9,
        rep_penalty: float = 1.25,
        no_repeat_ngram: int = 8,
        guard: bool = True,
        cancel: threading.Event | None = None,
    ):
        session = self.sessions[session_id]
        if not session.lock.acquire(blocking=False):
            raise SessionBusy(f"session {session_id} is busy")
        try:
            yield from self._chat_stream_locked(
                session,
                user_text,
                max_new_tokens,
                temperature,
                top_p,
                rep_penalty,
                guard,
                cancel,
            )
        finally:
            session.lock.release()

    def _chat_stream_locked(
        self,
        session: LightningSession,
        user_text: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        rep_penalty: float,
        guard: bool,
        cancel: threading.Event | None,
    ):
        max_new_tokens = max(1, min(int(max_new_tokens), MAX_NEW_TOKENS_LIMIT))
        session.last_used = time.time()
        persona = self.personas.get(session.persona_name)
        state_id = self._ensure_uploaded(persona) if (persona and session.needs_init_state) else None
        prompt = self._build_session_prompt(session, user_text)

        alpha_presence, alpha_frequency = _rep_penalty_to_alpha(rep_penalty)
        payload: dict[str, Any] = {
            "session_id": session.backend_session_id,
            "contents": [prompt],
            "stream": True,
            "max_tokens": max_new_tokens,
            "temperature": max(0.0, float(temperature)),
            "top_p": min(1.0, max(1e-3, float(top_p))),
            "top_k": 1 if temperature <= 1e-4 else 40,
            "alpha_presence": alpha_presence,
            "alpha_frequency": alpha_frequency,
            "alpha_decay": 0.996,
            "stop": _STOP_SEQUENCES,
            "chunk_size": 1,
        }
        if state_id:
            payload["state_id"] = state_id

        t_start = time.perf_counter()
        t_first: float | None = None
        full_text = ""
        finish_reason = "stop"
        matched_stop: str | None = None
        chunks_received = 0
        cancelled = False

        with self.client.stream("POST", "/state/chat/completions", json=payload) as resp:
            if resp.status_code != 200:
                err_body = resp.read().decode("utf-8", "replace")[:300]
                raise RuntimeError(
                    f"Lightning /state/chat/completions 失败 (HTTP {resp.status_code}): {err_body}"
                )
            for raw_line in resp.iter_lines():
                if cancel is not None and cancel.is_set():
                    cancelled = True
                    try:
                        self.client.post("/v1/server/stop", json={})
                    except Exception:  # noqa: BLE001
                        pass
                    break
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if "error" in ev:
                    raise RuntimeError(f"Lightning 流式错误: {ev['error']}")
                choices = ev.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])
                if choice.get("matched_stop"):
                    matched_stop = str(choice["matched_stop"])
                delta = (choice.get("delta") or {}).get("content") or ""
                if delta:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks_received += 1
                    prev_len = len(full_text)
                    full_text += delta
                    # 提前拦截停止串（不把 "\n\n" / "User:" 吐给前端）
                    cleaned = _strip_stop_suffix(full_text)
                    if cleaned != full_text:
                        emit = cleaned[prev_len:]
                        if emit:
                            yield {"delta": emit}
                        full_text = cleaned
                        break
                    yield {"delta": delta}

        t_end = time.perf_counter()
        prefill_ms = ((t_first or t_end) - t_start) * 1000
        decode_ms = max(0.0, (t_end - (t_first or t_end)) * 1000)
        reply = _strip_stop_suffix(full_text, matched_stop)
        truncated = (not cancelled) and finish_reason == "length"

        degenerated = guard and (not cancelled) and is_degenerate_reply(reply)
        if cancelled:
            # 取消中断：不把残缺回复写入 history，并轮换后端会话避免半截状态污染下一轮
            old_bsid = session.backend_session_id
            session.backend_session_id = f"ss-{session.session_id}-{uuid.uuid4().hex[:6]}"
            session.needs_init_state = True
            self._delete_backend_session(old_bsid)
        elif degenerated:
            # Lightning HTTP API 暂不暴露状态回滚，采用重置后端会话 + 下轮重放干净 history 的替代护栏
            session.degenerate_streak += 1
            old_bsid = session.backend_session_id
            session.backend_session_id = f"ss-{session.session_id}-{uuid.uuid4().hex[:6]}"
            session.needs_init_state = True
            self._delete_backend_session(old_bsid)
        else:
            session.degenerate_streak = 0
            session.needs_init_state = False
            session.turns += 1
            session.history.append({"role": "user", "content": user_text})
            session.history.append({"role": "assistant", "content": reply})
            del session.history[: -2 * MAX_CONTEXT_REPLAY]

        est_prompt_tokens = max(1, len(prompt.encode("utf-8")) // 2)
        est_comp_tokens = max(chunks_received, 1 if reply else 0)
        yield {
            "reply": reply,
            "degenerated": degenerated,
            "truncated": truncated,
            "prompt_tokens": est_prompt_tokens,
            "completion_tokens": est_comp_tokens,
            "prefill_ms": round(prefill_ms, 2),
            "decode_ms_per_token": round(decode_ms / max(1, est_comp_tokens), 2),
            "session_memory_mb": round(session.memory_mb(self.model), 3),
            "turns": session.turns,
        }

    def complete_from_messages(
        self,
        persona_name: str,
        messages: list[dict],
        max_new_tokens: int = 512,
        temperature: float = 1.0,
        top_p: float = 0.9,
        rep_penalty: float = 1.25,
        no_repeat_ngram: int = 8,
    ) -> dict:
        if persona_name not in self.personas:
            raise KeyError(f"unknown persona: {persona_name}")
        persona = self.personas[persona_name]
        state_id = self._ensure_uploaded(persona)
        max_new_tokens = max(1, min(int(max_new_tokens), MAX_NEW_TOKENS_LIMIT))
        alpha_presence, alpha_frequency = _rep_penalty_to_alpha(rep_penalty)

        body: dict[str, Any] = {
            "model": self.remote_model_name,
            "messages": messages,
            "think_type": "none",
            "stream": False,
            "max_tokens": max_new_tokens,
            "temperature": max(0.0, float(temperature)),
            "top_p": min(1.0, max(1e-3, float(top_p))),
            "top_k": 1 if temperature <= 1e-4 else 40,
            "alpha_presence": alpha_presence,
            "alpha_frequency": alpha_frequency,
            "alpha_decay": 0.996,
            "stop": _STOP_SEQUENCES,
        }
        if state_id:
            body["state_id"] = state_id

        t0 = time.perf_counter()
        resp = self.client.post("/v1/chat/completions", json=body)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        if resp.status_code != 200:
            raise RuntimeError(
                f"Lightning /v1/chat/completions 失败 (HTTP {resp.status_code}): {resp.text[:300]}"
            )
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        raw_reply = ((choice.get("message") or {}).get("content")) or ""
        reply = _strip_stop_suffix(raw_reply, choice.get("matched_stop"))
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        comp_tokens = int(usage.get("completion_tokens") or max(1, len(reply)))
        return {
            "reply": reply,
            "degenerated": is_degenerate_reply(reply),
            "truncated": choice.get("finish_reason") == "length",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": comp_tokens,
            "prefill_ms": round(elapsed_ms, 2),
            "decode_ms_per_token": round(elapsed_ms / max(1, comp_tokens), 2),
            "session_memory_mb": round(self._estimate_session_mb(persona), 3),
            "turns": 1,
        }

    def batch_chat(
        self,
        session_ids: list[str],
        user_texts: list[str],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        rep_penalty: float = 1.25,
        no_repeat_ngram: int = 8,
    ) -> list[dict]:
        if len(session_ids) != len(user_texts):
            raise ValueError("session_ids and user_texts length mismatch")
        if not session_ids:
            return []
        sessions = [self.sessions[sid] for sid in session_ids]
        persona_names = {s.persona_name for s in sessions}
        # 若同批会话共享同一人格且均为首轮，可直接走 Lightning 原生 /v1/batch/completions
        if len(persona_names) == 1 and all(s.needs_init_state for s in sessions):
            persona = self.personas[next(iter(persona_names))]
            state_id = self._ensure_uploaded(persona)
            alpha_presence, alpha_frequency = _rep_penalty_to_alpha(rep_penalty)
            body: dict[str, Any] = {
                "contents": [f"User: {t}\n\nAssistant: " for t in user_texts],
                "stream": False,
                "max_tokens": max(1, min(int(max_new_tokens), MAX_NEW_TOKENS_LIMIT)),
                "temperature": max(0.0, float(temperature)),
                "top_p": min(1.0, max(1e-3, float(top_p))),
                "top_k": 1 if temperature <= 1e-4 else 40,
                "alpha_presence": alpha_presence,
                "alpha_frequency": alpha_frequency,
                "stop": _STOP_SEQUENCES,
            }
            if state_id:
                body["state_id"] = state_id
            resp = self.client.post("/v1/batch/completions", json=body)
            if resp.status_code != 200:
                raise RuntimeError(
                    f"Lightning /v1/batch/completions 失败 (HTTP {resp.status_code}): {resp.text[:300]}"
                )
            choices = resp.json().get("choices") or []
            out = []
            for s, txt, ch in zip(sessions, user_texts, choices):
                raw = ((ch.get("message") or {}).get("content")) or ch.get("text") or ""
                reply = _strip_stop_suffix(raw, ch.get("matched_stop")).strip()
                s.turns += 1
                s.history.append({"role": "user", "content": txt})
                s.history.append({"role": "assistant", "content": reply})
                del s.history[: -2 * MAX_CONTEXT_REPLAY]
                out.append({"reply": reply, "completion_tokens": max(1, len(reply))})
            return out

        # 异构人格/续推会话：直接逐会话调用有状态端点（Lightning 后端本身支持并发连续批处理）
        results = []
        for sid, txt in zip(session_ids, user_texts):
            res = self.chat(
                sid, txt, max_new_tokens=max_new_tokens, temperature=temperature,
                top_p=top_p, rep_penalty=rep_penalty, no_repeat_ngram=no_repeat_ngram,
            )
            results.append({"reply": res["reply"], "completion_tokens": res["completion_tokens"]})
        return results


# ---------------- Native Lightning CUDA Training (`rwkv_state_tune`) ----------------


def prepare_lightning_jsonl(
    data_path: str | Path, out_jsonl: str | Path, turns: int = 1
) -> int:
    """将 stateswap JSON/JSONL (`{instruction, output}`) 转为 `rwkv_state_tune` 的
    `segments` 掩码 JSONL（只对 Assistant 段计算 loss，支持多轮链）。"""
    src = Path(data_path)
    text = src.read_text(encoding="utf-8")
    if src.suffix == ".jsonl":
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        raw = json.loads(text)
    if not raw:
        raise ValueError(f"数据集为空: {src}")

    turns = max(1, int(turns))
    lines: list[str] = []
    for i in range(0, len(raw), turns):
        chunk = raw[i : i + turns]
        segments = []
        for item in chunk:
            ins = str(item["instruction"])
            out = str(item["output"])
            segments.append({"text": f"User: {ins}\n\nAssistant:", "train": False})
            segments.append({"text": f" {out}\n\n", "train": True})
        lines.append(json.dumps({"segments": segments}, ensure_ascii=False))

    dst = Path(out_jsonl)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


_STEP_RE = re.compile(r"(?:step|update)\s*[=:]?\s*(\d+)(?:\s*/\s*(\d+))?", re.IGNORECASE)
_LOSS_RE = re.compile(r"loss\s*[=:]?\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def train_s0_lightning(
    *,
    model_path: str | Path,
    data_path: str | Path,
    out_dir: str | Path,
    steps: int = 800,
    lr: float = 1e-4,
    ctx: int = 512,
    turns: int = 1,
    optimizer: str = "adam",
    lightning_dir: str | Path | None = None,
    tune_bin: str | Path | None = None,
    progress_fn=None,
) -> Path:
    """调用 `rwkv_state_tune` 进行零 PyTorch 的 CUDA BF16 状态微调，输出 `<out_dir>/s0.pt`。"""
    binary = find_lightning_binary("rwkv_state_tune", lightning_dir=lightning_dir, explicit_bin=tune_bin)
    if binary is None:
        raise RuntimeError(
            "未找到 rwkv_state_tune 可执行文件。\n"
            f"请从 {LIGHTNING_RELEASES_URL} 下载完整 Lightning CUDA 发布包，"
            "并通过 --lightning-dir 或 STATESWAP_LIGHTNING_DIR 指向解压目录。"
        )
    model_p = Path(model_path).resolve()
    if not model_p.is_file():
        raise FileNotFoundError(
            f"Lightning 训练需要 BlinkDL .pth 底座权重文件，当前路径无效: {model_p}"
        )

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="stateswap-tune-") as tmp:
        tmp_path = Path(tmp)
        jsonl_path = tmp_path / "train.jsonl"
        n_rows = prepare_lightning_jsonl(data_path, jsonl_path, turns=turns)
        epochs = max(1, (steps + n_rows - 1) // n_rows)
        tune_out = tmp_path / "state_out"
        tune_out.mkdir(parents=True, exist_ok=True)

        # rwkv_state_tune 的 Adam 默认学习率在 0.1~1.0 量级，但若用户从 WebUI 传入显式 lr 仍按用户值透传
        cmd = [
            str(binary),
            "--model", str(model_p),
            "--data", str(jsonl_path),
            "--output", str(tune_out),
            "--ctx", str(ctx),
            "--chunk", str(min(ctx, 512)),
            "--batch-size", "1",
            "--epochs", str(epochs),
            "--lr", str(lr),
            "--lr-final", str(lr * 0.1),
            "--optimizer", optimizer,
            "--chunk-load",
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=str(binary.parent),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        tail_logs: list[str] = []
        for line in proc.stdout:
            tail_logs.append(line.rstrip())
            del tail_logs[:-40]
            if progress_fn is not None:
                sm = _STEP_RE.search(line)
                lm = _LOSS_RE.search(line)
                if sm or lm:
                    cur_step = int(sm.group(1)) if sm else 0
                    tot_step = int(sm.group(2)) if (sm and sm.group(2)) else steps
                    loss_val = float(lm.group(1)) if lm else None
                    try:
                        progress_fn(cur_step, tot_step, loss_val, lr, 0.0, 0.0)
                    except Exception:  # noqa: BLE001
                        pass
        code = proc.wait()
        if code != 0:
            raise RuntimeError(
                f"rwkv_state_tune 失败（exit={code}）：\n" + "\n".join(tail_logs[-12:])
            )

        final_pth = tune_out / "state-final.pth"
        if not final_pth.is_file():
            cands = sorted(tune_out.glob("state-*.pth"))
            if not cands:
                raise RuntimeError("rwkv_state_tune 未产出 state-*.pth 文件")
            final_pth = cands[-1]
        target = out_p / "s0.pt"
        shutil.copy2(final_pth, target)
        return target
