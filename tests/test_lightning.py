"""Zero-PyTorch tests for pth_io, LightningEngine, and FastAPI server Lightning mode.

本文件不依赖 torch / fla / triton，在 CI 的 `test-zero-torch` 作业中独立运行，
确保独立 Release 运行时路径完全去 PyTorch 化且全部协议行为受测。
"""

from __future__ import annotations

import io
import json
import os
import pickle
import sys
import threading
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from stateswap.lightning import (
    LightningEngine,
    find_lightning_binary,
    prepare_lightning_jsonl,
)
from stateswap.pth_io import (
    dump_lightning_state_pth,
    load_s0_file,
    save_lightning_state_pth,
)
from stateswap.server import ProjectPaths, create_app

REPO_ROOT = Path(__file__).resolve().parents[1]


# ============ 1. pth_io (pure Python + NumPy) ============


def test_pth_io_roundtrip_fp32_and_bf16(tmp_path):
    rng = np.random.default_rng(42)
    arr = rng.standard_normal((2, 4, 8, 8)).astype(np.float32)

    # float32 必须无损往返，且 zip 使用 ZIP_STORED（rwkv_lightning_cuda 要求未压缩条目）
    raw_fp32 = dump_lightning_state_pth(arr, dtype="float32")
    with zipfile.ZipFile(io.BytesIO(raw_fp32), "r") as zf:
        for info in zf.infolist():
            assert info.compress_type == zipfile.ZIP_STORED
    p32 = tmp_path / "state_fp32.pth"
    p32.write_bytes(raw_fp32)
    loaded32, meta32 = load_s0_file(p32)
    assert loaded32.shape == arr.shape
    assert loaded32.dtype == np.float32
    assert meta32["format"] == "lightning_pth"
    assert np.allclose(loaded32, arr, atol=0.0, rtol=0.0)

    # bfloat16 往返误差在 bf16 截断精度内
    p16 = tmp_path / "state_bf16.pth"
    save_lightning_state_pth(arr, p16, dtype="bfloat16")
    loaded16, _ = load_s0_file(p16)
    assert loaded16.shape == arr.shape
    assert float(np.max(np.abs(loaded16 - arr))) < 0.02


def test_pth_io_reads_repo_starter_personas():
    for rel in (
        "personas/neko-1.5b/s0.pt",
        "personas/neko-1.5b.int8.pt",
        "personas/neko-1.5b.rank4.pt",
    ):
        p = REPO_ROOT / rel
        if not p.is_file():
            pytest.skip(f"missing starter persona {rel}")
        arr, _ = load_s0_file(p)
        assert arr.shape == (24, 32, 64, 64)
        assert arr.dtype == np.float32
        assert np.isfinite(arr).all()


def test_pth_io_blocks_unsafe_pickle_globals(tmp_path):
    """安全防线：恶意 .pt 试图在反序列化时调用 os.system 必须被白名单拦截。"""

    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/data.pkl", pickle.dumps(Evil(), protocol=2))
    bad = tmp_path / "evil.pt"
    bad.write_bytes(buf.getvalue())
    with pytest.raises(pickle.UnpicklingError, match="disallowed global"):
        load_s0_file(bad)


def test_pth_io_rejects_non_contiguous_lightning_layers(tmp_path):
    # 手动把 blocks.1 改成 blocks.2，构造跳层文件
    arr = np.zeros((2, 2, 4, 4), dtype=np.float32)
    raw = dump_lightning_state_pth(arr, dtype="float32")
    patched = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zin, zipfile.ZipFile(
        patched, "w", zipfile.ZIP_STORED
    ) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename.endswith("data.pkl"):
                data = data.replace(b"blocks.1.att.time_state", b"blocks.2.att.time_state")
            zout.writestr(info.filename, data)
    p = tmp_path / "gap.pth"
    p.write_bytes(patched.getvalue())
    with pytest.raises(ValueError, match="non-contiguous layer indices"):
        load_s0_file(p)


# ============ 2. LightningEngine with httpx.MockTransport ============


class MockLightningServer:
    """模拟 rwkv_lighting_cuda HTTP 协议，记录全部调用以供断言。"""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict | None]] = []
        self.uploaded_states: dict[str, bytes] = {}
        self.deleted_states: list[str] = []
        self.deleted_sessions: list[str] = []
        self.stop_calls: int = 0
        self.next_reply_chunks: list[str] = ["喵", "~", "\n\n"]
        self.next_matched_stop: str | None = "\n\n"
        self._counter = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        method = request.method
        body_json = None
        if request.headers.get("content-type", "").startswith("application/json") and request.content:
            body_json = json.loads(request.content.decode("utf-8"))
        self.calls.append((method, path, body_json))

        if method == "GET" and path == "/v1/server/status":
            return httpx.Response(
                200,
                json={"status": "running", "model": {"id": "rwkv7-mock", "loaded": True}},
            )

        if method == "POST" and path == "/v1/state/upload":
            self._counter += 1
            sid = f"st_{self._counter}"
            self.uploaded_states[sid] = request.content
            return httpx.Response(200, json={"state_id": sid})

        if method == "DELETE" and path == "/v1/state/delete":
            self.deleted_states.append((body_json or {}).get("state_id", ""))
            return httpx.Response(200, json={"ok": True})

        if method == "POST" and path == "/state/delete":
            self.deleted_sessions.append((body_json or {}).get("session_id", ""))
            return httpx.Response(200, json={"ok": True})

        if method == "POST" and path == "/v1/server/stop":
            self.stop_calls += 1
            return httpx.Response(200, json={"ok": True})

        if method == "POST" and path == "/state/chat/completions":
            is_stream = bool((body_json or {}).get("stream"))
            contents = (body_json or {}).get("contents") or [""]
            if is_stream:
                lines = []
                for idx, piece in enumerate(self.next_reply_chunks):
                    is_last = idx == len(self.next_reply_chunks) - 1
                    frame = {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": piece},
                                "finish_reason": "stop" if is_last else None,
                                **(
                                    {"matched_stop": self.next_matched_stop}
                                    if is_last and self.next_matched_stop
                                    else {}
                                ),
                            }
                        ]
                    }
                    lines.append(f"data: {json.dumps(frame, ensure_ascii=False)}\n\n")
                lines.append("data: [DONE]\n\n")
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content="".join(lines).encode("utf-8"),
                )
            text = "".join(self.next_reply_chunks)
            choices = [
                {
                    "index": i,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                    "matched_stop": self.next_matched_stop,
                }
                for i in range(len(contents))
            ]
            return httpx.Response(
                200,
                json={
                    "choices": choices,
                    "usage": {"prompt_tokens": 12, "completion_tokens": 4},
                },
            )

        if method == "POST" and path == "/v1/batch/completions":
            contents = (body_json or {}).get("contents") or [""]
            text = "".join(self.next_reply_chunks)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": i,
                            "text": text,
                            "finish_reason": "stop",
                            "matched_stop": self.next_matched_stop,
                        }
                        for i in range(len(contents))
                    ]
                },
            )

        if method == "POST" and path == "/v1/chat/completions":
            text = "".join(self.next_reply_chunks)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                            "matched_stop": self.next_matched_stop,
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3},
                },
            )

        return httpx.Response(404, json={"error": f"unhandled {method} {path}"})


def _make_mock_engine(tmp_path: Path) -> tuple[LightningEngine, MockLightningServer]:
    mock = MockLightningServer()
    client = httpx.Client(
        base_url="http://lightning.test",
        transport=httpx.MockTransport(mock.handler),
    )
    eng = LightningEngine(
        base_url="http://lightning.test",
        personas_root=tmp_path / "personas",
        client=client,
    )
    return eng, mock


def test_lightning_engine_persona_upload_shape_guard_and_delete(tmp_path):
    eng, mock = _make_mock_engine(tmp_path)
    s0 = np.ones((2, 4, 8, 8), dtype=np.float32) * 0.25
    pth = tmp_path / "neko.pth"
    save_lightning_state_pth(s0, pth)

    p = eng.register_persona("neko", pth)
    assert p is not None
    assert p.state_id is None  # 懒上传：首次实际对话/补全时才推给 Lightning
    assert eng.expected_shape == (2, 4, 8, 8)
    assert eng.personas["none"].s0.shape == (2, 4, 8, 8)

    # 首次使用触发 /v1/state/upload 并缓存 state_id
    eng.complete_from_messages("neko", [{"role": "user", "content": "hi"}])
    assert p.state_id == "st_1"
    assert "st_1" in mock.uploaded_states

    # 形状不匹配的人格必须被跳过（返回 None）
    bad = eng.register_tensor("wrong", np.zeros((4, 4, 8, 8), dtype=np.float32))
    assert bad is None
    assert "wrong" not in eng.personas

    # 删除已上传人格应通知后端 DELETE /v1/state/delete
    assert eng.delete_persona("neko") is True
    assert "st_1" in mock.deleted_states
    assert eng.delete_persona("neko") is False


def test_lightning_engine_stateful_chat_stream_and_swap(tmp_path):
    eng, mock = _make_mock_engine(tmp_path)
    s0 = np.ones((2, 4, 8, 8), dtype=np.float32) * 0.5
    eng.register_tensor("neko", s0)
    eng.register_tensor("zh2en", s0 * 2)

    sess = eng.new_session("neko")
    first_backend_sid = sess.backend_session_id

    # 第 1 轮：必须携带 state_id，且剥离尾随 \n\n
    events = list(eng.chat_stream(sess.session_id, "早安"))
    deltas = "".join(e["delta"] for e in events if "delta" in e)
    final = events[-1]
    assert deltas == "喵~"
    assert final["reply"] == "喵~"
    assert final["degenerated"] is False
    assert final["turns"] == 1
    assert len(sess.history) == 2

    state_chat_calls = [c for c in mock.calls if c[1] == "/state/chat/completions"]
    assert state_chat_calls[0][2]["state_id"] == "st_1"
    assert state_chat_calls[0][2]["session_id"] == first_backend_sid

    # 第 2 轮：续推同一会话，不应重复传 state_id（避免覆盖已演化的递归状态）
    list(eng.chat_stream(sess.session_id, "吃小鱼干吗"))
    state_chat_calls = [c for c in mock.calls if c[1] == "/state/chat/completions"]
    assert "state_id" not in state_chat_calls[1][2]
    assert sess.turns == 2

    # 热切换人格（keep_context=True）：轮换 backend_session_id，删除旧会话，保留历史并标记重放
    res = eng.swap_persona(sess.session_id, "zh2en", keep_context=True)
    assert res["swapped_to"] == "zh2en"
    assert sess.backend_session_id != first_backend_sid
    assert first_backend_sid in mock.deleted_sessions
    assert sess.needs_init_state is True
    assert len(sess.history) == 4

    list(eng.chat_stream(sess.session_id, "你好"))
    state_chat_calls = [c for c in mock.calls if c[1] == "/state/chat/completions"]
    assert state_chat_calls[2][2]["state_id"] == "st_2"
    assert "User: 早安" in state_chat_calls[2][2]["contents"][0]


def test_lightning_engine_degeneration_resets_backend_session(tmp_path):
    eng, mock = _make_mock_engine(tmp_path)
    eng.register_tensor("neko", np.ones((2, 4, 8, 8), dtype=np.float32))
    sess = eng.new_session("neko")
    old_sid = sess.backend_session_id

    # 制造明显复读（>=200 字符且 unique 4-gram 极低）
    mock.next_reply_chunks = ["喵呜喵呜" * 60]
    mock.next_matched_stop = None
    events = list(eng.chat_stream(sess.session_id, "说句话"))
    final = events[-1]
    assert final["degenerated"] is True
    assert sess.turns == 0
    assert sess.history == []
    assert old_sid in mock.deleted_sessions
    assert sess.backend_session_id != old_sid
    assert sess.needs_init_state is True


def test_lightning_engine_cancel_stops_generation_and_calls_stop_endpoint(tmp_path):
    eng, mock = _make_mock_engine(tmp_path)
    eng.register_tensor("neko", np.ones((2, 4, 8, 8), dtype=np.float32))
    sess = eng.new_session("neko")
    cancel = threading.Event()
    cancel.set()

    events = list(eng.chat_stream(sess.session_id, "hi", cancel=cancel))
    assert not any("delta" in e for e in events)
    assert mock.stop_calls >= 1
    assert sess.history == []


def test_lightning_engine_seed_stateless_batch_and_state_stats(tmp_path):
    eng, mock = _make_mock_engine(tmp_path)
    eng.register_tensor("neko", np.ones((2, 4, 8, 8), dtype=np.float32) * 0.5)

    # 1) 播种会话：history 仍为空，但已向后端发过一次播种请求
    seeded = eng.new_session("neko", seed="喵~我在呢")
    assert seeded.history == []
    assert seeded.needs_init_state is False

    # 2) 无状态补全
    out = eng.complete_from_messages("neko", [{"role": "user", "content": "hi"}])
    assert out["reply"] == "喵~"
    stateless_calls = [c for c in mock.calls if c[1] == "/v1/chat/completions"]
    assert stateless_calls[-1][2]["think_type"] == "none"
    assert stateless_calls[-1][2]["state_id"] == "st_1"

    # 3) 批量对话（同人格首轮合并批处理）
    s1 = eng.new_session("neko")
    s2 = eng.new_session("neko")
    batch = eng.batch_chat([s1.session_id, s2.session_id], ["问题1", "问题2"])
    assert len(batch) == 2
    assert all(item["reply"] == "喵~" for item in batch)

    # 4) 状态监视器（Lightning 返回 S0 静态层范数 + 说明 note）
    stats = eng.session_state_stats(seeded.session_id)
    assert stats["persona"] == "neko"
    assert len(stats["layers"]) == 2
    assert "note" in stats


def test_prepare_lightning_jsonl_single_and_multi_turn(tmp_path):
    src = tmp_path / "data.json"
    src.write_text(
        json.dumps(
            [
                {"instruction": "你好", "output": "喵！"},
                {"instruction": "吃鱼吗", "output": "超爱小鱼干喵~"},
                {"instruction": "晚安", "output": "呼噜噜晚安喵"},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    out1 = tmp_path / "t1.jsonl"
    n1 = prepare_lightning_jsonl(src, out1, turns=1)
    assert n1 == 3
    row0 = json.loads(out1.read_text(encoding="utf-8").splitlines()[0])
    assert row0["segments"] == [
        {"text": "User: 你好\n\nAssistant:", "train": False},
        {"text": " 喵！\n\n", "train": True},
    ]

    out2 = tmp_path / "t2.jsonl"
    n2 = prepare_lightning_jsonl(src, out2, turns=2)
    assert n2 == 2
    row_first = json.loads(out2.read_text(encoding="utf-8").splitlines()[0])
    assert len(row_first["segments"]) == 4


def test_find_lightning_binary_locates_executable(tmp_path):
    bin_dir = tmp_path / "lightning"
    bin_dir.mkdir()
    exe_name = "rwkv_lighting_cuda.exe" if os.name == "nt" else "rwkv_lighting_cuda"
    exe = bin_dir / exe_name
    exe.write_bytes(b"binary")
    found = find_lightning_binary("rwkv_lighting_cuda", lightning_dir=bin_dir)
    assert found == exe.resolve()


# ============ 3. FastAPI server + LightningEngine (zero-PyTorch) ============


def test_server_lightning_end_to_end_mix_chat_and_close(tmp_path):
    root = ProjectPaths(root=tmp_path)
    root.personas.mkdir(parents=True, exist_ok=True)
    root.data.mkdir(parents=True, exist_ok=True)

    # 放两个真实可读的 .pth 人格进 personas/，验证 startup 自动发现
    save_lightning_state_pth(
        np.ones((2, 4, 8, 8), dtype=np.float32) * 0.4, root.personas / "neko" / "s0.pt"
    )
    save_lightning_state_pth(
        np.ones((2, 4, 8, 8), dtype=np.float32) * 0.8, root.personas / "extra.pth"
    )

    eng, _ = _make_mock_engine(tmp_path)
    closed = {"flag": False}
    orig_close = eng.close

    def tracked_close():
        closed["flag"] = True
        orig_close()

    eng.close = tracked_close  # type: ignore[method-assign]

    app = create_app(
        persona_dir=str(root.personas),
        paths=root,
        backend="lightning",
        engine_factory=lambda: eng,
    )
    with TestClient(app) as c:
        h = c.get("/health").json()
        assert h == {"ok": True, "engine_ready": True, "backend": "lightning"}

        names = {p["name"] for p in c.get("/v1/personas").json()["personas"]}
        assert {"none", "neko", "extra"} <= names

        # 零 PyTorch 状态算术混音（NumPy）
        mix = c.post(
            "/v1/personas/mix",
            json={"a": "neko", "b": "extra", "alpha": 0.5, "name": "neko-extra"},
        )
        assert mix.status_code == 200
        assert mix.json()["name"] == "neko-extra"

        # 会话 + 非流式 + 流式 + 状态条
        s = c.post("/v1/sessions", json={"persona": "neko-extra"}).json()
        sid = s["session_id"]
        r = c.post(
            "/v1/chat/completions",
            json={
                "model": "neko-extra",
                "session_id": sid,
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200
        assert r.json()["choices"][0]["message"]["content"] == "喵~"

        stats = c.get(f"/v1/sessions/{sid}/state-stats").json()
        assert len(stats["layers"]) == 2
        assert "note" in stats

    # FastAPI shutdown 必须触发 engine.close()
    assert closed["flag"] is True


def test_project_paths_frozen_bundle_fallback(tmp_path, monkeypatch):
    bundle_dir = tmp_path / "bundle"
    internal = bundle_dir / "_internal"
    (internal / "web").mkdir(parents=True)
    (internal / "vendor").mkdir(parents=True)
    (internal / "vendor" / "rwkv_vocab_v20230424.txt").write_text("vocab", encoding="utf-8")
    fake_exe = bundle_dir / "stateswap.exe"
    fake_exe.write_bytes(b"exe")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(internal), raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    p = ProjectPaths()
    assert p.root == bundle_dir.resolve()
    assert p.personas == bundle_dir.resolve() / "personas"
    assert p.data == bundle_dir.resolve() / "data"
    assert p.web == (internal / "web").resolve()
    assert p.vocab == (internal / "vendor" / "rwkv_vocab_v20230424.txt").resolve()


def test_core_runtime_modules_do_not_import_torch():
    """回归防线：导入 server / lightning / pth_io / cli / chat 时绝不能拉入 torch。"""
    import subprocess

    code = (
        "import sys; "
        "import stateswap.server, stateswap.lightning, stateswap.pth_io, stateswap.cli, stateswap.chat; "
        "assert 'torch' not in sys.modules, 'torch leaked into zero-PyTorch runtime!'; "
        "assert 'fla' not in sys.modules, 'fla leaked into zero-PyTorch runtime!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
