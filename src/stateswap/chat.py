"""Interactive terminal chat with a persona state (Lightning CUDA default, or fla)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from .server import ProjectPaths


def _resolve_persona(engine: Any, spec: str, personas_root: Path | None = None) -> str:
    """确保人格已注册：支持已注册名、personas/<name>/s0.pt 或直接 .pt/.pth 路径。"""
    if spec in engine.personas:
        return spec
    root = personas_root or ProjectPaths().personas
    direct = Path(spec)
    for cand in (root / spec / "s0.pt", root / spec / "state-final.pth", root / f"{spec}.pth"):
        if cand.is_file():
            persona = engine.register_persona(spec, str(cand))
            if persona is None:
                raise ValueError(f"persona {spec!r} shape does not match base model")
            return persona.name
    if direct.is_file() and direct.suffix in (".pt", ".pth"):
        name = direct.parent.name if direct.name in ("s0.pt", "state-final.pth") else direct.stem
        persona = engine.register_persona(name, str(direct))
        if persona is None:
            raise ValueError(f"persona {name!r} shape does not match base model")
        return persona.name
    raise KeyError(f"unknown persona: {spec}")


def run_chat(
    model_dir: str | None,
    vocab: str | None,
    persona_name: str,
    *,
    backend: str = "lightning",
    lightning_url: str | None = None,
    lightning_dir: str | None = None,
    lightning_bin: str | None = None,
    lightning_password: str | None = None,
    wkv32: bool = False,
) -> None:
    paths = ProjectPaths()
    vocab_path = vocab or str(paths.vocab)
    if backend == "lightning":
        from .lightning import LightningEngine

        engine: Any = LightningEngine(
            base_url=lightning_url,
            model_path=model_dir,
            vocab=vocab_path,
            lightning_dir=lightning_dir,
            lightning_bin=lightning_bin,
            password=lightning_password,
            personas_root=paths.personas,
            wkv32=wkv32,
        )
    elif backend == "fla":
        if not model_dir:
            raise ValueError("--backend fla 必须指定 --model <转换后的 HF/fla 模型目录>")
        from .engine import Engine

        engine = Engine(model_dir, vocab_path, personas_root=paths.personas)
    else:
        raise ValueError(f"unsupported backend: {backend!r}")

    try:
        persona_name = _resolve_persona(engine, persona_name, paths.personas)
        session = engine.new_session(persona_name)
        print(
            f"stateswap chat ({backend}) | persona={persona_name} | session={session.session_id}"
        )
        print("commands: /persona <name>  /new  /exit")
        while True:
            try:
                user = input("\n你> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user:
                continue
            if user == "/exit":
                break
            if user.startswith("/persona"):
                _, _, raw_name = user.partition(" ")
                target = raw_name.strip() or "none"
                try:
                    resolved = _resolve_persona(engine, target, paths.personas)
                    print(engine.swap_persona(session.session_id, resolved))
                except (KeyError, ValueError, OSError) as e:
                    print(f"[error] 切换人格失败: {e}")
                continue
            if user == "/new":
                engine.drop_session(session.session_id)
                session = engine.new_session(session.persona_name)
                print(f"new session {session.session_id}")
                continue
            sys.stdout.write("AI> ")
            stats = None
            for piece in engine.chat_stream(session.session_id, user):
                if "delta" in piece:
                    sys.stdout.write(piece["delta"])
                    sys.stdout.flush()
                else:
                    stats = piece
            if stats is not None:
                print(
                    f"\n   [{stats['completion_tokens']} tok | prefill {stats['prefill_ms']}ms | "
                    f"{stats['decode_ms_per_token']}ms/tok | state {stats['session_memory_mb']}MB]"
                )
            else:
                print()
    finally:
        close_fn = getattr(engine, "close", None)
        if callable(close_fn):
            close_fn()
