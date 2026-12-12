"""Interactive terminal chat with a persona state."""

from __future__ import annotations

import sys
from pathlib import Path

from .engine import Engine


def _resolve_persona(engine: Engine, spec: str) -> str:
    """确保人格已注册：支持已注册名、personas/<name>/s0.pt 或直接 .pt 路径。"""
    if spec in engine.personas:
        return spec
    direct = Path(spec)
    packaged = Path("personas") / spec / "s0.pt"
    if packaged.exists():
        persona = engine.register_persona(spec, str(packaged))
        if persona is None:
            raise ValueError(f"persona {spec!r} shape does not match base model")
        return persona.name
    if direct.is_file() and direct.suffix == ".pt":
        name = direct.parent.name if direct.name == "s0.pt" else direct.stem
        persona = engine.register_persona(name, str(direct))
        if persona is None:
            raise ValueError(f"persona {name!r} shape does not match base model")
        return persona.name
    raise KeyError(f"unknown persona: {spec}")


def run_chat(model_dir: str, vocab: str, persona_name: str) -> None:
    engine = Engine(model_dir, vocab)
    persona_name = _resolve_persona(engine, persona_name)
    session = engine.new_session(persona_name)
    print(f"stateswap chat | persona={persona_name} | session={session.session_id}")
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
                resolved = _resolve_persona(engine, target)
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
            print(f"\n   [{stats['completion_tokens']} tok | prefill {stats['prefill_ms']}ms | "
                  f"{stats['decode_ms_per_token']}ms/tok | state {stats['session_memory_mb']}MB]")
        else:
            print()
