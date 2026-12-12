"""Backend-agnostic serving constants, prompt formatting, and degeneration guard.

零 PyTorch 依赖：同时供 Lightning CUDA 后端（lightning.py）、旧 fla 后端（engine.py）
与 FastAPI 服务层（server.py）共享。
"""

from __future__ import annotations

MAX_SESSIONS = 64
# 单次生成长度上限：请求体必须封顶，避免超长生成长时间占住 GPU。
MAX_NEW_TOKENS_LIMIT = 2048
# 有界文本重放的上限（轮数）：history 只在下一轮 prompt 里用到，留 2×K 足够。
MAX_CONTEXT_REPLAY = 8

# 退化护栏阈值：长回复的字符 4-gram 唯一率低于阈值视为复读/乱码退化。
DEGENERATE_MIN_CHARS = 200
DEGENERATE_MAX_UQ4 = 0.75
SNAPSHOT_LEVELS = 2


class SessionBusy(RuntimeError):
    """同一会话已有生成任务在写状态。"""


def build_transcript(messages: list[dict]) -> str:
    """OpenAI messages → World 对话文本（含历史角色前缀与尾随 Assistant: ）。"""
    parts: list[str] = []
    for m in messages[:-1]:
        role = m.get("role")
        if role == "user":
            parts.append("User: " + str(m.get("content", "")) + "\n\n")
        elif role == "assistant":
            parts.append("Assistant: " + str(m.get("content", "")) + "\n\n")
    last_user = next(
        (str(m.get("content", "")) for m in reversed(messages) if m.get("role") == "user"), ""
    )
    return "".join(parts) + "User: " + last_user + "\n\nAssistant: "


def _stream_truncated(max_new: int, produced: int) -> bool:
    """生成是否被长度上限截断（决定 OpenAI finish_reason）。"""
    return produced >= max_new


def _unique_4gram_ratio(text: str) -> float:
    """unique 字符 4-gram / 总 4-gram：复读模板循环时显著降低。"""
    total = len(text) - 3
    if total <= 0:
        return 1.0
    return len({text[i : i + 4] for i in range(total)}) / total


def is_degenerate_reply(reply: str) -> bool:
    """护栏判定：复读/乱码（长文本 4-gram 唯一率过低）或沉默型退化（空/纯空白）。"""
    if not reply.strip():
        return True
    return len(reply) >= DEGENERATE_MIN_CHARS and _unique_4gram_ratio(reply) < DEGENERATE_MAX_UQ4
