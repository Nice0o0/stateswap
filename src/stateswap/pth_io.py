"""Pure-Python + NumPy PyTorch (.pt/.pth) state archive reader & writer.

零 PyTorch 依赖，供 Lightning CUDA 后端与独立 Release 成品包使用：
- 安全读取：仅允许极小的 pickle 白名单（_rebuild_tensor_v2 + Storage + 基础容器），
  杜绝反序列化 RCE，等价于 `torch.load(..., weights_only=True)`。
- 兼容四种人格状态格式：
  1. stateswap 稠密格式：`{"s0": (L, H, K, V), "meta": ...}`
  2. stateswap int8 量化：`{"q": int8(L, H, K, V), "scale": fp32(L, H), "meta": ...}`
  3. stateswap 低秩 SVD：`{"u": (L, H, D, k), "s": (L, H, k), "vh": (L, H, k, D), "rank": k}`
  4. rwkv_lightning_cuda / rwkv_state_tune 原生格式：`{"blocks.0.att.time_state": (H, V, K), ...}`
     （加载时自动将最后两维 [H, V, K] 转置回 stateswap 规范的 [L, H, K, V]）。
- 导出 Lightning CUDA 格式：生成未压缩 ZIP `.pth`（与 `rwkv_lightning_cuda`
  `src/io/pth_writer.cpp` 逐结构一致：`blocks.N.att.time_state`，`[H, V, K]`，
  float32 或 bfloat16），可直接 `POST /v1/state/upload` 或由 `torch.load` 读取。
"""

from __future__ import annotations

import collections
import io
import pickle
import re
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_LAYER_KEY_RE = re.compile(r"^blocks\.(\d+)\.att\.time_state$")


# ---------------- bfloat16 <-> float32 (pure NumPy) ----------------


def bf16_bytes_to_fp32(raw: bytes, count: int) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2", count=count)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def fp32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """IEEE 754 round-to-nearest-even float32 -> bfloat16 little-endian bytes."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view("<u4")
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    # NaN 保留：指数全 1 且尾数非零时不进位，只置 quiet NaN 位
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = ((u32 + rounding_bias) >> 16).astype("<u2")
    if np.any(is_nan):
        nan_val = ((u32 >> 16) | np.uint32(0x0040)).astype("<u2")
        rounded = np.where(is_nan, nan_val, rounded)
    return rounded.tobytes()


# ---------------- safe PyTorch ZIP archive reader ----------------


@dataclass(frozen=True)
class _StorageType:
    name: str
    itemsize: int
    np_dtype: str | None  # None = bfloat16 (handled via bf16_bytes_to_fp32)


_STORAGE_TYPES: dict[str, _StorageType] = {
    "FloatStorage": _StorageType("FloatStorage", 4, "<f4"),
    "DoubleStorage": _StorageType("DoubleStorage", 8, "<f8"),
    "HalfStorage": _StorageType("HalfStorage", 2, "<f2"),
    "BFloat16Storage": _StorageType("BFloat16Storage", 2, None),
    "CharStorage": _StorageType("CharStorage", 1, "<i1"),
    "ByteStorage": _StorageType("ByteStorage", 1, "<u1"),
    "ShortStorage": _StorageType("ShortStorage", 2, "<i2"),
    "IntStorage": _StorageType("IntStorage", 4, "<i4"),
    "LongStorage": _StorageType("LongStorage", 8, "<i8"),
    "BoolStorage": _StorageType("BoolStorage", 1, "?"),
}


@dataclass(frozen=True)
class _StorageRef:
    storage_type: _StorageType
    key: str
    numel: int


def _decode_storage(zf: zipfile.ZipFile, prefix: str, ref: _StorageRef) -> np.ndarray:
    entry = f"{prefix}data/{ref.key}"
    raw = zf.read(entry)
    expected = ref.numel * ref.storage_type.itemsize
    if len(raw) < expected:
        raise ValueError(f"truncated storage {entry}: got {len(raw)} bytes, need {expected}")
    if ref.storage_type.np_dtype is None:
        return bf16_bytes_to_fp32(raw, ref.numel)
    return np.frombuffer(raw, dtype=ref.storage_type.np_dtype, count=ref.numel).copy()


def _make_rebuild_tensor(zf: zipfile.ZipFile, prefix: str):
    def _rebuild_tensor_v2(
        storage: _StorageRef,
        storage_offset: int,
        size: tuple[int, ...],
        stride: tuple[int, ...],
        requires_grad: bool = False,
        backward_hooks: Any = None,
        metadata: Any = None,
    ) -> np.ndarray:
        flat = _decode_storage(zf, prefix, storage)
        if not size:
            return flat[storage_offset : storage_offset + 1].reshape(())
        elem_size = flat.dtype.itemsize
        byte_offset = storage_offset * elem_size
        # 验证最大索引不越界，防止畸形 stride 读越界内存
        if all(d > 0 for d in size):
            max_idx = storage_offset + sum((d - 1) * st for d, st in zip(size, stride))
            if storage_offset < 0 or max_idx >= flat.size:
                raise ValueError(f"tensor view out of bounds: shape={size}, stride={stride}")
        byte_strides = tuple(st * elem_size for st in stride)
        view = np.lib.stride_tricks.as_strided(
            flat[storage_offset:], shape=size, strides=byte_strides
        )
        return np.ascontiguousarray(view) if byte_offset >= 0 else np.array(view, copy=True)

    return _rebuild_tensor_v2


class _SafeTorchUnpickler(pickle.Unpickler):
    """白名单受限反序列化器：只允许 PyTorch tensor 重建与基础数据类型。"""

    def __init__(self, bio: io.BytesIO, zf: zipfile.ZipFile, prefix: str):
        super().__init__(bio)
        self._zf = zf
        self._prefix = prefix
        self._rebuild = _make_rebuild_tensor(zf, prefix)

    def find_class(self, module: str, name: str) -> Any:
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return self._rebuild
        if module == "torch" and name in _STORAGE_TYPES:
            return _STORAGE_TYPES[name]
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "builtins" and name in ("dict", "list", "tuple", "set", "frozenset", "slice"):
            return getattr(__builtins__, name) if isinstance(__builtins__, dict) is False else __builtins__[name]
        raise pickle.UnpicklingError(f"disallowed global in persona archive: {module}.{name}")

    def persistent_load(self, pid: Any) -> _StorageRef:
        if not isinstance(pid, tuple) or len(pid) < 5 or pid[0] != "storage":
            raise pickle.UnpicklingError(f"unsupported persistent id: {pid!r}")
        st_type, key, _location, numel = pid[1], str(pid[2]), pid[3], int(pid[4])
        if not isinstance(st_type, _StorageType):
            raise pickle.UnpicklingError(f"unsupported storage type: {st_type!r}")
        return _StorageRef(storage_type=st_type, key=key, numel=numel)


def load_pth_dict(source: str | Path | bytes) -> dict[str, Any]:
    """无需 PyTorch 安全读取 `.pt`/`.pth` ZIP 存档为 `{key: np.ndarray | primitive}`。"""
    bio = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else None
    with zipfile.ZipFile(bio if bio is not None else Path(source), "r") as zf:
        pkl_entries = [n for n in zf.namelist() if n.endswith("data.pkl")]
        if not pkl_entries:
            raise ValueError("not a PyTorch ZIP archive (missing data.pkl)")
        pkl_name = pkl_entries[0]
        prefix = pkl_name[: -len("data.pkl")]
        pkl_bytes = zf.read(pkl_name)
        unpickler = _SafeTorchUnpickler(io.BytesIO(pkl_bytes), zf, prefix)
        obj = unpickler.load()
        if not isinstance(obj, dict):
            raise ValueError(f"expected dict in archive, got {type(obj).__name__}")
        return dict(obj)


def unpack_s0_array(payload: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """已解包的 `.pt`/`.pth` dict → `(s0_fp32 (L, H, K, V), fmt_meta)`。

    兼容：
    - stateswap 原生 `{"s0": (L, H, K, V)}`
    - stateswap int8 `{"q", "scale"}`
    - stateswap 低秩 `{"u", "s", "vh", "rank"}`
    - rwkv_lightning_cuda / rwkv_state_tune `{"blocks.0.att.time_state": (H, V, K), ...}`
    """
    if "q" in payload:
        q = np.asarray(payload["q"], dtype=np.float32)
        scale = np.asarray(payload["scale"], dtype=np.float32)
        flat = q.reshape(q.shape[0], q.shape[1], -1) * scale[..., None]
        return flat.reshape(q.shape), {"quantized": "int8"}

    if "vh" in payload:
        u = np.asarray(payload["u"], dtype=np.float32)
        s = np.asarray(payload["s"], dtype=np.float32)
        vh = np.asarray(payload["vh"], dtype=np.float32)
        rec = np.matmul(u * s[..., None, :], vh)
        return np.ascontiguousarray(rec, dtype=np.float32), {"lowrank": payload.get("rank")}

    if "s0" in payload:
        arr = np.ascontiguousarray(np.asarray(payload["s0"], dtype=np.float32))
        if arr.ndim != 4:
            raise ValueError(f"expected 4D s0 tensor, got shape {arr.shape}")
        return arr, {}

    # rwkv_lightning_cuda / rwkv_state_tune 原生格式：blocks.<N>.att.time_state，形状 [H, V, K]
    layer_items: list[tuple[int, np.ndarray]] = []
    for k, v in payload.items():
        m = _LAYER_KEY_RE.match(str(k))
        if m:
            arr = np.asarray(v, dtype=np.float32)
            if arr.ndim != 3:
                raise ValueError(f"expected 3D time_state for {k}, got shape {arr.shape}")
            layer_items.append((int(m.group(1)), arr))
    if layer_items:
        layer_items.sort(key=lambda pair: pair[0])
        indices = [idx for idx, _ in layer_items]
        if indices != list(range(len(layer_items))):
            raise ValueError(f"non-contiguous layer indices in time_state archive: {indices}")
        # Lightning/PyTorch time_state 为 [H, V, K]，转置最后两维到 stateswap 的 [L, H, K, V]
        stacked = np.stack([np.swapaxes(t, -1, -2) for _, t in layer_items], axis=0)
        return np.ascontiguousarray(stacked, dtype=np.float32), {"format": "lightning_pth"}

    raise ValueError("unrecognized persona file: expected 's0', 'q', 'vh', or 'blocks.N.att.time_state'")


def load_s0_file(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """读取磁盘人格文件 → `(s0_fp32 (L, H, K, V), meta)`（无需 PyTorch）。"""
    payload = load_pth_dict(path)
    arr, fmt = unpack_s0_array(payload)
    meta = {
        **(payload.get("meta") if isinstance(payload.get("meta"), dict) else {}),
        **fmt,
        "source": str(Path(path).resolve()),
    }
    return arr, meta


# ---------------- pure-Python PyTorch ZIP (.pth) writer ----------------


def _pkl_str(buf: bytearray, s: str) -> None:
    enc = s.encode("utf-8")
    buf.append(ord("X"))
    buf.extend(struct.pack("<I", len(enc)))
    buf.extend(enc)


def _pkl_int(buf: bytearray, v: int) -> None:
    if 0 <= v <= 255:
        buf.append(ord("K"))
        buf.append(v)
    elif 0 <= v <= 65535:
        buf.append(ord("M"))
        buf.extend(struct.pack("<H", v))
    else:
        buf.append(ord("J"))
        buf.extend(struct.pack("<i", v))


def _pkl_global(buf: bytearray, module: str, name: str) -> None:
    buf.append(ord("c"))
    buf.extend(module.encode("ascii"))
    buf.append(ord("\n"))
    buf.extend(name.encode("ascii"))
    buf.append(ord("\n"))


def _pkl_tensor(buf: bytearray, storage_name: str, storage_key: str, shape: tuple[int, ...]) -> None:
    numel = 1
    for d in shape:
        numel *= d
    strides = [1] * len(shape)
    step = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = step
        step *= shape[i]

    _pkl_global(buf, "torch._utils", "_rebuild_tensor_v2")
    buf.append(ord("("))
    buf.append(ord("("))
    _pkl_str(buf, "storage")
    _pkl_global(buf, "torch", storage_name)
    _pkl_str(buf, storage_key)
    _pkl_str(buf, "cpu")
    _pkl_int(buf, numel)
    buf.append(ord("t"))
    buf.append(ord("Q"))  # BINPERSID
    _pkl_int(buf, 0)  # storage_offset
    buf.append(ord("("))
    for d in shape:
        _pkl_int(buf, d)
    buf.append(ord("t"))
    buf.append(ord("("))
    for st in strides:
        _pkl_int(buf, st)
    buf.append(ord("t"))
    buf.append(0x89)  # NEWFALSE (requires_grad)
    buf.append(ord("}"))  # empty dict (backward_hooks)
    buf.append(ord("t"))
    buf.append(ord("R"))


def dump_lightning_state_pth(s0: np.ndarray, dtype: str = "float32") -> bytes:
    """把 `(L, H, K, V)` fp32 数组序列化为 `rwkv_lightning_cuda` 兼容的 `.pth` 字节流。

    - 键名：`blocks.{i}.att.time_state`（i = 0..L-1）
    - 形状：`[H, V, K]`（与 `rwkv_lightning_cuda` / PyTorch 状态约定一致，转置最后两维）
    - 精度：`float32`（`FloatStorage`）或 `bfloat16`（`BFloat16Storage`）
    - ZIP 压缩方式：`ZIP_STORED`（`rwkv_lightning_cuda` C++ 解析器要求未压缩存储）
    """
    arr = np.asarray(s0, dtype=np.float32)
    if arr.ndim != 4:
        raise ValueError(f"expected 4D (L, H, K, V) array, got shape {arr.shape}")
    if dtype not in ("float32", "bfloat16"):
        raise ValueError(f"unsupported Lightning PTH dtype: {dtype!r}")

    storage_name = "BFloat16Storage" if dtype == "bfloat16" else "FloatStorage"
    pkl = bytearray(b"\x80\x02}(")
    entries: list[tuple[str, bytes]] = []
    num_layers = arr.shape[0]
    for i in range(num_layers):
        # stateswap [H, K, V] -> Lightning/PyTorch [H, V, K]
        layer = np.ascontiguousarray(np.swapaxes(arr[i], -1, -2), dtype="<f4")
        raw = fp32_to_bf16_bytes(layer) if dtype == "bfloat16" else layer.tobytes()
        _pkl_str(pkl, f"blocks.{i}.att.time_state")
        _pkl_tensor(pkl, storage_name, str(i), tuple(int(x) for x in layer.shape))
        entries.append((f"archive/data/{i}", raw))
    pkl.extend(b"u.")

    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, data in entries:
            zf.writestr(name, data)
        zf.writestr("archive/data.pkl", bytes(pkl))
        zf.writestr("archive/byteorder", b"little")
        zf.writestr("archive/version", b"3\n")
    return out.getvalue()


def save_lightning_state_pth(s0: np.ndarray, path: str | Path, dtype: str = "float32") -> int:
    """将 `(L, H, K, V)` 数组以 Lightning 原生 `.pth` 格式写入磁盘，返回文件字节数。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = dump_lightning_state_pth(s0, dtype=dtype)
    p.write_bytes(data)
    return len(data)
