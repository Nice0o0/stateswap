#!/usr/bin/env python3
"""Build a standalone, zero-PyTorch stateswap Release archive with PyInstaller.

Outputs (under `dist/`):
  - Windows: `stateswap-v<VERSION>-windows-x64.zip` + `.sha256`
  - Linux:   `stateswap-v<VERSION>-linux-x64.tar.gz` + `.sha256`
"""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = ROOT / "build"
DIST_DIR = ROOT / "dist"
STAGING_DIR = ROOT / "release-staging"

STARTER_PERSONA_DIRS = ("neko-1.5b", "zh2en-1.5b")
STARTER_PERSONA_FILES = ("neko-1.5b.rank4.pt", "zh2en-1.5b.rank4.pt")
STARTER_DATA_FILES = ("nekoqa_smoke_200.json", "zh2en_smoke.json")

HIDDEN_IMPORTS = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "h11",
    "anyio._backends._asyncio",
    "stateswap.server",
    "stateswap.lightning",
    "stateswap.chat",
    "stateswap.pth_io",
    "stateswap.common",
    "stateswap.arithmetic",
    "stateswap.safety",
]

EXCLUDES = [
    "torch",
    "fla",
    "triton",
    "transformers",
    "safetensors",
    "einops",
    "scipy",
    "matplotlib",
    "PIL",
    "tkinter",
    "pytest",
    "IPython",
    "jupyter",
    "notebook",
    "pandas",
    "sklearn",
    "stateswap.engine",
    "stateswap.train",
    "stateswap.convert",
    "stateswap.s0",
    "stateswap.quant",
    "stateswap.lowrank",
    "stateswap.batch",
    "stateswap.sampler",
    "stateswap.tokenizer",
]


def read_version() -> str:
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    if not version:
        raise RuntimeError("VERSION file is empty")
    sys.path.insert(0, str(ROOT / "src"))
    import stateswap  # noqa: E402

    if stateswap.__version__ != version:
        raise RuntimeError(
            f"VERSION ({version}) != stateswap.__version__ ({stateswap.__version__})"
        )
    return version


def platform_tag() -> tuple[str, str]:
    sys_name = platform.system().lower()
    if sys_name.startswith("win"):
        return "windows-x64", ".zip"
    if sys_name == "linux":
        return "linux-x64", ".tar.gz"
    return f"{sys_name}-x64", ".tar.gz"


def build_readme_release(version: str, is_win: bool) -> str:
    exe = "stateswap.exe" if is_win else "./stateswap"
    launcher = "start_webui.bat" if is_win else "./start_webui.sh"
    return f"""stateswap v{version} (Pre-built Release, Zero-PyTorch / RWKV Lightning CUDA)
================================================================================

本压缩包为独立可执行版本，无需安装 Python、PyTorch 或 Triton。
默认推理与训练后端为 RWKV Lightning CUDA（原生 C++17 CUDA，直读 BlinkDL .pth）。

1. 准备工作（仅需一次）
--------------------------------------------------------------------------------
(1) 下载 RWKV Lightning CUDA 预编译包并解压（内含 rwkv_lighting_cuda 与 rwkv_state_tune）：
    https://github.com/Alic-Li/rwkv_lightning_cuda/releases

    提示：可直接把解压后的文件放进本目录下的 `lightning/` 子目录，stateswap 会自动发现。

(2) 下载一个 RWKV-7 底座权重（.pth，例如 rwkv7-g1a-1.5b）：
    https://huggingface.co/BlinkDL/rwkv7-g1

2. 启动 WebUI 与 OpenAI 兼容 API（两种方式二选一）
--------------------------------------------------------------------------------
方式 A：由 stateswap 自动拉起本地 Lightning CUDA（推荐）
    {exe} serve --lightning-dir <Lightning解压目录> --model <模型.pth> --port 8000

    （如果已把 Lightning 解压到本目录的 lightning/ 文件夹，可省略 --lightning-dir）

方式 B：连接你已单独启动的 rwkv_lighting_cuda HTTP 服务
    {exe} serve --lightning-url http://127.0.0.1:8001 --port 8000

启动后在浏览器打开：http://127.0.0.1:8000
也可以通过环境变量 + {launcher} 一键启动（详见脚本头部注释）。

3. 其他常用命令
--------------------------------------------------------------------------------
- 终端多轮对话：
    {exe} chat --lightning-dir <Lightning解压目录> --model <模型.pth> --persona neko-1.5b
- 零 PyTorch 状态微调（调用 rwkv_state_tune）：
    {exe} train --lightning-dir <Lightning解压目录> --model <模型.pth> ^
      --data data/nekoqa_smoke_200.json --out personas/my-neko --steps 400 --turns 4

4. 内置目录说明
--------------------------------------------------------------------------------
- personas/  已内置 1.5B 示例人格（neko-1.5b、zh2en-1.5b 及 rank4 压缩版），可随时增删 .pt/.pth
- data/      已内置示例训练数据集，可在 WebUI「训练新人格」页直接选用

完整文档与源码：https://github.com/Nice0o0/stateswap
"""


def run_pyinstaller() -> Path:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    entry = BUILD_DIR / "pyinstaller_entry.py"
    entry.write_text(
        "from stateswap.cli import main\n\nif __name__ == '__main__':\n    main()\n",
        encoding="utf-8",
    )

    pyi_dist = BUILD_DIR / "pyinstaller-dist"
    pyi_work = BUILD_DIR / "pyinstaller-work"
    pyi_spec = BUILD_DIR / "pyinstaller-spec"
    for d in (pyi_dist, pyi_work, pyi_spec):
        if d.exists():
            shutil.rmtree(d)

    sep = os.pathsep
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--onedir",
        "--noconfirm",
        "--clean",
        "--name", "stateswap",
        "--paths", str(ROOT / "src"),
        "--distpath", str(pyi_dist),
        "--workpath", str(pyi_work),
        "--specpath", str(pyi_spec),
        "--add-data", f"{ROOT / 'web'}{sep}web",
        "--add-data", f"{ROOT / 'vendor' / 'rwkv_vocab_v20230424.txt'}{sep}vendor",
    ]
    for mod in HIDDEN_IMPORTS:
        cmd += ["--hidden-import", mod]
    for mod in EXCLUDES:
        cmd += ["--exclude-module", mod]
    cmd.append(str(entry))

    print("[build_release] Running PyInstaller...", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    out = pyi_dist / "stateswap"
    if not out.is_dir():
        raise RuntimeError(f"PyInstaller output directory missing: {out}")
    return out


def stage_package(pyi_out: Path, version: str, plat: str) -> Path:
    is_win = plat.startswith("windows")
    pkg_name = f"stateswap-v{version}-{plat}"
    if STAGING_DIR.exists():
        shutil.rmtree(STAGING_DIR)
    pkg_dir = STAGING_DIR / pkg_name
    shutil.copytree(pyi_out, pkg_dir)

    # 校验零 PyTorch：禁止 torch/fla/triton 混入独立包
    internal = pkg_dir / "_internal"
    if internal.is_dir():
        leaked = [
            p.name for p in internal.iterdir()
            if p.name.lower().startswith(("torch", "triton", "fla"))
        ]
        if leaked:
            raise RuntimeError(f"Unexpected heavy ML modules leaked into bundle: {leaked}")

    # 复制 starter personas
    personas_dst = pkg_dir / "personas"
    personas_dst.mkdir(parents=True, exist_ok=True)
    for dname in STARTER_PERSONA_DIRS:
        src = ROOT / "personas" / dname
        if src.is_dir():
            shutil.copytree(src, personas_dst / dname)
    for fname in STARTER_PERSONA_FILES:
        src = ROOT / "personas" / fname
        if src.is_file():
            shutil.copy2(src, personas_dst / fname)

    # 复制 starter data
    data_dst = pkg_dir / "data"
    data_dst.mkdir(parents=True, exist_ok=True)
    for fname in STARTER_DATA_FILES:
        src = ROOT / "data" / fname
        if src.is_file():
            shutil.copy2(src, data_dst / fname)

    # 启动脚本、许可证、说明文档
    if is_win:
        shutil.copy2(ROOT / "start_webui.bat", pkg_dir / "start_webui.bat")
    else:
        dst_sh = pkg_dir / "start_webui.sh"
        shutil.copy2(ROOT / "start_webui.sh", dst_sh)
        dst_sh.chmod(dst_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    license_file = ROOT / "LICENSE"
    if license_file.is_file():
        shutil.copy2(license_file, pkg_dir / "LICENSE")

    (pkg_dir / "README-RELEASE.txt").write_text(
        build_readme_release(version, is_win), encoding="utf-8"
    )
    return pkg_dir


def smoke_test(pkg_dir: Path, version: str, is_win: bool) -> None:
    exe = pkg_dir / ("stateswap.exe" if is_win else "stateswap")
    if not exe.is_file():
        raise RuntimeError(f"Executable not found: {exe}")

    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}

    def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
        res = subprocess.run(
            args,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Smoke command failed ({res.returncode}): {args}\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        return res

    ver = _run([str(exe), "--version"])
    out = (ver.stdout + ver.stderr).strip()
    if f"stateswap {version}" not in out:
        raise RuntimeError(f"Unexpected --version output: {out!r}")

    serve_help = _run([str(exe), "serve", "--help"])
    if "--lightning-url" not in (serve_help.stdout or ""):
        raise RuntimeError("`stateswap serve --help` missing --lightning-url")

    train_help = _run([str(exe), "train", "--help"])
    if "--optimizer" not in (train_help.stdout or ""):
        raise RuntimeError("`stateswap train --help` missing --optimizer")

    print(f"[build_release] Smoke tests passed: {out}", flush=True)


def archive_package(pkg_dir: Path, ext: str) -> tuple[Path, Path]:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    archive = DIST_DIR / f"{pkg_dir.name}{ext}"
    if archive.exists():
        archive.unlink()

    if ext == ".zip":
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for path in sorted(pkg_dir.rglob("*")):
                if path.is_file():
                    arcname = path.relative_to(pkg_dir.parent).as_posix()
                    zf.write(path, arcname)
    else:
        with tarfile.open(archive, "w:gz") as tf:
            tf.add(pkg_dir, arcname=pkg_dir.name)

    h = hashlib.sha256()
    with archive.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()
    sha_file = DIST_DIR / f"{archive.name}.sha256"
    sha_file.write_text(f"{digest}  {archive.name}\n", encoding="utf-8", newline="\n")

    size_mb = archive.stat().st_size / (1024 * 1024)
    print(f"[build_release] Packaged {archive.name} ({size_mb:.2f} MB) sha256={digest}", flush=True)
    return archive, sha_file


def main() -> None:
    version = read_version()
    plat, ext = platform_tag()
    is_win = plat.startswith("windows")
    pyi_out = run_pyinstaller()
    pkg_dir = stage_package(pyi_out, version, plat)
    smoke_test(pkg_dir, version, is_win)
    archive_package(pkg_dir, ext)


if __name__ == "__main__":
    main()
