#!/usr/bin/env python3
"""Cross-platform smart installer for AtmosToy Studio (weather-toy).

Automatically detects NVIDIA GPUs via `nvidia-smi` and installs a compatible
CUDA-enabled PyTorch wheel (handling driver CUDA caps, Python 3.10+ wheel
availability, and replacing any pre-existing CPU-only `torch`) before
installing `backend[ml]`, and builds the frontend using `npm.cmd` on Windows
(avoiding PowerShell ExecutionPolicy issues).

Usage:
    python scripts/install.py
    python scripts/install.py --cpu              # Force CPU-only PyTorch
    python scripts/install.py --cuda-tag cu126   # Override PyTorch CUDA wheel tag
    python scripts/install.py --reinstall-torch  # Force reinstalling PyTorch
    python scripts/install.py --skip-frontend    # Skip npm install/build
    python scripts/install.py --dry-run          # Print planned commands without running
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT / "backend"
FRONTEND_DIR = ROOT / "frontend"

# Official PyTorch CUDA wheel index tags ordered newest -> oldest.
# Each entry is ((min_driver_cuda_major, min_driver_cuda_minor), wheel_tag).
CUDA_WHEEL_CATALOG: list[tuple[tuple[int, int], str]] = [
    ((13, 2), "cu132"),
    ((13, 0), "cu130"),
    ((12, 8), "cu128"),
    ((12, 6), "cu126"),
    ((12, 4), "cu124"),
    ((12, 1), "cu121"),
    ((11, 8), "cu118"),
]


def detect_nvidia_gpu() -> tuple[str | None, tuple[int, int] | None]:
    """Return (gpu_name, (cuda_major, cuda_minor)) if an NVIDIA GPU is detected."""
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return None, None
    try:
        out = subprocess.check_output([nvsmi], text=True, stderr=subprocess.STDOUT, timeout=8)
    except Exception:
        return None, None

    cuda_ver: tuple[int, int] | None = None
    m_cuda = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
    if m_cuda:
        cuda_ver = (int(m_cuda.group(1)), int(m_cuda.group(2)))

    gpu_name: str | None = None
    try:
        q = subprocess.check_output(
            [nvsmi, "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if q:
            gpu_name = q.splitlines()[0].strip()
    except Exception:
        gpu_name = "NVIDIA GPU"

    return gpu_name or "NVIDIA GPU", cuda_ver


def select_pytorch_cuda_candidates(
    cuda_ver: tuple[int, int] | None,
    py_ver: tuple[int, int] | None = None,
) -> list[tuple[str, str]]:
    """Return ordered [(tag, index_url), ...] compatible with driver CUDA & Python version."""
    if py_ver is None:
        py_ver = (sys.version_info.major, sys.version_info.minor)

    if cuda_ver is None:
        tags = ["cu126", "cu124", "cu121", "cu118"]
    else:
        tags = [tag for min_ver, tag in CUDA_WHEEL_CATALOG if cuda_ver >= min_ver]

    # PyTorch 2.15+ (where cu132 started) dropped Python 3.10 wheels; skip cu132 on cp310.
    if py_ver < (3, 11):
        tags = [t for t in tags if t != "cu132"]

    return [(tag, f"https://download.pytorch.org/whl/{tag}") for tag in tags]


def inspect_installed_torch() -> tuple[str, str | None, bool] | None:
    """Return (version, cuda_runtime_version, cuda_available) or None if torch is not installed."""
    code = (
        "import json, torch; "
        "print(json.dumps([torch.__version__, torch.version.cuda, bool(torch.cuda.is_available())]))"
    )
    try:
        out = subprocess.check_output(
            [sys.executable, "-c", code],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
        ).strip()
        import json

        ver, cuda_rt, avail = json.loads(out.splitlines()[-1])
        return str(ver), (str(cuda_rt) if cuda_rt else None), bool(avail)
    except Exception:
        return None


def run_cmd(cmd: list[str], cwd: Path, dry_run: bool = False) -> None:
    printable = " ".join(cmd)
    print(f"\n> [{cwd.name}] {printable}")
    if dry_run:
        return
    subprocess.check_call(cmd, cwd=str(cwd))


def install_torch_from_candidates(
    candidates: list[tuple[str, str]],
    *,
    uninstall_existing: bool,
    dry_run: bool,
) -> str:
    """Install torch from the first succeeding index URL in candidates."""
    if uninstall_existing:
        run_cmd([sys.executable, "-m", "pip", "uninstall", "-y", "torch"], cwd=ROOT, dry_run=dry_run)

    last_err: Exception | None = None
    for i, (tag, index_url) in enumerate(candidates):
        cmd = [sys.executable, "-m", "pip", "install", "torch", "--index-url", index_url]
        if dry_run:
            run_cmd(cmd, cwd=ROOT, dry_run=True)
            if len(candidates) > 1:
                fallbacks = ", ".join(t for t, _ in candidates[1:])
                print(f"  (fallbacks if wheel unavailable for this Python/OS: {fallbacks})")
            return tag
        try:
            run_cmd(cmd, cwd=ROOT, dry_run=False)
            return tag
        except subprocess.CalledProcessError as exc:
            last_err = exc
            if i + 1 < len(candidates):
                next_tag = candidates[i + 1][0]
                print(
                    f"[INFO] PyTorch wheel for [{tag}] could not be installed on this Python/OS; "
                    f"falling back to [{next_tag}]..."
                )
    raise RuntimeError(f"Failed to install PyTorch from all candidate indexes: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="AtmosToy Studio smart installer (auto CUDA detection)")
    parser.add_argument("--cpu", action="store_true", help="Force CPU-only PyTorch even if NVIDIA GPU is present")
    parser.add_argument("--cuda-tag", default=None, help="Override PyTorch CUDA wheel tag (e.g. cu130, cu126, cu124)")
    parser.add_argument("--reinstall-torch", action="store_true", help="Force reinstalling PyTorch")
    parser.add_argument("--skip-frontend", action="store_true", help="Skip frontend npm install & build")
    parser.add_argument("--rebuild-frontend", action="store_true", help="Force frontend rebuild even if dist exists")
    parser.add_argument("--dry-run", action="store_true", help="Show commands without executing")
    args = parser.parse_args()

    sys_name = platform.system()
    arch = platform.machine().lower()
    py_ver = (sys.version_info.major, sys.version_info.minor)
    print("=== AtmosToy Studio (weather-toy) Installer ===")
    print(f"OS: {sys_name} ({arch}) | Python: {platform.python_version()} ({sys.executable})")

    existing_torch = inspect_installed_torch()
    if existing_torch is not None:
        ver, cuda_rt, avail = existing_torch
        print(f"Existing PyTorch: {ver} (cuda={cuda_rt}, available={avail})")

    # 1. Detect accelerator & install matching PyTorch first
    gpu_name, cuda_ver = (None, None) if args.cpu else detect_nvidia_gpu()

    if args.cuda_tag:
        tag = args.cuda_tag.strip()
        index_url = f"https://download.pytorch.org/whl/{tag}"
        print(f"PyTorch mode: manual override ({tag})")
        install_torch_from_candidates(
            [(tag, index_url)],
            uninstall_existing=(existing_torch is not None),
            dry_run=args.dry_run,
        )
    elif gpu_name is not None:
        ver_str = f"{cuda_ver[0]}.{cuda_ver[1]}" if cuda_ver else "unknown"
        candidates = select_pytorch_cuda_candidates(cuda_ver, py_ver)
        if existing_torch is not None and existing_torch[2] and not args.reinstall_torch:
            print(
                f"Detected NVIDIA GPU: {gpu_name} (Driver CUDA {ver_str}) -> "
                f"CUDA PyTorch {existing_torch[0]} is already ready (use --reinstall-torch to replace)."
            )
        elif candidates:
            primary_tag = candidates[0][0]
            print(f"Detected NVIDIA GPU: {gpu_name} (Driver CUDA {ver_str}) -> selecting PyTorch [{primary_tag}]")
            if existing_torch is not None and existing_torch[1] is None:
                print("Replacing existing CPU-only PyTorch with CUDA build...")
            install_torch_from_candidates(
                candidates,
                uninstall_existing=(existing_torch is not None),
                dry_run=args.dry_run,
            )
        else:
            print(
                f"Warning: Detected {gpu_name} with Driver CUDA {ver_str} (< 11.8); "
                "falling back to CPU PyTorch."
            )
            if existing_torch is None or args.reinstall_torch:
                install_torch_from_candidates(
                    [("cpu", "https://download.pytorch.org/whl/cpu")],
                    uninstall_existing=(existing_torch is not None),
                    dry_run=args.dry_run,
                )
    elif sys_name == "Darwin" and ("arm" in arch or "aarch64" in arch):
        print("Detected Apple Silicon (macOS) -> standard PyTorch includes MPS GPU acceleration.")
        if args.reinstall_torch:
            run_cmd(
                [sys.executable, "-m", "pip", "install", "--upgrade", "--force-reinstall", "torch"],
                cwd=ROOT,
                dry_run=args.dry_run,
            )
    else:
        reason = "--cpu specified" if args.cpu else "No NVIDIA GPU detected"
        print(f"{reason} -> selecting lightweight CPU PyTorch.")
        need_cpu_install = (
            existing_torch is None
            or args.reinstall_torch
            or (args.cpu and existing_torch[1] is not None)
        )
        if need_cpu_install:
            if sys_name == "Darwin":
                run_cmd([sys.executable, "-m", "pip", "install", "torch"], cwd=ROOT, dry_run=args.dry_run)
            else:
                install_torch_from_candidates(
                    [("cpu", "https://download.pytorch.org/whl/cpu")],
                    uninstall_existing=(existing_torch is not None),
                    dry_run=args.dry_run,
                )
        else:
            print(f"CPU PyTorch {existing_torch[0]} is already installed -> keeping existing wheel.")

    # 2. Install weather-toy backend + [ml] dependencies (keeps already-installed torch wheel)
    run_cmd(
        [sys.executable, "-m", "pip", "install", "--prefer-binary", "-e", ".[ml]"],
        cwd=BACKEND_DIR,
        dry_run=args.dry_run,
    )

    # 3. Build frontend (uses npm.cmd on Windows to bypass PowerShell ExecutionPolicy)
    dist_index = FRONTEND_DIR / "dist" / "index.html"
    if not args.skip_frontend and (args.rebuild_frontend or not dist_index.exists()):
        npm_bin = "npm.cmd" if os.name == "nt" else "npm"
        npm_path = shutil.which(npm_bin) or shutil.which("npm")
        if not npm_path:
            print("\n[WARN] Node.js / npm が見つかりませんでした。フロントエンドビルドをスキップします。")
            print("       Node.js 20+ をインストール後、`cd frontend && npm install && npm run build` を実行してください。")
        else:
            run_cmd([npm_path, "install"], cwd=FRONTEND_DIR, dry_run=args.dry_run)
            run_cmd([npm_path, "run", "build"], cwd=FRONTEND_DIR, dry_run=args.dry_run)
    elif dist_index.exists():
        print("\nFrontend dist/ already exists (use --rebuild-frontend to rebuild).")

    # 4. Final verification printout
    if not args.dry_run:
        print("\n=== Environment Verification ===")
        info = inspect_installed_torch()
        if info is None:
            print("PyTorch check warning: torch could not be imported.")
        else:
            ver, cuda_rt, avail = info
            if avail:
                try:
                    import torch

                    dev = torch.cuda.get_device_name(0)
                except Exception:
                    dev = "CUDA device"
                print(f"PyTorch {ver} (CUDA {cuda_rt}) | CUDA READY: {dev}")
            else:
                try:
                    import torch

                    has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                except Exception:
                    has_mps = False
                if has_mps:
                    print(f"PyTorch {ver} | Apple MPS READY")
                else:
                    print(f"PyTorch {ver} | CPU mode")

    print("\nインストール完了！以下のコマンドで起動できます:")
    print(f"  {Path(sys.executable).name} -m weather_toy.cli launch --work-dir ./workspace")


if __name__ == "__main__":
    main()
