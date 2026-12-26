"""CLI entry point for AtmosToy Studio (`weather-toy launch`)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import webbrowser

import uvicorn


def _warn_if_gpu_without_cuda() -> None:
    if not shutil.which("nvidia-smi"):
        return
    try:
        import torch

        if not torch.cuda.is_available():
            q = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=4,
            ).strip()
            gpu = q.splitlines()[0].strip() if q else "NVIDIA GPU"
            print(f"[TIP] {gpu} を検出しましたが、現在は CPU 版 PyTorch が入っています。")
            print("      CUDA 版へ切り替えるには `python scripts/install.py` を実行してください。")
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="weather-toy",
        description="AtmosToy Studio — Lightweight Global (64x32 / 128x64 / 240x121) AI Weather Model Sandbox",
    )
    sub = parser.add_subparsers(dest="command")

    launch = sub.add_parser("launch", help="Start local AtmosToy Studio server")
    launch.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    launch.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    launch.add_argument(
        "--work-dir",
        default="./workspace",
        help="Directory for datasets, checkpoints, and run manifests (Colab-ready)",
    )
    launch.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")

    args = parser.parse_args()
    if args.command is None:
        args = parser.parse_args(["launch"])

    os.environ["WEATHER_TOY_WORK_DIR"] = os.path.abspath(args.work_dir)
    bind_url = f"http://{args.host}:{args.port}"
    browser_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    browser_url = f"http://{browser_host}:{args.port}"
    _warn_if_gpu_without_cuda()
    print(f"AtmosToy Studio starting at {bind_url} (work-dir: {os.environ['WEATHER_TOY_WORK_DIR']})")

    if not args.no_browser:
        import threading
        import time

        def _open_later() -> None:
            time.sleep(0.8)
            try:
                webbrowser.open(browser_url)
            except Exception:
                pass

        threading.Thread(target=_open_later, daemon=True).start()

    uvicorn.run("weather_toy.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
