"""
Entry point for SynthFlowGen ("Программа-генератор учебных гидродинамических моделей").
Launches the web server and opens the interactive studio, or runs batch CLI generation.
Usage:
    python run.py             # Launches Web UI at http://127.0.0.1:8000
    python run.py --cli       # Runs batch generation in CLI mode
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import socket
import sys
import webbrowser
import uvicorn


PROJECT_ROOT = Path(__file__).resolve().parent


def find_free_port(start_port: int = 8000, host: str = "127.0.0.1") -> int:
    """Finds an open port starting from start_port using socket bind."""
    for port in range(start_port, start_port + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"No free TCP port found in range {start_port}-{start_port + 49}")


def _parse_env_port() -> int | None:
    raw = os.environ.get("PORT", "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError as exc:
        raise SystemExit(f"Invalid PORT environment variable: {raw}") from exc
    if not (1 <= val <= 65535):
        raise SystemExit(f"PORT out of range (1-65535): {val}")
    return val


def main() -> None:
    parser = argparse.ArgumentParser(description="SynthFlowGen — Программа-генератор учебных гидродинамических моделей")
    env_port = _parse_env_port()
    default_host = "0.0.0.0" if env_port else "127.0.0.1"
    parser.add_argument("--host", default=default_host, help="Host interface to bind")
    parser.add_argument("--port", type=int, default=None, help="Port to bind (default: $PORT or auto-detected from 8000)")
    parser.add_argument("--root-path", default=os.environ.get("ROOT_PATH", ""), help="ASGI root_path when hosted under a subpath")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open default browser")
    parser.add_argument("--cli", action="store_true", help="Run batch generation in CLI mode")
    parser.add_argument("--mode", choices=("builder", "deck"), default="builder", help="CLI generation mode")
    parser.add_argument("--n-models", type=int, default=5, help="Number of synthetic models for CLI mode (>= 1)")
    args = parser.parse_args()

    os.chdir(PROJECT_ROOT)
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    if args.cli:
        if args.n_models < 1 or args.n_models > 100:
            raise SystemExit("Error: --n-models must be between 1 and 100")
        from generator import SyntheticDataGenerator
        print("=" * 60)
        print("  SynthFlowGen: CLI Batch Generation")
        print("=" * 60)
        gen = SyntheticDataGenerator()
        print(f"Generating ensemble ({args.mode}, n_models={args.n_models})...")
        res = gen.generate_ensemble(mode=args.mode, n_models=args.n_models)
        print("=" * 60)
        print(f"[OK] Successfully generated {res['n_generated']} models!")
        print(f"  Target directory: {res['target_dir']}")
        print(f"  ML Dataset (.npz): {res['npz_dataset']}")
        print("=" * 60)
        return

    port = args.port or env_port or find_free_port(8000, host=args.host)
    browser_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    browser_url = f"http://{browser_host}:{port}"

    print("=" * 65)
    print("   SynthFlowGen — Программа-генератор учебных ГДМ")
    print("=" * 65)
    print(f"  Server URL : {browser_url}")
    print("  Base deck  : data/baseline_deck/HEAD_OF_MODEL_1.DATA")
    print("  Press Ctrl + C to stop the server.")
    print("=" * 65)

    if not args.no_browser and not env_port:
        try:
            webbrowser.open(browser_url)
        except Exception:
            pass

    forwarded_allow = os.environ.get("FORWARDED_ALLOW_IPS", "127.0.0.1")
    uvicorn.run(
        "web.app:app",
        host=args.host,
        port=port,
        root_path=args.root_path,
        proxy_headers=True,
        forwarded_allow_ips=forwarded_allow,
        log_level="info",
    )


if __name__ == "__main__":
    main()
