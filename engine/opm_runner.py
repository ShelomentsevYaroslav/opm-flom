"""
OPM Flow Simulator Integration Module.
Detects, invokes, and parses output from the external OPM Flow (flow) binary
via native command line or WSL (Windows Subsystem for Linux).
"""

import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Dict, Optional, Union


class OpmFlowRunner:
    """
    Manages external execution of the industrial OPM Flow reservoir simulator.
    """

    _detect_lock = threading.Lock()
    _detect_cache: Optional[Dict[str, Union[bool, str]]] = None
    _detect_cache_ts: float = 0.0
    _CACHE_TTL_SECONDS = 300.0

    @classmethod
    def detect_flow_installation(cls, custom_path: Optional[str] = None) -> Dict[str, Union[bool, str]]:
        """
        Detects whether OPM Flow executable 'flow' is available.
        Caches default environment detection for 5 minutes to prevent subprocess DoS.
        """
        if custom_path:
            allowed_custom = os.environ.get("OPM_FLOW_BIN", "").strip()
            if not allowed_custom or Path(custom_path).resolve() != Path(allowed_custom).resolve():
                return {
                    "available": False,
                    "engine": "none",
                    "path": "",
                    "description": "Custom OPM Flow executable path is not permitted."
                }
            if Path(custom_path).is_file():
                return {
                    "available": True,
                    "engine": "custom",
                    "path": str(Path(custom_path).resolve()),
                    "description": "Custom OPM Flow executable configured."
                }

        now = time.monotonic()
        with cls._detect_lock:
            if cls._detect_cache is not None and (now - cls._detect_cache_ts) < cls._CACHE_TTL_SECONDS:
                return dict(cls._detect_cache)

        result: Dict[str, Union[bool, str]] = {
            "available": False,
            "engine": "none",
            "path": "",
            "description": "OPM Flow is not installed locally. Use built-in Proxy Simulator."
        }

        native_path = shutil.which("flow")
        if native_path:
            result = {
                "available": True,
                "engine": "native",
                "path": native_path,
                "description": "Native OPM Flow executable detected."
            }
        elif os.name == "nt":
            wsl_path = shutil.which("wsl")
            if wsl_path:
                try:
                    proc = subprocess.run(
                        [wsl_path, "which", "flow"],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=3
                    )
                    if proc.returncode == 0 and proc.stdout.strip():
                        result = {
                            "available": True,
                            "engine": "wsl",
                            "path": proc.stdout.strip(),
                            "description": "OPM Flow detected inside WSL."
                        }
                except Exception:
                    pass

        with cls._detect_lock:
            cls._detect_cache = dict(result)
            cls._detect_cache_ts = time.monotonic()

        return result

    @classmethod
    def run_flow_simulation(
        cls,
        deck_path: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
        custom_flow_path: Optional[str] = None,
        timeout_seconds: int = 300
    ) -> Dict:
        """
        Executes OPM Flow simulator on the provided .DATA deck file.
        Returns execution dictionary with status, timing, and summary.
        """
        deck = Path(deck_path).resolve()
        if not deck.is_file() or deck.suffix.upper() != ".DATA" or deck.name.startswith("-"):
            return {"success": False, "error": "Invalid deck file"}

        out = Path(output_dir).resolve() if output_dir else deck.parent
        out.mkdir(parents=True, exist_ok=True)

        env_info = cls.detect_flow_installation(custom_flow_path)
        if not env_info["available"]:
            return {
                "success": False,
                "error": "OPM Flow executable is not available on this machine.",
                "details": env_info["description"]
            }

        engine_type = env_info["engine"]
        if engine_type == "wsl":
            wsl_deck = cls._to_wsl_path(deck)
            wsl_out = cls._to_wsl_path(out)
            cmd = ["wsl", "flow", f"--output-dir={wsl_out}", wsl_deck]
        else:
            flow_exec = str(env_info["path"])
            cmd = [flow_exec, f"--output-dir={out}", str(deck)]

        t_start = time.time()
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_seconds,
                cwd=str(deck.parent)
            )
            elapsed = time.time() - t_start
            stem = deck.stem
            unsmry_file = out / f"{stem}.UNSMRY"
            success = proc.returncode == 0 or unsmry_file.is_file()

            return {
                "success": success,
                "returncode": proc.returncode,
                "elapsed_seconds": round(elapsed, 2),
                "files_generated": [str(f.name) for f in out.iterdir() if f.stem == stem]
            }
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "error": f"OPM Flow timed out after {timeout_seconds} seconds.",
                "elapsed_seconds": timeout_seconds
            }
        except Exception:
            return {
                "success": False,
                "error": "OPM Flow execution failed.",
                "elapsed_seconds": round(time.time() - t_start, 2)
            }

    @staticmethod
    def _to_wsl_path(windows_path: Path) -> str:
        """Converts Windows Path C:\\Users\\... to /mnt/c/Users/... safely."""
        p = windows_path.resolve()
        if len(p.drive) != 2 or p.drive[1] != ":" or not p.drive[0].isalpha():
            raise ValueError("WSL conversion requires a local Windows drive path")
        drive = p.drive[0].lower()
        rel = p.as_posix()[len(p.drive):]
        return f"/mnt/{drive}{rel}"
