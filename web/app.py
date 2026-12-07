"""
FastAPI Backend for OPM-Synth Studio.
Provides REST APIs for 3D/2D reservoir visualization, batch generation,
validation diagnostics, file inspection, and text file export (ZIP / .DATA / .INC).
"""

from contextlib import asynccontextmanager
import csv
from datetime import datetime
import logging
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Dict, List, Literal, Optional
import uuid
import zipfile

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import numpy as np

from engine.deck_io import DeckParser
from engine.geostats import GeostatisticalEngine
from engine.opm_runner import OpmFlowRunner
from engine.proxy_flow import ReservoirProxySimulator
from engine.validator import ReservoirValidator
from generator import SyntheticDataGenerator

logger = logging.getLogger("opm_synth")

# ==========================================
# Constants, Paths & Security Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "output"
primary_deck = BASE_DIR / "data" / "baseline_deck" / "HEAD_OF_MODEL_1.DATA"
fallback_deck = BASE_DIR / "Материалы для работы" / "HEAD_OF_MODEL_1.DATA"
BASE_MODEL_PATH = primary_deck if primary_deck.is_file() else fallback_deck

ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
ALLOWED_PROPERTIES = {"PORO", "PERMX", "PERMY", "PERMZ", "NTG"}
ALLOWED_TEXT_EXTS = {".data", ".inc", ".sch", ".csv", ".json"}
MAX_PREVIEW_BYTES = 10 * 1024 * 1024  # 10 MB cap for /api/file-content
MAX_MODELS_LIMIT = int(os.environ.get("MAX_MODELS", "50"))
MAX_KEPT_ENSEMBLES = int(os.environ.get("MAX_KEPT_ENSEMBLES", "5"))
GENERATE_COOLDOWN_SEC = float(os.environ.get("GENERATE_COOLDOWN_SEC", "5.0"))

generator_instance: Optional[SyntheticDataGenerator] = None
try:
    generator_instance = SyntheticDataGenerator(base_model_path=BASE_MODEL_PATH)
except Exception as exc:
    logger.warning("Failed initializing baseline model: %s", exc)

_generation_lock = threading.Lock()
_baseline_flow_lock = threading.Lock()
_rate_limit_lock = threading.Lock()
_rate_limit_last: Dict[str, float] = {}
_baseline_flow_cache: Optional[Dict] = None


def _validate_id(value: str, name: str = "id") -> str:
    if not value or value in {".", ".."} or "/" in value or "\\" in value or "\x00" in value or not ID_PATTERN.match(value):
        raise HTTPException(status_code=400, detail=f"Invalid {name}")
    return value


def _safe_path(base: Path, *parts: str, allow_base: bool = False) -> Path:
    """Resolves a path strictly within `base`, rejecting traversal, root-override, or null bytes."""
    base_resolved = base.resolve()
    target = base_resolved
    try:
        for part in parts:
            if not part or part in {".", ".."} or "\x00" in part:
                raise HTTPException(status_code=400, detail="Invalid path")
            clean = part.replace("\\", "/")
            if clean.startswith("/"):
                raise HTTPException(status_code=400, detail="Invalid path")
            target = target / clean
        target_resolved = target.resolve()
    except HTTPException:
        raise
    except (ValueError, OSError):
        raise HTTPException(status_code=400, detail="Invalid path")

    if not target_resolved.is_relative_to(base_resolved):
        raise HTTPException(status_code=400, detail="Invalid path")
    if not allow_base and target_resolved == base_resolved:
        raise HTTPException(status_code=400, detail="Invalid path")
    return target_resolved


def _ensure_initial_ensemble() -> None:
    """Seeds an initial 3-model demo ensemble if output/ has no valid runs."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    has_any = any(d.is_dir() and (d / "manifest.json").is_file() for d in OUTPUT_DIR.iterdir())
    if not has_any and generator_instance is not None:
        try:
            generator_instance.generate_ensemble(
                n_models=3,
                rx=4.0,
                ry=4.0,
                rz=2.5,
                perturbation_fraction=0.25,
                corr_factor=0.90,
                aniso_z=0.20,
                run_simulation=True,
                sim_engine="proxy",
                base_seed=42,
                output_dir=OUTPUT_DIR / "ensemble_demo"
            )
        except Exception as exc:
            logger.warning("Failed seeding initial demo ensemble: %s", exc)


def _cleanup_old_ensembles(max_keep: int = MAX_KEPT_ENSEMBLES) -> None:
    """Keeps newest generated ensembles (never deleting ensemble_demo) and removes stale orphans."""
    if not OUTPUT_DIR.is_dir():
        return
    now = time.time()
    finished = []
    for d in OUTPUT_DIR.iterdir():
        if not d.is_dir() or not d.name.startswith("ensemble_") or d.name == "ensemble_demo":
            continue
        if (d / "manifest.json").is_file():
            finished.append(d)
        elif (now - d.stat().st_mtime) > 600:
            # Clean orphaned partial runs older than 10 minutes
            shutil.rmtree(d, ignore_errors=True)

    finished.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    for old_dir in finished[max_keep:]:
        shutil.rmtree(old_dir, ignore_errors=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _ensure_initial_ensemble()
    yield


ENABLE_API_DOCS = os.environ.get("ENABLE_API_DOCS", "").lower() in {"1", "true"}
app = FastAPI(
    title="OPM-Synth Studio API",
    version="1.1.0",
    lifespan=lifespan,
    docs_url="/docs" if ENABLE_API_DOCS else None,
    redoc_url="/redoc" if ENABLE_API_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_API_DOCS else None,
)

app.add_middleware(GZipMiddleware, minimum_size=1000)

allowed_origins = [
    o.strip()
    for o in os.environ.get("CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000").split(",")
    if o.strip() and o.strip() != "*"
]
if allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    return response


generation_status = {
    "is_running": False,
    "current_step": 0,
    "total_steps": 0,
    "message": "Idle",
    "last_result": None
}


class GenerateRequest(BaseModel):
    n_models: int = Field(default=5, ge=1, le=MAX_MODELS_LIMIT)
    rx: float = Field(default=4.0, ge=0.5, le=15.0)
    ry: float = Field(default=4.0, ge=0.5, le=15.0)
    rz: float = Field(default=2.5, ge=0.5, le=10.0)
    variogram_type: Literal["exponential", "gaussian", "spherical"] = "exponential"
    perturbation_fraction: float = Field(default=0.25, ge=0.01, le=0.80)
    corr_factor: float = Field(default=0.90, ge=0.10, le=0.99)
    aniso_z: float = Field(default=0.20, ge=0.005, le=1.0)
    run_simulation: bool = True
    sim_engine: Literal["proxy", "opm"] = "proxy"
    base_seed: int = Field(default=42, ge=0, le=2**31 - 1)


@app.get("/health")
def health_check():
    """Health check endpoint; returns 503 if baseline model failed to initialize."""
    if generator_instance is None:
        raise HTTPException(status_code=503, detail="Service unavailable: baseline model not loaded")
    return {"status": "ok", "base_model_loaded": True}


@app.get("/api/system")
def get_system_info():
    """Returns environment status (cached OPM flow availability, base model metadata)."""
    raw_opm = OpmFlowRunner.detect_flow_installation()
    safe_opm = {
        "available": bool(raw_opm.get("available", False)),
        "engine": raw_opm.get("engine", "none"),
        "description": raw_opm.get("description", "")
    }
    base_loaded = generator_instance is not None
    dimens = generator_instance.base_model["dimens"] if base_loaded else (0, 0, 0)
    props = list(generator_instance.base_model["properties"].keys()) if base_loaded else []

    return {
        "status": "ready" if base_loaded else "degraded",
        "base_model": {
            "loaded": base_loaded,
            "title": generator_instance.base_model["meta"].get("title", "") if base_loaded else "",
            "dimens": dimens,
            "properties": props
        },
        "opm_flow": safe_opm,
        "calibration": generator_instance.calibration if base_loaded else {}
    }


@app.get("/api/base-slice")
def get_base_slice(property_name: str = "PORO", layer_k: int = 1):
    """Returns 2D slice for baseline model layer K (1-indexed)."""
    if not generator_instance:
        raise HTTPException(status_code=503, detail="Base model not initialized")

    prop = property_name.upper()
    if prop not in ALLOWED_PROPERTIES:
        raise HTTPException(status_code=400, detail="Unsupported property name")
    arr_3d = generator_instance.base_model["properties"].get(prop)
    if arr_3d is None:
        raise HTTPException(status_code=404, detail="Property not found")

    nz, ny, nx = arr_3d.shape
    k_idx = int(np.clip(layer_k - 1, 0, nz - 1))
    slice_2d = arr_3d[k_idx, :, :]

    return {
        "property": prop,
        "layer_k": k_idx + 1,
        "nz": nz,
        "ny": ny,
        "nx": nx,
        "min": float(np.min(arr_3d)),
        "max": float(np.max(arr_3d)),
        "data": slice_2d.tolist()
    }


@app.get("/api/base-3d")
def get_base_3d(property_name: str = "PORO"):
    """Returns 3D flat grid points (X, Y, Z, Value) for baseline model."""
    if not generator_instance:
        raise HTTPException(status_code=503, detail="Base model not initialized")

    prop = property_name.upper()
    if prop not in ALLOWED_PROPERTIES:
        raise HTTPException(status_code=400, detail="Unsupported property name")
    arr_3d = generator_instance.base_model["properties"].get(prop)
    if arr_3d is None:
        raise HTTPException(status_code=404, detail="Property not found")

    nz, ny, nx = arr_3d.shape
    z_coords, y_coords, x_coords = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")

    return {
        "property": prop,
        "nx": nx, "ny": ny, "nz": nz,
        "x": x_coords.flatten().tolist(),
        "y": y_coords.flatten().tolist(),
        "z": z_coords.flatten().tolist(),
        "values": [round(float(v), 4) for v in arr_3d.flatten()]
    }


@app.get("/api/model-3d")
def get_model_3d(ensemble_id: str, model_id: str, property_name: str = "PORO"):
    """Returns 3D flat grid points (X, Y, Z, Value) for a generated synthetic model."""
    _validate_id(ensemble_id, "ensemble_id")
    _validate_id(model_id, "model_id")
    prop = property_name.upper()
    if prop not in ALLOWED_PROPERTIES:
        raise HTTPException(status_code=400, detail="Unsupported property name")

    inc_file = f"EX1_{prop}.inc"
    target_path = _safe_path(OUTPUT_DIR, ensemble_id, model_id, "LIBRARY_OF_MODULS", inc_file)
    if not target_path.is_file():
        raise HTTPException(status_code=404, detail="Model property file not found")

    nx, ny, nz = generator_instance.base_model["dimens"] if generator_instance else (15, 15, 6)
    try:
        _, arr = DeckParser.parse_include_array(target_path, expected_size=nx * ny * nz)
        arr_3d = arr.reshape((nz, ny, nx))
    except (ValueError, OSError):
        raise HTTPException(status_code=422, detail="Invalid or corrupted model property file")

    z_coords, y_coords, x_coords = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")

    return {
        "property": prop,
        "model_id": model_id,
        "nx": nx, "ny": ny, "nz": nz,
        "x": x_coords.flatten().tolist(),
        "y": y_coords.flatten().tolist(),
        "z": z_coords.flatten().tolist(),
        "values": [round(float(v), 4) for v in arr_3d.flatten()]
    }


def _get_baseline_flow() -> Dict:
    """Computes and caches baseline proxy flow curves once (thread-safe)."""
    global _baseline_flow_cache
    with _baseline_flow_lock:
        if _baseline_flow_cache is not None:
            return _baseline_flow_cache
        if not generator_instance:
            return {"time_days": [], "FOPR": [], "FWCT": []}

        props = generator_instance.base_model["properties"]
        dimens = generator_instance.base_model["dimens"]
        sim = ReservoirProxySimulator(dimens=dimens)
        res = sim.simulate(props["PORO"], props["PERMX"], props["PERMY"], props["PERMZ"])
        _baseline_flow_cache = {
            "time_days": res["time_days"],
            "FOPR": res["field"]["FOPR"],
            "FWCT": res["field"]["FWCT"],
        }
        return _baseline_flow_cache


@app.get("/api/flow-curves")
def get_flow_curves(ensemble_id: str, model_id: str = "SYNTH_001"):
    """Returns real production curves (FOPR, FWCT) for baseline, selected model, and ensemble."""
    _validate_id(ensemble_id, "ensemble_id")
    if model_id:
        _validate_id(model_id, "model_id")

    base = _get_baseline_flow()
    ens_dir = _safe_path(OUTPUT_DIR, ensemble_id)
    if not ens_dir.is_dir():
        raise HTTPException(status_code=404, detail="Ensemble not found")

    csv_path = _safe_path(ens_dir, "summary_production_curves.csv")
    if not csv_path.is_file():
        return {
            "has_data": False,
            "time_days": base["time_days"],
            "base": {"FOPR": base["FOPR"], "FWCT": base["FWCT"]},
            "selected": None,
            "ensemble": {}
        }

    grouped: Dict[str, List[tuple]] = {}
    try:
        with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                mid = str(row["model_id"])
                grouped.setdefault(mid, []).append((
                    float(row["time_days"]),
                    round(float(row["fopr"]), 2),
                    round(float(row["fwct"]), 4),
                ))
    except (ValueError, KeyError, OSError):
        raise HTTPException(status_code=422, detail="Invalid production curves artifact")

    ensemble_curves = {}
    for mid, pts in grouped.items():
        pts.sort(key=lambda x: x[0])
        ensemble_curves[mid] = {
            "time_days": [p[0] for p in pts],
            "FOPR": [p[1] for p in pts],
            "FWCT": [p[2] for p in pts],
        }

    selected = ensemble_curves.get(model_id)
    if selected is None and ensemble_curves:
        first_key = next(iter(ensemble_curves))
        selected = ensemble_curves[first_key]

    return {
        "has_data": selected is not None,
        "model_id": model_id,
        "time_days": selected["time_days"] if selected else base["time_days"],
        "base": {"FOPR": base["FOPR"], "FWCT": base["FWCT"]},
        "selected": selected,
        "ensemble": ensemble_curves
    }


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/api/ensembles")
def list_ensembles():
    """Lists generated ensembles in output/ directory without leaking host paths."""
    ensembles = []
    if OUTPUT_DIR.is_dir():
        for d in sorted(OUTPUT_DIR.iterdir(), reverse=True):
            manifest = d / "manifest.json"
            if d.is_dir() and manifest.is_file():
                try:
                    info = json.loads(manifest.read_text(encoding="utf-8"))
                    ensembles.append({
                        "id": d.name,
                        "created_at": info.get("created_at"),
                        "n_models": info.get("n_models", len(info.get("models", []))),
                        "parameters": info.get("parameters", {})
                    })
                except Exception:
                    pass
    return ensembles


@app.get("/api/ensemble-details")
def get_ensemble_details(ensemble_id: str):
    """Returns details and models for a given ensemble (sanitizing any legacy server paths)."""
    _validate_id(ensemble_id, "ensemble_id")
    manifest_file = _safe_path(OUTPUT_DIR, ensemble_id, "manifest.json")
    if not manifest_file.is_file():
        raise HTTPException(status_code=404, detail="Ensemble not found")

    try:
        info = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        raise HTTPException(status_code=422, detail="Corrupted ensemble manifest")

    for m in info.get("models", []):
        mid = m.get("model_id", "")
        if mid:
            m["dir"] = mid
            m["data_file"] = f"{mid}.DATA"
    return info


@app.get("/api/model-slice")
def get_synthetic_model_slice(ensemble_id: str, model_id: str, property_name: str = "PORO", layer_k: int = 1):
    """Returns 2D slice for synthetic model layer K."""
    _validate_id(ensemble_id, "ensemble_id")
    _validate_id(model_id, "model_id")
    prop = property_name.upper()
    if prop not in ALLOWED_PROPERTIES:
        raise HTTPException(status_code=400, detail="Unsupported property name")

    inc_name = f"EX1_{prop}.inc"
    inc_path = _safe_path(OUTPUT_DIR, ensemble_id, model_id, "LIBRARY_OF_MODULS", inc_name)
    if not inc_path.is_file():
        raise HTTPException(status_code=404, detail="Include file not found")

    dimens = generator_instance.base_model["dimens"] if generator_instance else (15, 15, 6)
    nx, ny, nz = dimens
    try:
        _, arr = DeckParser.parse_include_array(inc_path, expected_size=nx * ny * nz)
        arr_3d = arr.reshape((nz, ny, nx))
    except (ValueError, OSError):
        raise HTTPException(status_code=422, detail="Invalid or corrupted include file")

    k_idx = int(np.clip(layer_k - 1, 0, nz - 1))
    slice_2d = arr_3d[k_idx, :, :]

    return {
        "ensemble_id": ensemble_id,
        "model_id": model_id,
        "property": prop,
        "layer_k": k_idx + 1,
        "nz": nz, "ny": ny, "nx": nx,
        "min": float(np.min(arr_3d)),
        "max": float(np.max(arr_3d)),
        "data": slice_2d.tolist()
    }


@app.get("/api/qc-diagnostic")
def get_qc_diagnostic(ensemble_id: Optional[str] = None, model_id: Optional[str] = None):
    """
    Returns comparative QC data: variograms along X and Z, cross-plot points, and QC metrics.
    """
    if not generator_instance:
        raise HTTPException(status_code=503, detail="Base model not loaded")

    base_p = generator_instance.base_model["properties"]["PORO"]
    base_k = generator_instance.base_model["properties"]["PERMX"]

    lags_z, g_z_base = GeostatisticalEngine.compute_experimental_variogram(base_p, "z")
    lags_x, g_x_base = GeostatisticalEngine.compute_experimental_variogram(base_p, "x")

    synth_p = None
    synth_k = None
    synth_kz = None
    g_z_synth = []
    g_x_synth = []
    summary_metrics = None

    if ensemble_id and model_id:
        _validate_id(ensemble_id, "ensemble_id")
        _validate_id(model_id, "model_id")
        lib = _safe_path(OUTPUT_DIR, ensemble_id, model_id, "LIBRARY_OF_MODULS")
        dimens = generator_instance.base_model["dimens"]
        nx, ny, nz = dimens

        try:
            poro_file = _safe_path(lib, "EX1_PORO.inc")
            if poro_file.is_file():
                _, arr_p = DeckParser.parse_include_array(poro_file, expected_size=nx * ny * nz)
                synth_p = arr_p.reshape((nz, ny, nx))
                _, g_z_synth = GeostatisticalEngine.compute_experimental_variogram(synth_p, "z")
                _, g_x_synth = GeostatisticalEngine.compute_experimental_variogram(synth_p, "x")

            permx_file = _safe_path(lib, "EX1_PERMX.inc")
            if permx_file.is_file():
                _, arr_k = DeckParser.parse_include_array(permx_file, expected_size=nx * ny * nz)
                synth_k = arr_k.reshape((nz, ny, nx))

            permz_file = _safe_path(lib, "EX1_PERMZ.inc")
            if permz_file.is_file():
                _, arr_kz = DeckParser.parse_include_array(permz_file, expected_size=nx * ny * nz)
                synth_kz = arr_kz.reshape((nz, ny, nx))
        except (ValueError, OSError):
            raise HTTPException(status_code=422, detail="Invalid or corrupted model files for QC")

        if synth_p is not None and synth_k is not None:
            props_to_check = {"PORO": synth_p, "PERMX": synth_k}
            if synth_kz is not None:
                props_to_check["PERMZ"] = synth_kz
            qc_res = ReservoirValidator.validate_property_set(props_to_check, generator_instance.base_model["properties"])
            m = qc_res.get("metrics", {})
            v = m.get("variogram", {})
            summary_metrics = {
                "score": qc_res.get("score", 100),
                "status": qc_res.get("status", "PASS"),
                "vertical_continuity": v.get("vertical_continuity", "PRESERVED"),
                "z_lag1_ratio": v.get("z_lag1_ratio", 0.0),
                "petro_corr_r": m.get("petro_corr_r", 0.0),
                "anisotropy_kz_kx": m.get("anisotropy_kz_kx", 0.0)
            }

    sample_stride = 4
    base_scatter = {
        "poro": [round(float(v), 4) for v in base_p.flatten()[::sample_stride]],
        "permx": [round(float(v), 2) for v in base_k.flatten()[::sample_stride]]
    }

    synth_scatter = None
    if synth_p is not None and synth_k is not None:
        synth_scatter = {
            "poro": [round(float(v), 4) for v in synth_p.flatten()[::sample_stride]],
            "permx": [round(float(v), 2) for v in synth_k.flatten()[::sample_stride]]
        }

    return {
        "lags_z": lags_z.tolist(),
        "lags_x": lags_x.tolist(),
        "variogram_z_base": [round(float(v), 5) for v in g_z_base],
        "variogram_x_base": [round(float(v), 5) for v in g_x_base],
        "variogram_z_synth": [round(float(v), 5) for v in g_z_synth] if len(g_z_synth) else [],
        "variogram_x_synth": [round(float(v), 5) for v in g_x_synth] if len(g_x_synth) else [],
        "base_scatter": base_scatter,
        "synth_scatter": synth_scatter,
        "summary_metrics": summary_metrics
    }


# ==========================================
# Text Files & Export APIs
# ==========================================

@app.get("/api/file-list")
def list_model_files(ensemble_id: str, model_id: str):
    """Returns list of generated text files (.DATA, .INC, .SCH, .CSV, .JSON) for a realization."""
    _validate_id(ensemble_id, "ensemble_id")
    _validate_id(model_id, "model_id")
    ens_dir = _safe_path(OUTPUT_DIR, ensemble_id)
    model_dir = _safe_path(ens_dir, model_id)
    if not model_dir.is_dir():
        raise HTTPException(status_code=404, detail="Model folder not found")

    files = []
    data_file = _safe_path(model_dir, f"{model_id}.DATA")
    if data_file.is_file():
        files.append({
            "name": data_file.name,
            "rel_path": data_file.name,
            "type": "data",
            "size_bytes": data_file.stat().st_size
        })

    lib_dir = _safe_path(model_dir, "LIBRARY_OF_MODULS")
    if lib_dir.is_dir():
        for f in sorted(lib_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in ALLOWED_TEXT_EXTS:
                ext = f.suffix.lower().replace(".", "")
                files.append({
                    "name": f.name,
                    "rel_path": f"LIBRARY_OF_MODULS/{f.name}",
                    "type": ext,
                    "size_bytes": f.stat().st_size
                })

    csv_file = _safe_path(ens_dir, "summary_production_curves.csv")
    if csv_file.is_file():
        files.append({
            "name": csv_file.name,
            "rel_path": csv_file.name,
            "type": "csv",
            "size_bytes": csv_file.stat().st_size
        })

    man_file = _safe_path(ens_dir, "manifest.json")
    if man_file.is_file():
        files.append({
            "name": man_file.name,
            "rel_path": man_file.name,
            "type": "json",
            "size_bytes": man_file.stat().st_size
        })

    return files


@app.get("/api/file-content")
def get_file_content(ensemble_id: str, model_id: str, rel_path: str):
    """Returns raw text content of a generated text file (.DATA, .INC, .SCH, .CSV, .JSON)."""
    _validate_id(ensemble_id, "ensemble_id")
    _validate_id(model_id, "model_id")
    ens_dir = _safe_path(OUTPUT_DIR, ensemble_id)
    model_dir = _safe_path(ens_dir, model_id)

    target_file = _safe_path(model_dir, rel_path)
    if not target_file.is_file():
        target_file = _safe_path(ens_dir, rel_path)
        if not target_file.is_file():
            raise HTTPException(status_code=404, detail="File not found")

    if target_file.suffix.lower() not in ALLOWED_TEXT_EXTS:
        raise HTTPException(status_code=403, detail="File type not permitted for preview")
    size_bytes = target_file.stat().st_size
    if size_bytes > MAX_PREVIEW_BYTES:
        raise HTTPException(status_code=413, detail="File too large to preview")

    text = target_file.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()

    return {
        "filename": target_file.name,
        "rel_path": rel_path,
        "line_count": len(lines),
        "size_bytes": size_bytes,
        "content": text
    }


@app.get("/api/export-zip")
def export_ensemble_zip(ensemble_id: str, model_id: Optional[str] = None):
    """Streams a .ZIP archive with generated Eclipse deck & summary files without doubling RAM."""
    _validate_id(ensemble_id, "ensemble_id")
    if model_id is not None:
        _validate_id(model_id, "model_id")

    ens_dir = _safe_path(OUTPUT_DIR, ensemble_id)
    if not ens_dir.is_dir():
        raise HTTPException(status_code=404, detail="Ensemble not found")

    target_path = _safe_path(ens_dir, model_id) if model_id else ens_dir
    if not target_path.is_dir():
        raise HTTPException(status_code=404, detail="Target model or ensemble directory not found")

    safe_stem = re.sub(r"[^A-Za-z0-9_.-]", "_", target_path.name)
    archive_name = f"{safe_stem}.zip"

    spool = tempfile.SpooledTemporaryFile(max_size=2 * 1024 * 1024)
    allowed_zip_exts = ALLOWED_TEXT_EXTS | {".npz"}
    with zipfile.ZipFile(spool, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(target_path.rglob("*")):
            if f.is_file() and f.suffix.lower() in allowed_zip_exts:
                rel_in_zip = f.relative_to(target_path)
                z.write(f, arcname=rel_in_zip.as_posix())

    spool.seek(0)

    def _stream_and_close():
        try:
            while chunk := spool.read(65536):
                yield chunk
        finally:
            spool.close()

    return StreamingResponse(
        _stream_and_close(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{archive_name}"'}
    )


@app.get("/api/download-single-file")
def download_single_file(ensemble_id: str, model_id: str, rel_path: str):
    """Directly downloads a single text file (.DATA, .INC, .SCH, .CSV, .JSON)."""
    _validate_id(ensemble_id, "ensemble_id")
    _validate_id(model_id, "model_id")
    ens_dir = _safe_path(OUTPUT_DIR, ensemble_id)
    model_dir = _safe_path(ens_dir, model_id)
    target_file = _safe_path(model_dir, rel_path)
    if not target_file.is_file():
        target_file = _safe_path(ens_dir, rel_path)
        if not target_file.is_file():
            raise HTTPException(status_code=404, detail="File not found")

    if target_file.suffix.lower() not in ALLOWED_TEXT_EXTS:
        raise HTTPException(status_code=403, detail="File type not permitted for download")

    return FileResponse(
        path=str(target_file),
        filename=target_file.name,
        media_type="text/plain"
    )


# ==========================================
# Generation Task
# ==========================================

def _run_batch_task(req: GenerateRequest, ensemble_id: str):
    def progress(step, total, msg):
        with _generation_lock:
            generation_status["current_step"] = step
            generation_status["total_steps"] = total
            generation_status["message"] = msg

    target_dir = OUTPUT_DIR / ensemble_id
    try:
        res = generator_instance.generate_ensemble(
            n_models=req.n_models,
            rx=req.rx,
            ry=req.ry,
            rz=req.rz,
            variogram_type=req.variogram_type,
            perturbation_fraction=req.perturbation_fraction,
            corr_factor=req.corr_factor,
            aniso_z=req.aniso_z,
            run_simulation=req.run_simulation,
            sim_engine=req.sim_engine,
            base_seed=req.base_seed,
            output_dir=target_dir,
            progress_callback=progress
        )
        _cleanup_old_ensembles(max_keep=MAX_KEPT_ENSEMBLES)
        safe_result = {
            "success": True,
            "ensemble_id": ensemble_id,
            "n_generated": res.get("n_generated", req.n_models),
            "models": res.get("models", []),
        }
        with _generation_lock:
            generation_status["last_result"] = safe_result
            generation_status["message"] = "Completed successfully!"
    except Exception as exc:
        logger.exception("Ensemble generation failed: %s", exc)
        shutil.rmtree(target_dir, ignore_errors=True)
        with _generation_lock:
            generation_status["last_result"] = None
            generation_status["message"] = "Error: Internal generation failure"
    finally:
        with _generation_lock:
            generation_status["is_running"] = False


@app.post("/api/generate")
def start_generation(req: GenerateRequest, background_tasks: BackgroundTasks, request: Request):
    """Triggers batch generation of synthetic models with rate-limit and concurrency lock."""
    if generator_instance is None:
        raise HTTPException(status_code=503, detail="Baseline model not initialized")

    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    with _rate_limit_lock:
        last_ts = _rate_limit_last.get(client_ip, 0.0)
        if (now - last_ts) < GENERATE_COOLDOWN_SEC:
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Please wait a few seconds.")
        _rate_limit_last[client_ip] = now

    ensemble_id = f"ensemble_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    with _generation_lock:
        if generation_status["is_running"]:
            raise HTTPException(status_code=409, detail="A generation task is already in progress.")
        generation_status["is_running"] = True
        generation_status["current_step"] = 0
        generation_status["total_steps"] = req.n_models
        generation_status["message"] = "Starting generation..."

    try:
        background_tasks.add_task(_run_batch_task, req, ensemble_id)
    except Exception:
        with _generation_lock:
            generation_status["is_running"] = False
        raise

    return {"status": "started", "ensemble_id": ensemble_id, "n_models": req.n_models}


@app.get("/api/generation-status")
def get_generation_status():
    """Polls real-time generation progress."""
    with _generation_lock:
        return dict(generation_status)


# Static files mount
static_dir = Path(__file__).parent / "static"
if static_dir.is_dir():
    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")
