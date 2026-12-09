"""
FastAPI Backend for SynthFlowGen ("Программа-генератор учебных гидродинамических моделей").
Provides REST APIs for 3D/2D reservoir visualization, Cartesian builder & ZIP deck upload,
batch ensemble generation, validation diagnostics, file inspection, and export (ZIP / .DATA / .INC).
"""

from collections import OrderedDict
from contextlib import asynccontextmanager, contextmanager
import csv
from datetime import datetime
import gc
import io
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Dict, List, Literal, Optional, Tuple
import uuid
import zipfile

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import numpy as np

from engine.deck_builder import (
    MAX_WEB_CELLS,
    build_top_surface,
    compute_builder_grid,
    parse_deck_simulation_params,
    write_cartesian_deck,
)
from engine.deck_io import DeckParser
from engine.geostats import GeostatisticalEngine
from engine.petrophysics import PetrophysicsEngine
from engine.proxy_flow import ReservoirProxySimulator
from engine.upscaling import (
    MAX_UPSCALE_UPLOAD_CELLS,
    UPSCALE_METHODS,
    ReservoirUpscaler,
    suggest_upscale_factors,
)
from engine.validator import ReservoirValidator
from generator import SyntheticDataGenerator

logger = logging.getLogger("synthflowgen")

# ==========================================
# Constants, Paths & Security Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "output"
UPLOADS_DIR = OUTPUT_DIR / "_uploads"
BASE_MODEL_PATH = BASE_DIR / "data" / "baseline_deck" / "HEAD_OF_MODEL_1.DATA"
BUILTIN_DECKS = {
    "ex1": {
        "path": BASE_MODEL_PATH,
        "label": "EX1 (15×15×6)",
        "dimens": [15, 15, 6],
    },
    "spe9": {
        "path": BASE_DIR / "data" / "benchmarks" / "spe9" / "SPE9.DATA",
        "label": "SPE9 (24×25×15, OPM Data)",
        "dimens": [24, 25, 15],
    },
    "spe10_model1": {
        "path": BASE_DIR / "data" / "benchmarks" / "spe10_model1" / "SPE10_MODEL1.DATA",
        "label": "SPE10 Model 1 (100×1×20, OPM Data)",
        "dimens": [100, 1, 20],
    },
}

ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
WINDOWS_RESERVED_STEMS = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}
ALLOWED_PROPERTIES = {"PORO", "PERMX", "PERMY", "PERMZ", "NTG"}
ALLOWED_TEXT_EXTS = {".data", ".inc", ".sch", ".csv", ".json", ".txt", ".grdecl"}
ALLOWED_UPLOAD_EXTS = {".data", ".inc", ".sch", ".txt", ".grdecl"}
MAX_PREVIEW_BYTES = 10 * 1024 * 1024  # 10 MB cap for /api/file-content
MAX_ZIP_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB compressed zip limit
MAX_ZIP_UNCOMPRESSED_BYTES = 25 * 1024 * 1024  # 25 MB actual decompressed cap
MAX_ZIP_FILES = 200
MAX_MODELS_LIMIT = int(os.environ.get("MAX_MODELS", "50"))
MAX_KEPT_ENSEMBLES = int(os.environ.get("MAX_KEPT_ENSEMBLES", "5"))
MAX_KEPT_UPLOADS = 5
GENERATE_COOLDOWN_SEC = float(os.environ.get("GENERATE_COOLDOWN_SEC", "3.0"))
UPSCALE_COOLDOWN_SEC = float(os.environ.get("UPSCALE_COOLDOWN_SEC", "1.5"))

generator_instance: Optional[SyntheticDataGenerator] = None
try:
    generator_instance = SyntheticDataGenerator(base_model_path=BASE_MODEL_PATH)
except Exception as exc:
    logger.warning("Failed initializing baseline model: %s", exc)

_generation_lock = threading.Lock()
_fs_lock = threading.Lock()
_baseline_flow_lock = threading.Lock()
_upscale_semaphore = threading.BoundedSemaphore(1)
_rate_limit_lock = threading.Lock()
_rate_limit_last: "OrderedDict[str, float]" = OrderedDict()
_baseline_flow_cache: Optional[Dict] = None


@contextmanager
def _upscale_slot():
    if not _upscale_semaphore.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail="Выполняется другой расчёт апскейлинга. Повторите запрос через пару секунд.",
        )
    try:
        yield
    finally:
        _upscale_semaphore.release()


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
            for seg in [s for s in clean.split("/") if s]:
                target = target / seg
                if target.is_symlink():
                    raise HTTPException(status_code=400, detail="Symbolic links are not permitted")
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


def _check_rate_limit(bucket_key: str, cooldown_sec: float) -> None:
    if cooldown_sec <= 0.0:
        return
    now = time.monotonic()
    with _rate_limit_lock:
        last_ts = _rate_limit_last.get(bucket_key, 0.0)
        if (now - last_ts) < cooldown_sec:
            raise HTTPException(status_code=429, detail="Слишком частые запросы. Подождите несколько секунд.")
        _rate_limit_last[bucket_key] = now
        _rate_limit_last.move_to_end(bucket_key)
        while len(_rate_limit_last) > 512:
            _rate_limit_last.popitem(last=False)


def _load_manifest(ensemble_id: str) -> Tuple[Path, Dict]:
    _validate_id(ensemble_id, "ensemble_id")
    ens_dir = _safe_path(OUTPUT_DIR, ensemble_id)
    manifest_file = _safe_path(ens_dir, "manifest.json")
    if not manifest_file.is_file():
        raise HTTPException(status_code=404, detail="Ensemble not found")
    try:
        info = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        raise HTTPException(status_code=422, detail="Corrupted ensemble manifest")
    return ens_dir, info


def _parse_manifest_dimens(manifest: Dict) -> Tuple[int, int, int]:
    raw = manifest.get("dimens")
    if raw is None:
        return (15, 15, 6)
    try:
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            raise ValueError
        nx, ny, nz = int(raw[0]), int(raw[1]), int(raw[2])
        if min(nx, ny, nz) <= 0:
            raise ValueError
        return (nx, ny, nz)
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="Invalid grid dimensions in manifest")


def _load_model_property(
    ens_dir: Path,
    model_id: str,
    manifest: Dict,
    prop: str,
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Loads a 3D property cube (Nz, Ny, Nx) for any model (builder, EX1, or uploaded deck)."""
    _validate_id(model_id, "model_id")
    nx, ny, nz = _parse_manifest_dimens(manifest)
    model_dir = _safe_path(ens_dir, model_id)
    if not model_dir.is_dir():
        raise HTTPException(status_code=404, detail="Model folder not found")

    candidates = [
        _safe_path(model_dir, "GRID", f"{model_id}_{prop}.inc"),
        _safe_path(model_dir, "LIBRARY_OF_MODULS", f"{model_id}_{prop}.inc"),
        _safe_path(model_dir, "LIBRARY_OF_MODULS", f"EX1_{prop}.inc"),
    ]
    for cand in candidates:
        if cand.is_file() and not cand.is_symlink():
            try:
                _, arr = DeckParser.parse_include_array(cand, expected_size=nx * ny * nz)
                return arr.reshape((nz, ny, nx)), (nx, ny, nz)
            except (ValueError, OSError):
                raise HTTPException(status_code=422, detail="Invalid or corrupted model property file")

    data_file = _safe_path(model_dir, f"{model_id}.DATA")
    if data_file.is_file() and not data_file.is_symlink():
        try:
            loaded = DeckParser.load_reservoir_model(data_file)
            arr_3d = loaded["properties"].get(prop)
            if arr_3d is not None:
                return arr_3d, loaded["dimens"]
        except (ValueError, OSError):
            raise HTTPException(status_code=422, detail="Invalid or corrupted model deck")

    raise HTTPException(status_code=404, detail=f"Property {prop} not found for {model_id}")


def _load_model_tops(ens_dir: Path, model_id: str, manifest: Dict) -> Optional[np.ndarray]:
    """Load structural top surface (Ny, Nx) from GRID/{model_id}_TOPS.inc or manifest metadata."""
    _validate_id(model_id, "model_id")
    nx, ny, _ = _parse_manifest_dimens(manifest)
    model_dir = _safe_path(ens_dir, model_id)
    tops_inc = _safe_path(model_dir, "GRID", f"{model_id}_TOPS.inc")
    if tops_inc.is_file() and not tops_inc.is_symlink():
        try:
            _, arr = DeckParser.parse_include_array(tops_inc, expected_size=nx * ny)
            return arr.reshape((ny, nx))
        except (ValueError, OSError):
            pass
    struct = manifest.get("structure") or {}
    t_depth = struct.get("top_depth_m")
    if t_depth is not None:
        return build_top_surface(
            nx,
            ny,
            top_depth=float(t_depth),
            structure_type=str(struct.get("type", "flat")),
            amplitude_m=float(struct.get("amplitude_m", 0.0)),
        )
    return None


def _coarsen_tops_2d(tops_2d: Optional[np.ndarray], partitions: Tuple) -> Optional[np.ndarray]:
    if tops_2d is None:
        return None
    _, y_parts, x_parts = partitions
    out = np.zeros((len(y_parts), len(x_parts)), dtype=np.float64)
    for jc, (j0, j1) in enumerate(y_parts):
        for ic, (i0, i1) in enumerate(x_parts):
            out[jc, ic] = float(np.mean(tops_2d[j0:j1, i0:i1]))
    return out


def _ensure_initial_ensemble() -> None:
    """Seeds an initial 3-model educational builder ensemble if output/ has no valid runs."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with _fs_lock:
        has_any = any(
            d.is_dir() and d.name.startswith("ensemble_") and (d / "manifest.json").is_file()
            for d in OUTPUT_DIR.iterdir()
        )
    if not has_any and generator_instance is not None:
        try:
            generator_instance.generate_ensemble(
                mode="builder",
                domain_x_m=1000.0,
                domain_y_m=1000.0,
                domain_z_m=2.0,
                dxy_m=100.0,
                dz_mode="0.4",
                oil_viscosity=2.5,
                oil_density=840.0,
                initial_pressure=250.0,
                well_pattern="five_spot",
                collector_preset="balanced",
                n_models=3,
                rx=4.0,
                ry=4.0,
                rz=2.5,
                perturbation_fraction=0.25,
                corr_factor=0.90,
                aniso_z=0.25,
                run_simulation=True,
                sim_engine="proxy",
                base_seed=42,
                output_dir=OUTPUT_DIR / "ensemble_demo",
            )
        except Exception as exc:
            logger.warning("Failed seeding initial demo ensemble: %s", exc)


def _cleanup_old_ensembles(max_keep: int = MAX_KEPT_ENSEMBLES, clean_staging_all: bool = False) -> None:
    """Keeps newest generated ensembles (never deleting ensemble_demo) and removes stale orphans & staging dirs."""
    with _fs_lock:
        if not OUTPUT_DIR.is_dir():
            return
        now = time.time()
        finished = []
        for d in OUTPUT_DIR.iterdir():
            try:
                if not d.is_dir():
                    continue
                if d.name.startswith("_stage_"):
                    if clean_staging_all or (now - d.stat().st_mtime) > 600:
                        shutil.rmtree(d, ignore_errors=True)
                    continue
                if not d.name.startswith("ensemble_") or d.name == "ensemble_demo":
                    continue
                if (d / "manifest.json").is_file():
                    finished.append((d.stat().st_mtime, d))
                elif (now - d.stat().st_mtime) > 600:
                    shutil.rmtree(d, ignore_errors=True)
            except OSError:
                continue

        finished.sort(key=lambda pair: pair[0], reverse=True)
        for _, old_dir in finished[max_keep:]:
            shutil.rmtree(old_dir, ignore_errors=True)


def _cleanup_old_uploads(max_keep: int = MAX_KEPT_UPLOADS) -> None:
    """Prunes finished uploads beyond max_keep without deleting in-flight extractions."""
    with _fs_lock:
        if not UPLOADS_DIR.is_dir():
            return
        now = time.time()
        finished = []
        for d in UPLOADS_DIR.iterdir():
            try:
                if not d.is_dir():
                    continue
                if (d / "upload_meta.json").is_file():
                    finished.append((d.stat().st_mtime, d))
                elif (now - d.stat().st_mtime) > 600:
                    shutil.rmtree(d, ignore_errors=True)
            except OSError:
                continue

        finished.sort(key=lambda pair: pair[0], reverse=True)
        for _, old_dir in finished[max_keep:]:
            shutil.rmtree(old_dir, ignore_errors=True)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _cleanup_old_ensembles(clean_staging_all=True)
    _ensure_initial_ensemble()
    yield


ENABLE_API_DOCS = os.environ.get("ENABLE_API_DOCS", "").lower() in {"1", "true"}
app = FastAPI(
    title="SynthFlowGen API",
    version="2.0.0",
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
    "ensemble_id": None,
    "updated_at": 0.0,
    "current_step": 0,
    "total_steps": 0,
    "message": "Idle",
    "last_result": None,
}


class UpscaleUploadRequest(BaseModel):
    upload_id: str
    fx: int = Field(default=2, ge=1, le=8)
    fy: int = Field(default=2, ge=1, le=8)
    fz: int = Field(default=2, ge=1, le=8)
    method: Literal[
        "cardwell_parsons",
        "flow_based",
        "harmonic_arithmetic",
        "geometric",
        "arithmetic",
        "harmonic",
    ] = "cardwell_parsons"


class UpscaleModelRequest(BaseModel):
    ensemble_id: str
    model_id: str
    fx: int = Field(default=2, ge=1, le=8)
    fy: int = Field(default=2, ge=1, le=8)
    fz: int = Field(default=1, ge=1, le=8)
    method: Literal[
        "cardwell_parsons",
        "flow_based",
        "harmonic_arithmetic",
        "geometric",
        "arithmetic",
        "harmonic",
    ] = "cardwell_parsons"
    property_name: Literal["PORO", "PERMX", "PERMY", "PERMZ", "NTG"] = "PERMX"
    layer_k: int = Field(default=1, ge=1, le=200)
    compare_flow: bool = True


class GenerateRequest(BaseModel):
    mode: Literal["builder", "deck"] = "builder"
    # Submodule 1: Cartesian educational builder
    domain_x_m: float = Field(default=1000.0, ge=100.0, le=5000.0)
    domain_y_m: float = Field(default=1000.0, ge=100.0, le=5000.0)
    domain_z_m: float = Field(default=4.0, ge=0.4, le=100.0)
    dxy_m: float = Field(default=50.0, ge=25.0, le=200.0)
    dz_mode: Literal["single", "0.4", "0.2", "0.1"] = "0.4"
    oil_viscosity: float = Field(default=2.5, ge=0.2, le=200.0)
    oil_density: float = Field(default=840.0, ge=600.0, le=980.0)
    initial_pressure: float = Field(default=250.0, ge=30.0, le=700.0)
    well_pattern: Literal["five_spot", "inverted_five_spot", "line_drive", "peripheral"] = "five_spot"
    collector_preset: Literal["balanced", "layered", "channel", "uniform"] = "balanced"
    top_depth_m: float = Field(default=2400.0, ge=200.0, le=5000.0)
    owc_depth_m: Optional[float] = Field(default=None, ge=200.0, le=6000.0)
    structure_type: Literal["flat", "anticline", "monocline", "syncline"] = "flat"
    structure_amplitude_m: float = Field(default=0.0, ge=0.0, le=150.0)
    # Oil-water relative permeability (SWOF Corey / LET)
    relperm_model: Literal["corey", "let"] = "corey"
    swc: float = Field(default=0.20, ge=0.02, le=0.45)
    sor: float = Field(default=0.25, ge=0.02, le=0.45)
    krw_max: float = Field(default=0.65, ge=0.05, le=1.0)
    kro_max: float = Field(default=1.00, ge=0.10, le=1.0)
    corey_nw: float = Field(default=2.0, ge=0.5, le=6.0)
    corey_no: float = Field(default=2.0, ge=0.5, le=6.0)
    let_lw: float = Field(default=2.0, ge=0.5, le=6.0)
    let_ew: float = Field(default=1.0, ge=0.1, le=10.0)
    let_tw: float = Field(default=2.0, ge=0.5, le=6.0)
    let_lo: float = Field(default=2.0, ge=0.5, le=6.0)
    let_eo: float = Field(default=1.0, ge=0.1, le=10.0)
    let_to: float = Field(default=2.0, ge=0.5, le=6.0)
    # Petrophysics K(phi) relationship
    perm_law: Literal["log10", "power", "exp"] = "log10"
    perm_a: Optional[float] = Field(default=None, ge=-100.0, le=1e6)
    perm_b: Optional[float] = Field(default=None, ge=-20.0, le=50.0)
    # Submodule 2: Ready Eclipse deck
    deck_source: Literal["ex1", "spe9", "spe10_model1", "upload"] = "ex1"
    upload_id: Optional[str] = None
    # Shared geostatistics & hydrodynamics
    n_models: int = Field(default=5, ge=1, le=MAX_MODELS_LIMIT)
    rx: float = Field(default=4.0, ge=0.5, le=15.0)
    ry: float = Field(default=4.0, ge=0.5, le=15.0)
    rz: float = Field(default=2.5, ge=0.5, le=10.0)
    variogram_type: Literal["exponential", "gaussian", "spherical"] = "exponential"
    perturbation_fraction: float = Field(default=0.25, ge=0.01, le=0.80)
    corr_factor: float = Field(default=0.90, ge=0.10, le=0.99)
    aniso_z: float = Field(default=0.25, ge=0.005, le=1.0)
    run_simulation: bool = True
    sim_engine: Literal["proxy"] = "proxy"
    base_seed: int = Field(default=42, ge=0, le=2**31 - 1)


@app.get("/health")
async def health_check():
    """Health check endpoint; returns 503 if baseline model failed to initialize."""
    if generator_instance is None or generator_instance.base_model is None:
        raise HTTPException(status_code=503, detail="Service unavailable: baseline model not loaded")
    return {"status": "ok", "base_model_loaded": True, "app": "SynthFlowGen"}


@app.get("/api/system")
def get_system_info():
    """Returns environment status (base model metadata, grid budget, solver info)."""
    base_loaded = generator_instance is not None and generator_instance.base_model is not None
    dimens = generator_instance.base_model["dimens"] if base_loaded else (0, 0, 0)
    props = list(generator_instance.base_model["properties"].keys()) if base_loaded else []

    return {
        "app_name": "SynthFlowGen",
        "status": "ready" if base_loaded else "degraded",
        "max_web_cells": MAX_WEB_CELLS,
        "max_upscale_upload_cells": MAX_UPSCALE_UPLOAD_CELLS,
        "max_models": MAX_MODELS_LIMIT,
        "upscale_methods": UPSCALE_METHODS,
        "solver": {"engine": "proxy", "description": "Встроенный 3D двухфазный симулятор IMPES"},
        "base_model": {
            "loaded": base_loaded,
            "title": generator_instance.base_model["meta"].get("title", "") if base_loaded else "",
            "dimens": dimens,
            "properties": props,
        },
        "builtin_decks": [
            {
                "id": k,
                "label": v["label"],
                "dimens": v["dimens"],
                "available": v["path"].is_file(),
            }
            for k, v in BUILTIN_DECKS.items()
        ],
        "calibration": generator_instance.calibration if base_loaded else {},
    }


def _copy_zip_entry_bounded(src, dst: Path, remaining_budget: int) -> int:
    """Streams a single zip member with strict actual byte-count enforcement (defeating zip bombs)."""
    written = 0
    chunk_size = 65536
    while True:
        chunk = src.read(chunk_size)
        if not chunk:
            break
        written += len(chunk)
        if written > remaining_budget:
            raise HTTPException(
                status_code=400,
                detail="Распакованный архив превышает допустимый лимит 25 МБ",
            )
        dst.write(chunk)
    return written


@app.post("/api/upload-model")
def upload_base_model(request: Request, file: UploadFile = File(...)):
    """Safely receives and parses a user-uploaded .ZIP Eclipse model for Submodule 2."""
    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(f"upload:{client_ip}", cooldown_sec=2.0)

    orig_name = file.filename or "model.zip"
    if not orig_name.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Поддерживаются только архивы формата .zip")

    raw_bytes = file.file.read(MAX_ZIP_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_ZIP_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="ZIP-архив превышает максимальный размер 5 МБ")
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Пустой файл архива")

    upload_id = f"up_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    upload_dir = _safe_path(UPLOADS_DIR, upload_id)
    upload_dir.mkdir(parents=True, exist_ok=True)

    try:
        try:
            zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
        except zipfile.BadZipFile:
            raise HTTPException(status_code=400, detail="Повреждённый ZIP-архив")

        with zf:
            infos = zf.infolist()
            if len(infos) > MAX_ZIP_FILES:
                raise HTTPException(status_code=400, detail=f"Слишком много файлов в архиве (макс. {MAX_ZIP_FILES})")

            remaining_bytes = MAX_ZIP_UNCOMPRESSED_BYTES
            extracted_files: List[Path] = []
            for info in infos:
                if info.is_dir():
                    continue
                mode_bits = (info.external_attr >> 16) & 0o170000
                if mode_bits == 0o120000:
                    raise HTTPException(status_code=400, detail="Символические ссылки в архиве запрещены")

                raw_rel = info.filename.replace("\\", "/")
                parts = [p for p in raw_rel.split("/") if p]
                if (
                    not parts
                    or raw_rel.startswith("/")
                    or any(p in {".", ".."} or ":" in p for p in parts)
                    or any(Path(p).stem.upper() in WINDOWS_RESERVED_STEMS for p in parts)
                ):
                    raise HTTPException(status_code=400, detail="Небезопасный путь или имя файла внутри архива")
                if "__MACOSX" in parts or any(p.startswith(".") for p in parts):
                    continue

                ext = Path(parts[-1]).suffix.lower()
                if ext not in ALLOWED_UPLOAD_EXTS:
                    continue

                dest = _safe_path(upload_dir, *parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, dest.open("wb") as dst:
                    written = _copy_zip_entry_bounded(src, dst, remaining_bytes)
                remaining_bytes -= written
                extracted_files.append(dest)
        raw_bytes = b""

        data_files = sorted(
            [p for p in extracted_files if p.suffix.lower() == ".data"],
            key=lambda p: (len(p.relative_to(upload_dir).parts), p.name),
        )
        if not data_files:
            raise HTTPException(status_code=400, detail="Внутри ZIP-архива не найден главный файл .DATA")

        master_data = data_files[0]

        # Enforce grid dimension ceiling BEFORE expanding/loading property arrays
        try:
            master_meta = DeckParser.parse_master_deck(master_data)
        except Exception:
            raise HTTPException(status_code=422, detail="Не удалось прочитать заголовок файла .DATA")

        dimens = master_meta.get("dimens")
        if not dimens or len(dimens) != 3 or min(dimens) <= 0:
            raise HTTPException(status_code=422, detail="В файле .DATA не найдена корректная секция DIMENS")
        nx, ny, nz = int(dimens[0]), int(dimens[1]), int(dimens[2])
        total_cells = nx * ny * nz
        if total_cells > MAX_UPSCALE_UPLOAD_CELLS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Размер сетки {nx}×{ny}×{nz} ({total_cells:,} ячеек) превышает "
                    f"максимальный лимит загрузки для апскейлинга ({MAX_UPSCALE_UPLOAD_CELLS:,})"
                ),
            )

        try:
            loaded = DeckParser.load_reservoir_model(master_data)
            props = list(loaded.get("properties", {}).keys())
            del loaded
            sim_params = parse_deck_simulation_params(master_data)
        except Exception:
            raise HTTPException(status_code=422, detail="Не удалось разобрать массивы свойств или скважины модели Eclipse")

        if "PORO" not in props:
            raise HTTPException(status_code=422, detail="В модели отсутствует массив пористости PORO")

        requires_upscaling = total_cells > MAX_WEB_CELLS
        if requires_upscaling:
            sf = suggest_upscale_factors((nx, ny, nz), MAX_WEB_CELLS)
            suggested_dimens = [
                int(np.ceil(nx / sf[0])),
                int(np.ceil(ny / sf[1])),
                int(np.ceil(nz / sf[2])),
            ]
        else:
            sf = (1, 1, 1)
            suggested_dimens = [nx, ny, nz]

        safe_label = re.sub(r"[^A-Za-z0-9_.\-\sа-яА-ЯёЁ]", "_", Path(orig_name).name)[:80]
        meta = {
            "upload_id": upload_id,
            "filename": safe_label,
            "master_rel_path": master_data.relative_to(upload_dir).as_posix(),
            "dimens": [nx, ny, nz],
            "requires_upscaling": requires_upscaling,
            "suggested_factors": list(sf),
            "suggested_dimens": suggested_dimens,
            "units": sim_params["units"],
            "has_gas": sim_params["has_gas"],
            "properties": props,
            "cell_size_m": {"dx": sim_params["dx"], "dy": sim_params["dy"], "dz": sim_params["dz"]},
            "fluid": {
                "oil_density": sim_params["oil_density"],
                "oil_viscosity": sim_params["oil_viscosity"],
                "initial_pressure": sim_params["initial_pressure"],
            },
            "n_wells": len(sim_params["wells"]),
        }
        try:
            meta_json = json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False)
        except ValueError:
            raise HTTPException(status_code=422, detail="Модель содержит некорректные числовые значения (NaN/Inf)")
        (upload_dir / "upload_meta.json").write_text(meta_json, encoding="utf-8")
        _cleanup_old_uploads()
        return meta
    except HTTPException:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise
    except OSError:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Некорректная структура или путь файла в архиве")
    except Exception as exc:
        logger.exception("Upload failed: %s", exc)
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail="Ошибка при распаковке загруженной модели")


@app.get("/api/base-slice")
def get_base_slice(property_name: str = "PORO", layer_k: int = 1):
    """Returns 2D slice for built-in baseline EX1 model layer K (1-indexed)."""
    if not generator_instance or not generator_instance.base_model:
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
        "data": slice_2d.tolist(),
    }


@app.get("/api/base-3d")
def get_base_3d(property_name: str = "PORO"):
    """Returns 3D flat grid points (X, Y, Z, Value) for built-in baseline EX1 model."""
    if not generator_instance or not generator_instance.base_model:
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
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "x": x_coords.flatten().tolist(),
        "y": y_coords.flatten().tolist(),
        "z": z_coords.flatten().tolist(),
        "values": [round(float(v), 4) for v in arr_3d.flatten()],
    }


@app.get("/api/model-3d")
def get_model_3d(ensemble_id: str, model_id: str, property_name: str = "PORO"):
    """Returns 3D grid points (X, Y, Z, Value) and metadata for a generated synthetic model."""
    prop = property_name.upper()
    if prop not in ALLOWED_PROPERTIES:
        raise HTTPException(status_code=400, detail="Unsupported property name")

    ens_dir, manifest = _load_manifest(ensemble_id)
    arr_3d, (nx, ny, nz) = _load_model_property(ens_dir, model_id, manifest, prop)

    cell_m = manifest.get("cell_size_m") or {"dx": 50.0, "dy": 50.0, "dz": 5.0}
    dx_v = float(cell_m.get("dx", 50.0))
    dy_v = float(cell_m.get("dy", 50.0))
    dz_v = float(cell_m.get("dz", 5.0))
    tops_2d = _load_model_tops(ens_dir, model_id, manifest)
    struct_info = manifest.get("structure") or {}

    z_coords, y_coords, x_coords = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    if tops_2d is not None:
        z_m_arr = tops_2d[None, :, :] + (z_coords + 0.5) * dz_v
    else:
        z_m_arr = (z_coords + 0.5) * dz_v

    x_flat = x_coords.flatten()
    y_flat = y_coords.flatten()
    z_flat = z_coords.flatten()
    z_m_flat = z_m_arr.flatten()
    v_flat = arr_3d.flatten()

    total = len(v_flat)
    downsampled = False
    if total > 12_000:
        stride = max(2, int(np.ceil(total / 12_000)))
        x_flat = x_flat[::stride]
        y_flat = y_flat[::stride]
        z_flat = z_flat[::stride]
        z_m_flat = z_m_flat[::stride]
        v_flat = v_flat[::stride]
        downsampled = True

    wells = manifest.get("wells", [])
    well_tops = []
    for w in wells:
        off = 0 if w.get("zero_based", True) else 1
        wi = int(np.clip(int(w["i"]) - off, 0, max(0, nx - 1)))
        wj = int(np.clip(int(w["j"]) - off, 0, max(0, ny - 1)))
        top_w = float(tops_2d[wj, wi]) if tops_2d is not None else 0.0
        well_tops.append(round(top_w, 2))

    return {
        "property": prop,
        "model_id": model_id,
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "dx": dx_v,
        "dy": dy_v,
        "dz": dz_v,
        "wells": wells,
        "well_tops": well_tops,
        "has_structure": tops_2d is not None,
        "structure": struct_info if struct_info else None,
        "downsampled": downsampled,
        "x": x_flat.tolist(),
        "y": y_flat.tolist(),
        "z": z_flat.tolist(),
        "z_m": [round(float(val), 2) for val in z_m_flat],
        "values": [round(float(v), 4) for v in v_flat],
    }


def _get_baseline_flow() -> Dict:
    """Computes and caches built-in EX1 proxy flow curves once (thread-safe)."""
    global _baseline_flow_cache
    with _baseline_flow_lock:
        if _baseline_flow_cache is not None:
            return _baseline_flow_cache
        if not generator_instance or not generator_instance.base_model:
            return {"time_days": [], "FOPR": [], "FWCT": []}

        props = generator_instance.base_model["properties"]
        dimens = generator_instance.base_model["dimens"]
        sim_p = generator_instance.deck_sim_params or {}
        sim = ReservoirProxySimulator(
            dimens=dimens,
            dx=float(sim_p.get("dx", 50.0)),
            dy=float(sim_p.get("dy", 50.0)),
            dz=float(sim_p.get("dz", 5.0)),
            initial_pressure=float(sim_p.get("initial_pressure", 276.0)),
            oil_viscosity=float(sim_p.get("oil_viscosity", 1.2)),
        )
        res = sim.simulate(
            props["PORO"], props["PERMX"], props["PERMY"], props["PERMZ"],
            wells=sim_p.get("wells"),
        )
        _baseline_flow_cache = {
            "time_days": res["time_days"],
            "FOPR": res["field"]["FOPR"],
            "FWCT": res["field"]["FWCT"],
        }
        return _baseline_flow_cache


@app.get("/api/flow-curves")
def get_flow_curves(ensemble_id: str, model_id: str = "SYNTH_001"):
    """Returns production curves (FOPR, FWCT) for the selected model and ensemble."""
    _validate_id(model_id, "model_id")

    ens_dir, manifest = _load_manifest(ensemble_id)
    is_ex1_deck = bool(
        manifest.get("is_ex1_baseline")
        or (manifest.get("mode") == "deck" and manifest.get("source_label") == "HEAD_OF_MODEL_1.DATA")
    )
    base = _get_baseline_flow() if is_ex1_deck else None

    csv_path = _safe_path(ens_dir, "summary_production_curves.csv")
    if not csv_path.is_file():
        return {
            "has_data": False,
            "time_days": base["time_days"] if base else [],
            "base": {"FOPR": base["FOPR"], "FWCT": base["FWCT"]} if base else None,
            "selected": None,
            "ensemble": {},
            "fluid": manifest.get("fluid", {}),
            "well_pattern": manifest.get("well_pattern", ""),
            "mode": manifest.get("mode", "deck"),
        }

    grouped: Dict[str, List[tuple]] = {}
    try:
        with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                mid = str(row["model_id"])
                grouped.setdefault(mid, []).append(
                    (
                        float(row["time_days"]),
                        round(float(row["fopr"]), 2),
                        round(float(row["fwct"]), 4),
                    )
                )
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
        "time_days": selected["time_days"] if selected else (base["time_days"] if base else []),
        "base": {"FOPR": base["FOPR"], "FWCT": base["FWCT"]} if base else None,
        "selected": selected,
        "ensemble": ensemble_curves,
        "fluid": manifest.get("fluid", {}),
        "well_pattern": manifest.get("well_pattern", ""),
        "mode": manifest.get("mode", "deck"),
    }


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/api/ensembles")
def list_ensembles():
    """Lists generated ensembles ordered newest-first."""
    with _fs_lock:
        if not OUTPUT_DIR.is_dir():
            return []

        items: List[Tuple[float, Dict]] = []
        for d in OUTPUT_DIR.iterdir():
            try:
                if not d.is_dir() or not d.name.startswith("ensemble_"):
                    continue
                man_path = d / "manifest.json"
                if not man_path.is_file():
                    continue
                mtime = d.stat().st_mtime
                manifest = json.loads(man_path.read_text(encoding="utf-8"))
                items.append(
                    (
                        mtime,
                        {
                            "id": d.name,
                            "ensemble_id": d.name,
                            "created_at": manifest.get("created_at", ""),
                            "n_models": manifest.get("n_models", 0),
                            "dimens": manifest.get("dimens", [15, 15, 6]),
                            "mode": manifest.get("mode", "deck"),
                            "source_label": manifest.get("source_label", ""),
                            "parameters": manifest.get("parameters", {}),
                        },
                    )
                )
            except (json.JSONDecodeError, OSError):
                continue

    items.sort(key=lambda pair: pair[0], reverse=True)
    return [entry for _, entry in items]


@app.get("/api/ensemble-details")
def get_ensemble_details(ensemble_id: str):
    """Returns details and models for a given ensemble (sanitizing legacy paths)."""
    ens_dir, info = _load_manifest(ensemble_id)
    info["ml_ready"] = (ens_dir / "dataset_ml_features_targets.npz").is_file()
    for m in info.get("models", []):
        mid = m.get("model_id", "")
        if mid:
            m["dir"] = mid
            m["data_file"] = f"{mid}.DATA"
    return info


@app.get("/api/model-slice")
def get_synthetic_model_slice(ensemble_id: str, model_id: str, property_name: str = "PORO", layer_k: int = 1):
    """Returns 2D slice (or X-Z vertical section when Ny==1 and Nz>1) along with well markers."""
    prop = property_name.upper()
    if prop not in ALLOWED_PROPERTIES:
        raise HTTPException(status_code=400, detail="Unsupported property name")

    ens_dir, manifest = _load_manifest(ensemble_id)
    arr_3d, (nx, ny, nz) = _load_model_property(ens_dir, model_id, manifest, prop)

    k_idx = int(np.clip(layer_k - 1, 0, nz - 1))
    if ny == 1 and nz > 1:
        plane = "xz"
        slice_2d = arr_3d[:, 0, :]
    else:
        plane = "xy"
        slice_2d = arr_3d[k_idx, :, :]

    return {
        "ensemble_id": ensemble_id,
        "model_id": model_id,
        "mode": manifest.get("mode", "deck"),
        "plane": plane,
        "property": prop,
        "layer_k": k_idx + 1,
        "nz": nz,
        "ny": ny,
        "nx": nx,
        "cell_size_m": manifest.get("cell_size_m", {"dx": 50.0, "dy": 50.0, "dz": 5.0}),
        "wells": manifest.get("wells", []),
        "min": float(np.min(arr_3d)),
        "max": float(np.max(arr_3d)),
        "data": slice_2d.tolist(),
    }


@app.get("/api/qc-diagnostic")
def get_qc_diagnostic(ensemble_id: Optional[str] = None, model_id: Optional[str] = None):
    """
    Returns comparative QC data: variograms along X, Y, Z, cross-plot points, and QC metrics.
    Supports both multi-layer (Nz > 1) and single-layer (Nz == 1) ensembles.
    """
    if ensemble_id is None and model_id is None:
        if not generator_instance or not generator_instance.base_model:
            raise HTTPException(status_code=503, detail="Base model not loaded")
        base_p = generator_instance.base_model["properties"]["PORO"]
        base_k = generator_instance.base_model["properties"]["PERMX"]
        lags_z, g_z_base = GeostatisticalEngine.compute_experimental_variogram(base_p, "z")
        lags_x, g_x_base = GeostatisticalEngine.compute_experimental_variogram(base_p, "x")
        lags_y, g_y_base = GeostatisticalEngine.compute_experimental_variogram(base_p, "y")
        return {
            "single_layer": base_p.shape[0] <= 1,
            "dimens": list(generator_instance.base_model["dimens"]),
            "lags_z": lags_z.tolist(),
            "lags_x": lags_x.tolist(),
            "lags_y": lags_y.tolist(),
            "variogram_z_base": [round(float(v), 5) for v in g_z_base],
            "variogram_x_base": [round(float(v), 5) for v in g_x_base],
            "variogram_y_base": [round(float(v), 5) for v in g_y_base],
            "variogram_z_synth": [],
            "variogram_x_synth": [],
            "variogram_y_synth": [],
            "base_scatter": {
                "poro": [round(float(v), 4) for v in base_p.flatten()[::4]],
                "permx": [round(float(v), 2) for v in base_k.flatten()[::4]],
            },
            "synth_scatter": None,
            "summary_metrics": None,
        }

    if not ensemble_id or not model_id:
        raise HTTPException(status_code=400, detail="Both ensemble_id and model_id must be specified")

    ens_dir, manifest = _load_manifest(ensemble_id)
    synth_p, (nx, ny, nz) = _load_model_property(ens_dir, model_id, manifest, "PORO")
    synth_k, _ = _load_model_property(ens_dir, model_id, manifest, "PERMX")
    try:
        synth_kz, _ = _load_model_property(ens_dir, model_id, manifest, "PERMZ")
    except HTTPException:
        synth_kz = None

    lags_z, g_z_synth = GeostatisticalEngine.compute_experimental_variogram(synth_p, "z")
    lags_x, g_x_synth = GeostatisticalEngine.compute_experimental_variogram(synth_p, "x")
    lags_y, g_y_synth = GeostatisticalEngine.compute_experimental_variogram(synth_p, "y")

    is_ex1 = bool(
        manifest.get("is_ex1_baseline")
        or (manifest.get("mode") == "deck" and manifest.get("source_label") == "HEAD_OF_MODEL_1.DATA")
    )
    base_props = generator_instance.base_model["properties"] if (is_ex1 and generator_instance and generator_instance.base_model) else None

    props_to_check = {"PORO": synth_p, "PERMX": synth_k}
    if synth_kz is not None:
        props_to_check["PERMZ"] = synth_kz
    qc_res = ReservoirValidator.validate_property_set(props_to_check, base_props)
    m = qc_res.get("metrics", {})
    v = m.get("variogram", {})

    summary_metrics = {
        "score": qc_res.get("score", 100),
        "status": qc_res.get("status", "PASS"),
        "single_layer": nz <= 1,
        "vertical_continuity": v.get("vertical_continuity", "SINGLE_LAYER" if nz <= 1 else "PRESERVED"),
        "z_lag1_ratio": v.get("z_lag1_ratio"),
        "x_lag1_ratio": v.get("x_lag1_ratio"),
        "y_lag1_ratio": v.get("y_lag1_ratio"),
        "petro_corr_r": m.get("petro_corr_r", 0.0),
        "anisotropy_kz_kx": m.get("anisotropy_kz_kx", 0.0),
        "poro_mean": round(float(np.mean(synth_p)), 4),
        "permx_mean": round(float(np.mean(synth_k)), 1),
    }

    sample_stride = max(1, (nx * ny * nz) // 350)
    synth_scatter = {
        "poro": [round(float(val), 4) for val in synth_p.flatten()[::sample_stride]],
        "permx": [round(float(val), 2) for val in synth_k.flatten()[::sample_stride]],
    }

    g_z_base = np.array([])
    g_x_base = np.array([])
    g_y_base = np.array([])
    base_scatter = None
    if is_ex1 and base_props is not None:
        base_p = base_props["PORO"]
        base_k = base_props["PERMX"]
        _, g_z_base = GeostatisticalEngine.compute_experimental_variogram(base_p, "z")
        _, g_x_base = GeostatisticalEngine.compute_experimental_variogram(base_p, "x")
        _, g_y_base = GeostatisticalEngine.compute_experimental_variogram(base_p, "y")
        base_scatter = {
            "poro": [round(float(val), 4) for val in base_p.flatten()[::4]],
            "permx": [round(float(val), 2) for val in base_k.flatten()[::4]],
        }

    petro_info = manifest.get("petrophysics") or {}
    petro_law = str(petro_info.get("law", "log10"))
    petro_a = petro_info.get("a")
    petro_b = petro_info.get("b")
    phi_min = max(0.02, float(np.min(synth_p)) - 0.01)
    phi_max = min(0.45, max(phi_min + 0.05, float(np.max(synth_p)) + 0.01))
    phi_grid = np.linspace(phi_min, phi_max, 40)
    k_grid = PetrophysicsEngine.evaluate_perm_curve(phi_grid, perm_law=petro_law, perm_a=petro_a, perm_b=petro_b)
    law_labels = {
        "log10": "lg(K) = a·φ + b",
        "power": "K = a·φ^b",
        "exp": "K = a·exp(b·φ)",
    }

    return {
        "single_layer": nz <= 1,
        "mode": manifest.get("mode", "deck"),
        "dimens": [nx, ny, nz],
        "lags_z": lags_z.tolist(),
        "lags_x": lags_x.tolist(),
        "lags_y": lags_y.tolist(),
        "variogram_z_base": [round(float(val), 5) for val in g_z_base],
        "variogram_x_base": [round(float(val), 5) for val in g_x_base],
        "variogram_y_base": [round(float(val), 5) for val in g_y_base],
        "variogram_z_synth": [round(float(val), 5) for val in g_z_synth] if len(g_z_synth) else [],
        "variogram_x_synth": [round(float(val), 5) for val in g_x_synth] if len(g_x_synth) else [],
        "variogram_y_synth": [round(float(val), 5) for val in g_y_synth] if len(g_y_synth) else [],
        "base_scatter": base_scatter,
        "synth_scatter": synth_scatter,
        "petro_curve": {
            "law": petro_law,
            "a": petro_a,
            "b": petro_b,
            "label": f"Тренд {law_labels.get(petro_law, petro_law)}",
            "poro": [round(float(val), 4) for val in phi_grid],
            "permx": [round(float(val), 2) for val in k_grid],
        },
        "relperm": manifest.get("relperm"),
        "summary_metrics": summary_metrics,
    }


# ==========================================
# Text Files & Export APIs
# ==========================================

@app.get("/api/file-list")
def list_model_files(ensemble_id: str, model_id: str):
    """Returns list of generated text files (.DATA, .INC, .SCH, .CSV, .JSON, .TXT, .GRDECL)."""
    _validate_id(ensemble_id, "ensemble_id")
    _validate_id(model_id, "model_id")
    ens_dir = _safe_path(OUTPUT_DIR, ensemble_id)
    model_dir = _safe_path(ens_dir, model_id)
    if not model_dir.is_dir():
        raise HTTPException(status_code=404, detail="Model folder not found")

    files = []
    data_file = _safe_path(model_dir, f"{model_id}.DATA")
    if data_file.is_file() and not data_file.is_symlink():
        files.append(
            {
                "name": data_file.name,
                "rel_path": data_file.name,
                "type": "data",
                "size_bytes": data_file.stat().st_size,
            }
        )

    for f in sorted(model_dir.rglob("*")):
        if not f.is_file() or f.is_symlink():
            continue
        if f.resolve() == data_file.resolve():
            continue
        if f.suffix.lower() in ALLOWED_TEXT_EXTS:
            rel = f.relative_to(model_dir).as_posix()
            files.append(
                {
                    "name": f.name,
                    "rel_path": rel,
                    "type": f.suffix.lower().replace(".", ""),
                    "size_bytes": f.stat().st_size,
                }
            )

    for ens_artifact, ftype in (("summary_production_curves.csv", "csv"), ("manifest.json", "json")):
        art_file = _safe_path(ens_dir, ens_artifact)
        if art_file.is_file() and not art_file.is_symlink():
            files.append(
                {
                    "name": art_file.name,
                    "rel_path": art_file.name,
                    "type": ftype,
                    "size_bytes": art_file.stat().st_size,
                }
            )

    return files


@app.get("/api/file-content")
def get_file_content(ensemble_id: str, model_id: str, rel_path: str):
    """Returns text content (first 150 lines) of a generated .DATA, .INC, .SCH, .CSV, .JSON, .TXT, or .GRDECL file."""
    _validate_id(ensemble_id, "ensemble_id")
    _validate_id(model_id, "model_id")
    ens_dir = _safe_path(OUTPUT_DIR, ensemble_id)
    model_dir = _safe_path(ens_dir, model_id)
    target_file = _safe_path(model_dir, rel_path)
    if target_file.suffix.lower() not in ALLOWED_TEXT_EXTS:
        raise HTTPException(status_code=403, detail="File type not permitted for preview")
    if not target_file.is_file():
        if rel_path in {"summary_production_curves.csv", "manifest.json"}:
            target_file = _safe_path(ens_dir, rel_path)
        if not target_file.is_file():
            raise HTTPException(status_code=404, detail="File not found")

    if target_file.is_symlink():
        raise HTTPException(status_code=403, detail="File type not permitted for preview")
    if target_file.stat().st_size > MAX_PREVIEW_BYTES:
        raise HTTPException(status_code=413, detail="File too large for inline preview")

    lines = []
    truncated = False
    with target_file.open("r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if i >= 150:
                truncated = True
                break
            lines.append(line.rstrip("\r\n"))

    return {
        "filename": target_file.name,
        "size_bytes": target_file.stat().st_size,
        "truncated": truncated,
        "content": "\n".join(lines),
    }


@app.get("/api/export-zip")
def export_ensemble_zip(request: Request, ensemble_id: str, model_id: Optional[str] = None):
    """Streams a ZIP archive of a single model or the entire ensemble (bounded memory spool)."""
    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(f"export:{client_ip}", cooldown_sec=UPSCALE_COOLDOWN_SEC)

    _validate_id(ensemble_id, "ensemble_id")
    ens_dir = _safe_path(OUTPUT_DIR, ensemble_id)
    if model_id:
        _validate_id(model_id, "model_id")
        target_path = _safe_path(ens_dir, model_id)
        archive_name = f"{re.sub(r'[^A-Za-z0-9_.-]', '_', ensemble_id)}_{re.sub(r'[^A-Za-z0-9_.-]', '_', model_id)}.zip"
    else:
        target_path = ens_dir
        archive_name = f"{re.sub(r'[^A-Za-z0-9_.-]', '_', ensemble_id)}_all_models.zip"

    if not target_path.is_dir():
        raise HTTPException(status_code=404, detail="Target model or ensemble directory not found")

    spool = tempfile.SpooledTemporaryFile(max_size=2 * 1024 * 1024)
    try:
        allowed_zip_exts = ALLOWED_TEXT_EXTS | {".npz"}
        with zipfile.ZipFile(spool, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(target_path.rglob("*")):
                if f.is_file() and not f.is_symlink() and f.suffix.lower() in allowed_zip_exts:
                    rel_in_zip = f.relative_to(target_path)
                    z.write(f, arcname=rel_in_zip.as_posix())
        spool.seek(0)
    except Exception:
        spool.close()
        raise

    def _stream_and_close():
        try:
            while chunk := spool.read(65536):
                yield chunk
        finally:
            spool.close()

    return StreamingResponse(
        _stream_and_close(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{archive_name}"'},
    )


@app.get("/api/download-single-file")
def download_single_file(ensemble_id: str, model_id: str, rel_path: str):
    """Directly downloads a single allowed text file."""
    _validate_id(ensemble_id, "ensemble_id")
    _validate_id(model_id, "model_id")
    ens_dir = _safe_path(OUTPUT_DIR, ensemble_id)
    model_dir = _safe_path(ens_dir, model_id)
    target_file = _safe_path(model_dir, rel_path)
    if not target_file.is_file():
        if rel_path in {"summary_production_curves.csv", "manifest.json"}:
            target_file = _safe_path(ens_dir, rel_path)
        if not target_file.is_file():
            raise HTTPException(status_code=404, detail="File not found")

    if target_file.is_symlink() or target_file.suffix.lower() not in ALLOWED_TEXT_EXTS:
        raise HTTPException(status_code=403, detail="File type not permitted for download")

    return FileResponse(path=str(target_file), filename=target_file.name, media_type="text/plain")


# ==========================================
# Upscaling Endpoints
# ==========================================

def _load_full_model_props(
    ens_dir: Path,
    model_id: str,
    manifest: Dict,
) -> Tuple[Dict[str, np.ndarray], Tuple[int, int, int]]:
    """Loads PORO, PERMX, PERMY, PERMZ, NTG (synthesizing missing secondary cubes cleanly)."""
    poro, dimens = _load_model_property(ens_dir, model_id, manifest, "PORO")
    try:
        permx, _ = _load_model_property(ens_dir, model_id, manifest, "PERMX")
    except HTTPException:
        permx = np.maximum(1.0, 10.0 ** (6.0 * poro + 0.8))

    props: Dict[str, np.ndarray] = {"PORO": poro, "PERMX": permx}
    try:
        permy, _ = _load_model_property(ens_dir, model_id, manifest, "PERMY")
    except HTTPException:
        permy = permx * 0.85
    try:
        permz, _ = _load_model_property(ens_dir, model_id, manifest, "PERMZ")
    except HTTPException:
        permz = permx * 0.20
    try:
        ntg, _ = _load_model_property(ens_dir, model_id, manifest, "NTG")
    except HTTPException:
        ntg = np.full_like(poro, 0.85)

    props["PERMY"] = permy
    props["PERMZ"] = permz
    props["NTG"] = ntg
    return props, dimens


def _resolve_model_timesteps(ens_dir: Path, model_id: str) -> List[float]:
    csv_file = ens_dir / "summary_production_curves.csv"
    if csv_file.is_file():
        steps: List[float] = []
        try:
            with csv_file.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if row.get("model_id") == model_id:
                        steps.append(float(row["time_days"]))
        except (OSError, ValueError, KeyError):
            steps = []
        if steps:
            return sorted(set(steps))
    return [float(30 * m) for m in range(1, 25)]


def _load_cached_model_flow(ens_dir: Path, model_id: str) -> Optional[Dict]:
    csv_file = ens_dir / "summary_production_curves.csv"
    if not csv_file.is_file():
        return None
    rows: List[Tuple[float, float, float]] = []
    try:
        with csv_file.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("model_id") == model_id:
                    rows.append((float(row["time_days"]), float(row["fopr"]), float(row["fwct"])))
    except (OSError, ValueError, KeyError):
        return None
    if not rows:
        return None
    rows.sort(key=lambda r: r[0])
    return {
        "time_days": [r[0] for r in rows],
        "FOPR": [r[1] for r in rows],
        "FWCT": [r[2] for r in rows],
    }


@app.post("/api/upscale-upload")
def upscale_uploaded_model(req: UpscaleUploadRequest, request: Request):
    """Upscale a large uploaded Eclipse deck down to <= MAX_WEB_CELLS and save as ready upload."""
    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(f"upscale_up:{client_ip}", cooldown_sec=UPSCALE_COOLDOWN_SEC)

    _validate_id(req.upload_id, "upload_id")
    staging_dir = OUTPUT_DIR / f"_stage_up_{uuid.uuid4().hex[:8]}"
    new_up_dir: Optional[Path] = None

    with _upscale_slot():
        try:
            staged_master, orig_filename = _stage_uploaded_deck(
                req.upload_id, staging_dir, allow_requires_upscaling=True
            )
            meta_pre = DeckParser.parse_master_deck(staged_master)
            pre_dim = meta_pre.get("dimens")
            if not pre_dim or len(pre_dim) != 3 or min(pre_dim) <= 0:
                raise HTTPException(status_code=422, detail="В файле .DATA не найдена корректная секция DIMENS")
            pnx, pny, pnz = int(pre_dim[0]), int(pre_dim[1]), int(pre_dim[2])
            if pnx * pny * pnz > MAX_UPSCALE_UPLOAD_CELLS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Размер сетки превышает лимит {MAX_UPSCALE_UPLOAD_CELLS:,} ячеек",
                )

            # Pre-check coarse ceiling BEFORE allocating or running any solves
            pred_cnx = math.ceil(pnx / min(req.fx, pnx))
            pred_cny = math.ceil(pny / min(req.fy, pny))
            pred_cnz = math.ceil(pnz / min(req.fz, pnz))
            if pred_cnx * pred_cny * pred_cnz > MAX_WEB_CELLS:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"После укрупнения {req.fx}×{req.fy}×{req.fz} сетка "
                        f"{pred_cnx}×{pred_cny}×{pred_cnz} ({pred_cnx * pred_cny * pred_cnz:,} ячеек) "
                        f"всё ещё превышает лимит {MAX_WEB_CELLS:,}. Увеличьте коэффициенты укрупнения."
                    ),
                )

            loaded = DeckParser.load_reservoir_model(staged_master)
            sim_params = parse_deck_simulation_params(staged_master)
            raw_props = loaded.get("properties", {})
            if "PORO" not in raw_props:
                raise HTTPException(status_code=422, detail="В модели отсутствует массив PORO")

            poro = raw_props["PORO"]
            permx = raw_props.get("PERMX")
            if permx is None:
                permx = np.maximum(1.0, 10.0 ** (6.0 * poro + 0.8))
            full_props: Dict[str, np.ndarray] = {
                "PORO": poro,
                "PERMX": permx,
                "PERMY": raw_props.get("PERMY", permx * 0.85),
                "PERMZ": raw_props.get("PERMZ", permx * 0.20),
                "NTG": raw_props.get("NTG", np.full_like(poro, 0.85)),
            }

            nx, ny, nz = loaded["dimens"]
            del loaded
            cell_sizes = (float(sim_params["dx"]), float(sim_params["dy"]), float(sim_params["dz"]))
            up_res = ReservoirUpscaler.upscale_properties(
                full_props,
                factors=(req.fx, req.fy, req.fz),
                method=req.method,
                cell_size_m=cell_sizes,
            )
            cnx, cny, cnz = up_res["coarse_dimens"]
            coarse_wells = ReservoirUpscaler.remap_wells(sim_params["wells"], (nx, ny, nz), up_res["partitions"])
            dx_c, dy_c, dz_c = up_res["cell_size_m_coarse"]

            new_upload_id = f"up_upscaled_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            new_up_dir = _safe_path(UPLOADS_DIR, new_upload_id)
            grid_dir = new_up_dir / "GRID"
            grid_dir.mkdir(parents=True, exist_ok=True)

            model_stem = "UPSCALED_BASE"
            for kw, arr in up_res["properties"].items():
                DeckParser.write_property_inc(grid_dir / f"{model_stem}_{kw}.inc", kw, arr)

            new_master = write_cartesian_deck(
                model_dir=new_up_dir,
                model_name=model_stem,
                dimens=(cnx, cny, cnz),
                dx=dx_c,
                dy=dy_c,
                dz=dz_c,
                oil_density=float(sim_params["oil_density"]),
                oil_viscosity=float(sim_params["oil_viscosity"]),
                initial_pressure=float(sim_params["initial_pressure"]),
                wells=coarse_wells,
                dxv=up_res.get("dxv_coarse"),
                dyv=up_res.get("dyv_coarse"),
                dzv=up_res.get("dzv_coarse"),
            )

            base_stem = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(orig_filename).stem)[:45]
            meta = {
                "upload_id": new_upload_id,
                "filename": f"{base_stem}_up_{cnx}x{cny}x{cnz}.zip"[:80],
                "master_rel_path": new_master.name,
                "dimens": [cnx, cny, cnz],
                "requires_upscaling": False,
                "suggested_factors": [1, 1, 1],
                "suggested_dimens": [cnx, cny, cnz],
                "upscaled_from": {
                    "upload_id": req.upload_id,
                    "fine_dimens": [nx, ny, nz],
                    "factors": [req.fx, req.fy, req.fz],
                    "method": req.method,
                    "metrics": up_res["metrics"],
                },
                "units": "METRIC",
                "has_gas": False,
                "properties": list(up_res["properties"].keys()),
                "cell_size_m": {"dx": dx_c, "dy": dy_c, "dz": dz_c},
                "fluid": {
                    "oil_density": sim_params["oil_density"],
                    "oil_viscosity": sim_params["oil_viscosity"],
                    "initial_pressure": sim_params["initial_pressure"],
                },
                "n_wells": len(coarse_wells),
            }
            meta_json = json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False)
            (new_up_dir / "upload_meta.json").write_text(meta_json, encoding="utf-8")
            _cleanup_old_uploads()
            return meta
        except HTTPException:
            if new_up_dir is not None:
                shutil.rmtree(new_up_dir, ignore_errors=True)
            raise
        except ValueError as exc:
            if new_up_dir is not None:
                shutil.rmtree(new_up_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            if new_up_dir is not None:
                shutil.rmtree(new_up_dir, ignore_errors=True)
            logger.exception("Upload upscaling failed: %s", exc)
            raise HTTPException(status_code=500, detail="Ошибка при апскейлинге загруженной модели")
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)
            gc.collect()


@app.post("/api/upscale-model")
def upscale_existing_model(req: UpscaleModelRequest, request: Request):
    """Compute fine vs upscaled slices, QA metrics, and IMPES flow comparison for a generated model."""
    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(f"upscale_model:{client_ip}", cooldown_sec=UPSCALE_COOLDOWN_SEC)

    if req.fx == 1 and req.fy == 1 and req.fz == 1:
        raise HTTPException(status_code=400, detail="Выберите коэффициент укрупнения > 1 хотя бы по одной оси.")

    with _upscale_slot():
        try:
            ens_dir, manifest = _load_manifest(req.ensemble_id)
            props, (nx, ny, nz) = _load_full_model_props(ens_dir, req.model_id, manifest)
            cs = manifest.get("cell_size_m") or {}
            dx = float(cs.get("dx", 50.0))
            dy = float(cs.get("dy", 50.0))
            dz = float(cs.get("dz", 5.0))

            up_res = ReservoirUpscaler.upscale_properties(
                props,
                factors=(req.fx, req.fy, req.fz),
                method=req.method,
                cell_size_m=(dx, dy, dz),
            )
            cnx, cny, cnz = up_res["coarse_dimens"]
            dx_c, dy_c, dz_c = up_res["cell_size_m_coarse"]

            z_parts = up_res["partitions"][0]
            k_map = [0] * nz
            for kc, (z0, z1) in enumerate(z_parts):
                for idx in range(z0, z1):
                    k_map[idx] = kc

            k_fine = int(np.clip(req.layer_k - 1, 0, nz - 1))
            k_coarse = int(np.clip(k_map[k_fine], 0, cnz - 1))
            if ny == 1 and nz > 1:
                plane = "xz"
                fine_slice = props[req.property_name][:, 0, :]
                coarse_slice = up_res["properties"][req.property_name][:, 0, :]
            else:
                plane = "xy"
                fine_slice = props[req.property_name][k_fine, :, :]
                coarse_slice = up_res["properties"][req.property_name][k_coarse, :, :]

            flow_comparison = None
            if req.compare_flow:
                fluid = manifest.get("fluid") or {}
                p_init = float(fluid.get("initial_pressure", 250.0))
                mu_o = float(fluid.get("oil_viscosity", 2.0))
                relperm_cfg = manifest.get("relperm")
                struct_info = manifest.get("structure") or {}
                top_depth_v = float(struct_info.get("top_depth_m") or 2400.0)
                owc_v = struct_info.get("owc_depth_m")
                fine_tops = _load_model_tops(ens_dir, req.model_id, manifest)
                coarse_tops = _coarsen_tops_2d(fine_tops, up_res["partitions"])
                raw_wells = manifest.get("wells")
                if not raw_wells:
                    from engine.deck_builder import generate_well_pattern
                    raw_wells = generate_well_pattern(nx, ny, nz, "five_spot", p_init)
                coarse_wells = ReservoirUpscaler.remap_wells(raw_wells, (nx, ny, nz), up_res["partitions"])
                t_steps = _resolve_model_timesteps(ens_dir, req.model_id)

                cached_fine = _load_cached_model_flow(ens_dir, req.model_id)
                if cached_fine is not None and len(cached_fine["time_days"]) == len(t_steps):
                    fine_field = cached_fine
                    time_days = cached_fine["time_days"]
                else:
                    fine_sim = ReservoirProxySimulator(
                        dimens=(nx, ny, nz),
                        dx=dx,
                        dy=dy,
                        dz=dz,
                        initial_pressure=p_init,
                        oil_viscosity=mu_o,
                        relperm_config=relperm_cfg,
                        top_depth=top_depth_v,
                        owc_depth=owc_v,
                        tops_2d=fine_tops,
                    )
                    fine_sim_res = fine_sim.simulate(
                        props["PORO"], props["PERMX"], props["PERMY"], props["PERMZ"],
                        timesteps_days=t_steps, wells=raw_wells,
                    )
                    fine_field = fine_sim_res["field"]
                    time_days = fine_sim_res["time_days"]

                coarse_sim = ReservoirProxySimulator(
                    dimens=(cnx, cny, cnz),
                    dx=dx_c,
                    dy=dy_c,
                    dz=dz_c,
                    initial_pressure=p_init,
                    oil_viscosity=mu_o,
                    relperm_config=relperm_cfg,
                    top_depth=top_depth_v,
                    owc_depth=owc_v,
                    tops_2d=coarse_tops,
                )
                coarse_flow = coarse_sim.simulate(
                    up_res["properties"]["PORO"],
                    up_res["properties"]["PERMX"],
                    up_res["properties"]["PERMY"],
                    up_res["properties"]["PERMZ"],
                    timesteps_days=time_days,
                    wells=coarse_wells,
                )
                f_fopr = np.asarray(fine_field["FOPR"], dtype=np.float64)
                c_fopr = np.asarray(coarse_flow["field"]["FOPR"], dtype=np.float64)
                f_fwct = np.asarray(fine_field["FWCT"], dtype=np.float64)
                c_fwct = np.asarray(coarse_flow["field"]["FWCT"], dtype=np.float64)

                valid_mask = np.abs(f_fopr) > 1e-6
                if np.any(valid_mask):
                    fopr_mape = float(
                        np.mean(np.abs(c_fopr[valid_mask] - f_fopr[valid_mask]) / np.abs(f_fopr[valid_mask])) * 100.0
                    )
                else:
                    fopr_mape = 0.0
                # FWCT is in [0, 1] fraction; express MAE in percentage points matching the 0..100% chart
                fwct_mae = float(np.mean(np.abs(c_fwct - f_fwct))) * 100.0
                if not np.isfinite(fopr_mape):
                    fopr_mape = 0.0
                if not np.isfinite(fwct_mae):
                    fwct_mae = 0.0

                flow_comparison = {
                    "time_days": time_days,
                    "fine": {"FOPR": fine_field["FOPR"], "FWCT": fine_field["FWCT"]},
                    "coarse": {"FOPR": coarse_flow["field"]["FOPR"], "FWCT": coarse_flow["field"]["FWCT"]},
                    "fopr_mape_pct": round(fopr_mape, 2),
                    "fwct_mae_pct": round(fwct_mae, 2),
                }

            return {
                "ensemble_id": req.ensemble_id,
                "model_id": req.model_id,
                "method": req.method,
                "method_label": UPSCALE_METHODS[req.method],
                "property_name": req.property_name,
                "plane": plane,
                "fine_dimens": [nx, ny, nz],
                "coarse_dimens": [cnx, cny, cnz],
                "fine_cell_m": [round(dx, 3), round(dy, 3), round(dz, 3)],
                "coarse_cell_m": list(up_res["cell_size_m_coarse"]),
                "layer_k_fine": k_fine + 1,
                "layer_k_coarse": k_coarse + 1,
                "metrics": up_res["metrics"],
                "fine_slice": np.round(fine_slice, 4).tolist(),
                "coarse_slice": np.round(coarse_slice, 4).tolist(),
                "flow_comparison": flow_comparison,
            }
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            logger.exception("Model upscaling failed: %s", exc)
            raise HTTPException(status_code=500, detail="Ошибка при выполнении апскейлинга модели")
        finally:
            gc.collect()


@app.get("/api/export-upscaled-zip")
def export_upscaled_zip(
    request: Request,
    ensemble_id: str,
    model_id: str,
    fx: int = 2,
    fy: int = 2,
    fz: int = 1,
    method: str = "cardwell_parsons",
):
    """Exports an upscaled standalone Cartesian Eclipse deck (.DATA + .INC) as a ZIP archive."""
    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(f"upscale_zip:{client_ip}", cooldown_sec=UPSCALE_COOLDOWN_SEC)

    if not (1 <= fx <= 8 and 1 <= fy <= 8 and 1 <= fz <= 8):
        raise HTTPException(status_code=400, detail="Коэффициенты укрупнения должны быть в диапазоне 1..8")
    if fx == 1 and fy == 1 and fz == 1:
        raise HTTPException(status_code=400, detail="Выберите коэффициент укрупнения > 1 хотя бы по одной оси.")
    if method not in UPSCALE_METHODS:
        raise HTTPException(status_code=400, detail="Неизвестный метод апскейлинга")

    with _upscale_slot():
        try:
            ens_dir, manifest = _load_manifest(ensemble_id)
            props, (nx, ny, nz) = _load_full_model_props(ens_dir, model_id, manifest)
            cs = manifest.get("cell_size_m") or {}
            dx = float(cs.get("dx", 50.0))
            dy = float(cs.get("dy", 50.0))
            dz = float(cs.get("dz", 5.0))

            up_res = ReservoirUpscaler.upscale_properties(
                props,
                factors=(fx, fy, fz),
                method=method,
                cell_size_m=(dx, dy, dz),
            )
            cnx, cny, cnz = up_res["coarse_dimens"]
            dx_c, dy_c, dz_c = up_res["cell_size_m_coarse"]

            fluid = manifest.get("fluid") or {}
            p_init = float(fluid.get("initial_pressure", 250.0))
            mu_o = float(fluid.get("oil_viscosity", 2.0))
            rho_o = float(fluid.get("oil_density", 840.0))
            raw_wells = manifest.get("wells")
            if not raw_wells:
                from engine.deck_builder import generate_well_pattern
                raw_wells = generate_well_pattern(nx, ny, nz, "five_spot", p_init)
            coarse_wells = ReservoirUpscaler.remap_wells(raw_wells, (nx, ny, nz), up_res["partitions"])
            t_steps = _resolve_model_timesteps(ens_dir, model_id)

            deck_stem = f"{re.sub(r'[^A-Za-z0-9_-]', '_', model_id)}_UPSCALED"
            archive_name = f"{re.sub(r'[^A-Za-z0-9_.-]', '_', ensemble_id)}_{re.sub(r'[^A-Za-z0-9_.-]', '_', model_id)}_upscaled_{fx}x{fy}x{fz}.zip"

            spool = tempfile.SpooledTemporaryFile(max_size=2 * 1024 * 1024)
            try:
                struct_info = manifest.get("structure") or {}
                top_depth_v = float(struct_info.get("top_depth_m") or 2400.0)
                owc_v = struct_info.get("owc_depth_m")
                fine_tops = _load_model_tops(ens_dir, model_id, manifest)
                coarse_tops = _coarsen_tops_2d(fine_tops, up_res["partitions"])
                relperm_cfg = manifest.get("relperm")
                with tempfile.TemporaryDirectory() as tmp_dir:
                    out_path = Path(tmp_dir)
                    grid_dir = out_path / "GRID"
                    grid_dir.mkdir(parents=True, exist_ok=True)
                    for kw, arr in up_res["properties"].items():
                        DeckParser.write_property_inc(grid_dir / f"{deck_stem}_{kw}.inc", kw, arr)
                    write_cartesian_deck(
                        model_dir=out_path,
                        model_name=deck_stem,
                        dimens=(cnx, cny, cnz),
                        dx=dx_c,
                        dy=dy_c,
                        dz=dz_c,
                        oil_density=rho_o,
                        oil_viscosity=mu_o,
                        initial_pressure=p_init,
                        wells=coarse_wells,
                        timesteps_days=t_steps,
                        top_depth=top_depth_v,
                        dxv=up_res.get("dxv_coarse"),
                        dyv=up_res.get("dyv_coarse"),
                        dzv=up_res.get("dzv_coarse"),
                        owc_depth=owc_v,
                        tops_2d=coarse_tops,
                        relperm_config=relperm_cfg,
                    )
                    with zipfile.ZipFile(spool, "w", zipfile.ZIP_DEFLATED) as zf:
                        for f in sorted(out_path.rglob("*")):
                            if f.is_file() and f.suffix.lower() in ALLOWED_TEXT_EXTS:
                                zf.write(f, arcname=f.relative_to(out_path).as_posix())
                spool.seek(0)
            except Exception:
                spool.close()
                raise

            def _stream_and_close():
                try:
                    while chunk := spool.read(65536):
                        yield chunk
                finally:
                    spool.close()

            return StreamingResponse(
                _stream_and_close(),
                media_type="application/zip",
                headers={"Content-Disposition": f'attachment; filename="{archive_name}"'},
            )
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            logger.exception("Upscaled ZIP export failed: %s", exc)
            raise HTTPException(status_code=500, detail="Ошибка при экспорте укрупнённой модели")


# ==========================================
# Generation Task
# ==========================================

def _stage_uploaded_deck(
    upload_id: str,
    staging_dir: Path,
    allow_requires_upscaling: bool = False,
) -> Tuple[Path, str]:
    """Safely validates metadata/grid limits and copies an uploaded model directory into staging_dir under _fs_lock."""
    _validate_id(upload_id, "upload_id")
    with _fs_lock:
        up_dir = _safe_path(UPLOADS_DIR, upload_id)
        meta_file = _safe_path(up_dir, "upload_meta.json")
        if not meta_file.is_file():
            raise HTTPException(status_code=404, detail="Загруженная модель не найдена или устарела")
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            raise HTTPException(status_code=422, detail="Повреждённые метаданные загруженной модели")

        if not allow_requires_upscaling:
            dims = meta.get("dimens")
            if not isinstance(dims, list) or len(dims) != 3 or min(int(x) for x in dims) <= 0:
                raise HTTPException(status_code=422, detail="Повреждённые размеры сетки в метаданных модели")
            if meta.get("requires_upscaling") or (int(dims[0]) * int(dims[1]) * int(dims[2]) > MAX_WEB_CELLS):
                raise HTTPException(
                    status_code=400,
                    detail="Загруженная модель превышает лимит 20 000 ячеек — сначала выполните апскейлинг.",
                )

        master_rel = meta.get("master_rel_path", "")
        _safe_path(up_dir, master_rel)  # validate rel path before copy
        shutil.copytree(up_dir, staging_dir, dirs_exist_ok=True)
    staged_master = _safe_path(staging_dir, master_rel)
    if not staged_master.is_file():
        raise HTTPException(status_code=404, detail="Файл .DATA загруженной модели не найден")
    return staged_master, meta.get("filename", upload_id)


def _run_batch_task(
    req: GenerateRequest,
    ensemble_id: str,
    staged_base_path: Optional[Path],
    staged_dir: Optional[Path],
    source_label: str,
):
    def progress(step, total, msg):
        with _generation_lock:
            generation_status["updated_at"] = time.monotonic()
            generation_status["current_step"] = step
            generation_status["total_steps"] = total
            generation_status["message"] = msg

    target_dir = OUTPUT_DIR / ensemble_id
    try:
        active_gen = generator_instance
        if req.mode == "deck" and staged_base_path is not None:
            active_gen = SyntheticDataGenerator(base_model_path=staged_base_path)

        relperm_cfg = {
            "model": req.relperm_model,
            "swc": req.swc,
            "sor": req.sor,
            "krw_max": req.krw_max,
            "kro_max": req.kro_max,
            "nw": req.corey_nw,
            "no": req.corey_no,
            "lw": req.let_lw,
            "ew": req.let_ew,
            "tw": req.let_tw,
            "lo": req.let_lo,
            "eo": req.let_eo,
            "to": req.let_to,
        }

        res = active_gen.generate_ensemble(
            n_models=req.n_models,
            rx=req.rx,
            ry=req.ry,
            rz=req.rz,
            variogram_type=req.variogram_type,
            perturbation_fraction=req.perturbation_fraction,
            corr_factor=req.corr_factor,
            aniso_z=req.aniso_z,
            run_simulation=req.run_simulation,
            sim_engine="proxy",
            base_seed=req.base_seed,
            output_dir=target_dir,
            progress_callback=progress,
            mode=req.mode,
            domain_x_m=req.domain_x_m,
            domain_y_m=req.domain_y_m,
            domain_z_m=req.domain_z_m,
            dxy_m=req.dxy_m,
            dz_mode=req.dz_mode,
            oil_viscosity=req.oil_viscosity,
            oil_density=req.oil_density,
            initial_pressure=req.initial_pressure,
            well_pattern=req.well_pattern,
            collector_preset=req.collector_preset,
            source_model_label=source_label,
            top_depth_m=req.top_depth_m,
            owc_depth_m=req.owc_depth_m,
            structure_type=req.structure_type,
            structure_amplitude_m=req.structure_amplitude_m,
            relperm_config=relperm_cfg,
            perm_law=req.perm_law,
            perm_a=req.perm_a,
            perm_b=req.perm_b,
        )
        _cleanup_old_ensembles(max_keep=MAX_KEPT_ENSEMBLES)
        safe_result = {
            "success": True,
            "ensemble_id": ensemble_id,
            "n_generated": res.get("n_generated", req.n_models),
            "models": res.get("models", []),
        }
        with _generation_lock:
            generation_status["updated_at"] = time.monotonic()
            generation_status["last_result"] = safe_result
            generation_status["message"] = "Completed successfully!"
    except Exception as exc:
        logger.exception("Ensemble generation failed: %s", exc)
        shutil.rmtree(target_dir, ignore_errors=True)
        with _generation_lock:
            generation_status["updated_at"] = time.monotonic()
            generation_status["last_result"] = None
            generation_status["message"] = "Ошибка при генерации ансамбля моделей. Проверьте исходные параметры."
    finally:
        if staged_dir is not None:
            shutil.rmtree(staged_dir, ignore_errors=True)
        gc.collect()
        with _generation_lock:
            generation_status["is_running"] = False
            generation_status["updated_at"] = time.monotonic()


@app.post("/api/generate")
def start_generation(req: GenerateRequest, background_tasks: BackgroundTasks, request: Request):
    """Triggers batch generation of synthetic models with grid guard, rate-limit, and concurrency lock."""
    if generator_instance is None:
        raise HTTPException(status_code=503, detail="Generator service not initialized")

    if (req.swc + req.sor) > 0.85 + 1e-9:
        raise HTTPException(
            status_code=400,
            detail=f"Сумма Swc + Sor ({req.swc + req.sor:.2f}) не должна превышать 0.85.",
        )

    if req.mode == "builder":
        try:
            grid = compute_builder_grid(req.domain_x_m, req.domain_y_m, req.domain_z_m, req.dxy_m, req.dz_mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if int(grid["total_cells"]) > MAX_WEB_CELLS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Сетка {grid['nx']}×{grid['ny']}×{grid['nz']} ({grid['total_cells']} ячеек) "
                    f"превышает веб-лимит {MAX_WEB_CELLS}. Увеличьте шаг ячеек или уменьшите толщину пласта."
                ),
            )
    elif req.deck_source in BUILTIN_DECKS:
        if req.deck_source == "ex1" and generator_instance.base_model is None:
            raise HTTPException(status_code=503, detail="Built-in EX1 baseline model not available")
        if not BUILTIN_DECKS[req.deck_source]["path"].is_file():
            raise HTTPException(status_code=503, detail=f"Built-in {req.deck_source} deck not available")

    client_ip = request.client.host if request.client else "unknown"
    _check_rate_limit(f"gen:{client_ip}", cooldown_sec=GENERATE_COOLDOWN_SEC)

    ensemble_id = f"ensemble_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    staged_base_path: Optional[Path] = None
    staged_dir: Optional[Path] = None
    source_label = "Учебный конструктор" if req.mode == "builder" else "HEAD_OF_MODEL_1.DATA"

    if req.mode == "deck" and req.deck_source == "upload" and not req.upload_id:
        raise HTTPException(status_code=400, detail="Не выбран загруженный ZIP-архив исходной модели")

    with _generation_lock:
        if generation_status["is_running"]:
            stale_sec = time.monotonic() - float(generation_status.get("updated_at") or 0.0)
            if stale_sec <= 300.0:
                raise HTTPException(status_code=409, detail="Генерация уже выполняется.")
        generation_status["is_running"] = True
        generation_status["ensemble_id"] = ensemble_id
        generation_status["updated_at"] = time.monotonic()
        generation_status["current_step"] = 0
        generation_status["total_steps"] = req.n_models
        generation_status["last_result"] = None
        generation_status["message"] = "Запуск генерации..."

    try:
        if req.mode == "deck" and req.deck_source == "upload":
            staged_dir = OUTPUT_DIR / f"_stage_{uuid.uuid4().hex[:8]}"
            staged_base_path, source_label = _stage_uploaded_deck(
                req.upload_id, staged_dir, allow_requires_upscaling=False
            )
        elif req.mode == "deck" and req.deck_source in ("spe9", "spe10_model1"):
            # Built-in benchmark path: keep staged_dir=None so finally never deletes data/benchmarks
            staged_base_path = BUILTIN_DECKS[req.deck_source]["path"]
            source_label = BUILTIN_DECKS[req.deck_source]["label"]

        background_tasks.add_task(_run_batch_task, req, ensemble_id, staged_base_path, staged_dir, source_label)
    except Exception:
        if staged_dir is not None:
            shutil.rmtree(staged_dir, ignore_errors=True)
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
