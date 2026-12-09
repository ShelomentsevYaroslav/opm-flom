"""
Synthetic Ensemble Generator Module
Generates ensembles of geologically realistic 3D or single-layer synthetic reservoir models
either from scratch (Cartesian Educational Builder) or from an existing Eclipse .DATA deck
(built-in EX1 or user-uploaded .ZIP deck).
"""

import csv
import json
import re
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from engine.deck_builder import (
    MAX_WEB_CELLS,
    build_top_surface,
    compute_builder_grid,
    generate_well_pattern,
    parse_deck_simulation_params,
    write_cartesian_deck,
)
from engine.deck_io import DeckParser
from engine.geostats import GeostatisticalEngine
from engine.petrophysics import PetrophysicsEngine
from engine.proxy_flow import ReservoirProxySimulator
from engine.relperm import normalize_relperm_config
from engine.validator import ReservoirValidator


COLLECTOR_BUILDER_DEFAULTS: Dict[str, Dict[str, float]] = {
    "balanced": {"poro_mean": 0.22, "poro_std": 0.040, "perm_base_md": 240.0, "aniso_z": 0.25},
    "layered": {"poro_mean": 0.20, "poro_std": 0.035, "perm_base_md": 160.0, "aniso_z": 0.08},
    "channel": {"poro_mean": 0.24, "poro_std": 0.045, "perm_base_md": 380.0, "aniso_z": 0.20},
    "uniform": {"poro_mean": 0.21, "poro_std": 0.025, "perm_base_md": 200.0, "aniso_z": 0.35},
}


def _copy_deck_tree(src_dir: Path, dst_dir: Path) -> None:
    """Safely copy regular files/directories of a deck folder without following symlinks or self-nesting."""
    src_root = src_dir.resolve()
    dst_root = dst_dir.resolve()
    items = list(src_root.rglob("*"))
    for item in items:
        if item.is_symlink():
            continue
        try:
            item_res = item.resolve()
            if not item_res.is_relative_to(src_root):
                continue
            if item_res == dst_root or item_res.is_relative_to(dst_root):
                continue
        except ValueError:
            continue
        if item.name == "upload_meta.json":
            continue
        if "__MACOSX" in item.parts or any(p.startswith(".") for p in item.relative_to(src_root).parts):
            continue
        rel = item.relative_to(src_root)
        target = dst_root / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif item.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, target)


def _locate_property_includes(master_data_path: Path, meta: Dict) -> Dict[str, Path]:
    """Map PORO/PERMX/PERMY/PERMZ/NTG to safe single-array include paths inside master_data_path.parent."""
    base_dir = master_data_path.parent.resolve()
    mapping: Dict[str, Path] = {}
    used_files = set()
    target_kws = ("PORO", "PERMX", "PERMY", "PERMZ", "NTG")
    geom_kws = {"COORD", "ZCORN", "DX", "DY", "DZ", "DXV", "DYV", "DZV", "TOPS", "ACTNUM", "INCLUDE"}

    for inc_item in meta.get("includes", []):
        if isinstance(inc_item, dict):
            raw_inc = inc_item.get("raw_path") or ""
            resolved_hint = inc_item.get("resolved_path")
        else:
            raw_inc = str(inc_item)
            resolved_hint = None

        resolved: Optional[Path] = None
        if resolved_hint:
            resolved = Path(resolved_hint)
        elif raw_inc:
            try:
                resolved = DeckParser.resolve_include_path(base_dir, raw_inc)
            except ValueError:
                continue

        if not resolved or not resolved.is_file() or resolved.is_symlink():
            continue
        try:
            r_res = resolved.resolve()
            if not r_res.is_relative_to(base_dir):
                continue
        except ValueError:
            continue

        rel_to_base = r_res.relative_to(base_dir)
        if rel_to_base in used_files:
            continue

        first_token: Optional[str] = None
        has_geom = False
        array_headers: List[str] = []
        expect_array_data = False
        with r_res.open("r", encoding="utf-8", errors="ignore") as f:
            for raw_line in f:
                code = raw_line.split("--", 1)[0].strip().upper()
                if not code:
                    continue
                parts = code.split()
                if first_token is None:
                    first_token = parts[0]
                if parts[0] in geom_kws:
                    has_geom = True
                    break
                if expect_array_data and re.match(r"^[0-9.*+\-/EeDd]+$", parts[0]):
                    array_headers.append(expect_array_data_kw)
                    expect_array_data = False
                elif parts[0] in target_kws and len(parts) == 1:
                    expect_array_data = True
                    expect_array_data_kw = parts[0]
                    continue
                else:
                    expect_array_data = False
                if parts[0] in {"EQUALS", "COPY", "MULTIPLY", "ADD"} and len(parts) > 1 and parts[1] in geom_kws:
                    has_geom = True
                    break

        if has_geom:
            continue

        if first_token in target_kws and len(array_headers) <= 1 and first_token not in mapping:
            mapping[first_token] = rel_to_base
            used_files.add(rel_to_base)
            continue

        if len(array_headers) <= 1:
            for kw in target_kws:
                if kw in r_res.stem.upper() and kw not in mapping and rel_to_base not in used_files:
                    mapping[kw] = rel_to_base
                    used_files.add(rel_to_base)
                    break

    return mapping


def _patch_deck_for_missing_includes(
    deck_text: str,
    model_id: str,
    unmapped_kws: List[str],
) -> str:
    """Safely replace standalone inline property blocks (ignoring comments & modifiers) or insert INCLUDEs."""
    if not unmapped_kws:
        return deck_text

    target_set = {k.upper() for k in unmapped_kws}
    replaced = set()
    lines = deck_text.splitlines(keepends=True)
    out_lines: List[str] = []
    in_modifier = False
    in_schedule = False
    skip_until_slash = False

    modifier_kws = {"EQUALS", "COPY", "MULTIPLY", "ADD", "BOX", "DENSITY", "PVTO", "PVDO", "PVTW", "ROCK", "SWOF", "SGOF", "EQUIL"}
    stop_mod_kws = {"RUNSPEC", "GRID", "EDIT", "PROPS", "REGIONS", "SOLUTION", "SUMMARY", "SCHEDULE", "END", "ENDBOX"}

    for line in lines:
        code = line.split("--", 1)[0].strip()
        upper = code.upper()
        tokens = upper.split()

        if skip_until_slash:
            if "/" in code:
                skip_until_slash = False
            continue

        if in_modifier:
            if upper == "/" or (tokens and tokens[0] in stop_mod_kws):
                in_modifier = False
        elif tokens and tokens[0] == "SCHEDULE":
            in_schedule = True
        elif tokens and tokens[0] in modifier_kws and len(tokens) == 1:
            in_modifier = True

        if not in_modifier and not in_schedule and len(tokens) == 1 and tokens[0] in target_set and tokens[0] not in replaced:
            kw = tokens[0]
            rel_inc = f"LIBRARY_OF_MODULS/{model_id}_{kw}.inc"
            out_lines.append(f"INCLUDE\n  '{rel_inc}' /\n")
            replaced.add(kw)
            skip_until_slash = True
            continue

        out_lines.append(line)

    updated = "".join(out_lines)
    remaining_kws = [k for k in unmapped_kws if k.upper() not in replaced]
    if remaining_kws:
        joined = "\n".join(f"INCLUDE\n  'GRID/{model_id}_{k}.inc' /" for k in remaining_kws)
        if re.search(r"(?im)^\s*EDIT\b", updated):
            updated = re.sub(r"(?im)(^\s*EDIT\b)", f"{joined}\n\n\\1", updated, count=1)
        elif re.search(r"(?im)^\s*PROPS\b", updated):
            updated = re.sub(r"(?im)(^\s*PROPS\b)", f"{joined}\n\n\\1", updated, count=1)
        elif re.search(r"(?im)^\s*GRID\b", updated):
            updated = re.sub(r"(?im)(^\s*GRID\b[^\n]*\n)", f"\\1\n{joined}\n", updated, count=1)
        else:
            updated = f"{updated.rstrip()}\n{joined}\n"

    return updated


class SyntheticDataGenerator:
    """
    High-level generator orchestrating the creation of synthetic reservoir ensembles.
    Supports both Deck-Perturbation mode and Scratch Cartesian Builder mode.
    """

    def __init__(self, base_model_path: Optional[Union[str, Path]] = None):
        if base_model_path is None:
            project_root = Path(__file__).resolve().parent
            self.base_model_path = (project_root / "data" / "baseline_deck" / "HEAD_OF_MODEL_1.DATA").resolve()
        else:
            self.base_model_path = Path(base_model_path).resolve()

        self.base_model = None
        self.calibration = {
            "slope": 6.5,
            "intercept": 0.9,
            "residual_std": 0.15,
            "anisotropy_y": 0.85,
            "anisotropy_z": 0.20,
            "ntg_mean": 0.85,
            "ntg_poro_corr": 0.6,
        }
        self.deck_sim_params: Optional[Dict] = None

        if self.base_model_path.is_file():
            self.base_model = DeckParser.load_reservoir_model(self.base_model_path)
            self.calibration = PetrophysicsEngine.calibrate_from_model(self.base_model["properties"])
            self.deck_sim_params = parse_deck_simulation_params(self.base_model_path)

    def generate_ensemble(
        self,
        n_models: int = 5,
        rx: float = 4.0,
        ry: float = 4.0,
        rz: float = 2.0,
        variogram_type: str = "exponential",
        perturbation_fraction: float = 0.25,
        corr_factor: float = 0.90,
        aniso_z: Optional[float] = None,
        run_simulation: bool = True,
        sim_engine: str = "proxy",
        base_seed: int = 42,
        output_dir: Optional[Union[str, Path]] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        # Submodule mode & builder options
        mode: str = "deck",  # 'builder' | 'deck'
        domain_x_m: float = 1000.0,
        domain_y_m: float = 1000.0,
        domain_z_m: float = 10.0,
        dxy_m: float = 50.0,
        dz_mode: str = "single",  # 'single' | '0.4' | '0.2' | '0.1'
        oil_viscosity: float = 2.5,
        oil_density: float = 840.0,
        initial_pressure: float = 250.0,
        well_pattern: str = "five_spot",
        collector_preset: str = "balanced",
        source_model_label: Optional[str] = None,
        max_cells: int = MAX_WEB_CELLS,
        top_depth_m: float = 2400.0,
        owc_depth_m: Optional[float] = None,
        structure_type: str = "flat",
        structure_amplitude_m: float = 0.0,
        relperm_config: Optional[Dict] = None,
        perm_law: str = "log10",
        perm_a: Optional[float] = None,
        perm_b: Optional[float] = None,
    ) -> Dict:
        """Generates N synthetic reservoir realizations with IMPES dynamic simulation and ML packaging."""
        if sim_engine != "proxy":
            raise ValueError(f"Unsupported sim_engine: {sim_engine}")
        if mode not in {"builder", "deck"}:
            raise ValueError(f"Unsupported mode: {mode}")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = uuid.uuid4().hex[:6]
        target_dir = Path(output_dir or f"output/ensemble_{timestamp}_{unique_id}").resolve()
        target_dir.mkdir(parents=True, exist_ok=True)

        if mode == "builder":
            grid = compute_builder_grid(domain_x_m, domain_y_m, domain_z_m, dxy_m, dz_mode)
            nx, ny, nz = int(grid["nx"]), int(grid["ny"]), int(grid["nz"])
            if nx * ny * nz > max_cells:
                raise ValueError(
                    f"Сетка {nx}×{ny}×{nz} ({nx * ny * nz} ячеек) превышает допустимый лимит {max_cells}. "
                    "Увеличьте размер ячейки по горизонтали/вертикали или уменьшите толщину пласта."
                )
            dimens = (nx, ny, nz)
            dx, dy, dz = float(grid["dx"]), float(grid["dy"]), float(grid["dz"])

            coll = COLLECTOR_BUILDER_DEFAULTS.get(collector_preset, COLLECTOR_BUILDER_DEFAULTS["balanced"])
            poro_mean = coll["poro_mean"]
            perm_base = coll["perm_base_md"]
            slope = 6.5
            calibration = {
                "slope": slope,
                "intercept": float(np.log10(max(1.0, perm_base)) - slope * poro_mean),
                "residual_std": 0.14,
                "anisotropy_y": 0.85,
                "anisotropy_z": float(aniso_z if aniso_z is not None else coll["aniso_z"]),
                "ntg_mean": 0.85,
                "ntg_poro_corr": 0.65,
            }

            x_lin = np.linspace(-0.015, 0.015, nx)
            y_lin = np.linspace(-0.012, 0.012, ny)
            z_lin = np.linspace(0.01, -0.01, nz) if nz > 1 else np.array([0.0])
            zz, yy, xx = np.meshgrid(z_lin, y_lin, x_lin, indexing="ij")
            base_poro = np.clip(poro_mean + xx + yy + zz, 0.03, 0.36)

            wells = generate_well_pattern(nx, ny, nz, pattern=well_pattern, initial_pressure=initial_pressure)
            used_oil_viscosity = float(oil_viscosity)
            used_oil_density = float(oil_density)
            used_initial_pressure = float(initial_pressure)
            prop_inc_map: Dict[str, Path] = {}
            is_ex1_baseline = False
            tops_2d: Optional[np.ndarray] = build_top_surface(
                nx,
                ny,
                top_depth=top_depth_m,
                structure_type=structure_type,
                amplitude_m=structure_amplitude_m,
            )
            effective_owc: Optional[float] = (
                float(owc_depth_m)
                if owc_depth_m is not None
                else round(float(np.max(tops_2d)) + nz * dz + 5.0, 2)
            )
            bottom_depth_m: Optional[float] = round(float(np.max(tops_2d)) + nz * dz, 2)
        else:
            if self.base_model is None or not self.base_model_path.is_file():
                raise FileNotFoundError(f"Baseline model not found: {self.base_model_path}")

            dimens = tuple(int(v) for v in self.base_model["dimens"])
            nx, ny, nz = dimens[0], dimens[1], dimens[2]
            if nx * ny * nz > max_cells:
                raise ValueError(
                    f"Загруженная сетка {nx}×{ny}×{nz} ({nx * ny * nz} ячеек) превышает лимит {max_cells}."
                )
            base_poro = self.base_model["properties"].get("PORO")
            if base_poro is None:
                base_poro = np.full((nz, ny, nx), 0.18)

            calibration = self.calibration
            sim_p = self.deck_sim_params or {}
            dx = float(sim_p.get("dx", 50.0))
            dy = float(sim_p.get("dy", 50.0))
            dz = float(sim_p.get("dz", 5.0))
            used_oil_density = float(sim_p.get("oil_density", 719.0))
            used_oil_viscosity = float(sim_p.get("oil_viscosity", 1.2))
            used_initial_pressure = float(sim_p.get("initial_pressure", 276.0))
            wells = sim_p.get("wells") or generate_well_pattern(nx, ny, nz, "five_spot", used_initial_pressure)
            prop_inc_map = _locate_property_includes(self.base_model_path, self.base_model["meta"])
            is_ex1_baseline = (
                self.base_model_path.name == "HEAD_OF_MODEL_1.DATA"
                and self.base_model_path.parent.name == "baseline_deck"
            )
            tops_2d = None
            effective_owc = None
            bottom_depth_m = None

        relperm_cfg = normalize_relperm_config(relperm_config)
        use_custom_perm_law = (str(perm_law).lower() != "log10") or (perm_a is not None) or (perm_b is not None)
        used_perm_law = str(perm_law).lower() if use_custom_perm_law else "log10"
        used_a, used_b = PetrophysicsEngine.resolve_perm_params(
            used_perm_law,
            perm_a=perm_a if use_custom_perm_law else None,
            perm_b=perm_b if use_custom_perm_law else None,
            calibration=calibration,
        )

        effective_rz = 1.0 if nz == 1 else float(rz)

        proxy_sim = ReservoirProxySimulator(
            dimens=dimens,
            dx=dx,
            dy=dy,
            dz=dz,
            initial_pressure=used_initial_pressure,
            oil_viscosity=used_oil_viscosity,
            relperm_config=relperm_cfg,
            top_depth=top_depth_m,
            owc_depth=effective_owc,
            tops_2d=tops_2d,
        )

        builder_steps = None
        if mode == "builder":
            step_days = float(max(30, min(240, int(round((domain_x_m * domain_y_m) / 8000.0 / 30.0) * 30))))
            builder_steps = [step_days * m for m in range(1, 25)]

        ensemble_meta = {
            "created_at": datetime.now().isoformat(),
            "mode": mode,
            "is_ex1_baseline": is_ex1_baseline,
            "source_label": source_model_label or ("Учебный конструктор" if mode == "builder" else self.base_model_path.name),
            "n_models": n_models,
            "dimens": list(dimens),
            "cell_size_m": {"dx": round(dx, 3), "dy": round(dy, 3), "dz": round(dz, 3)},
            "domain_m": {
                "x": round(nx * dx, 1),
                "y": round(ny * dy, 1),
                "z": round(nz * dz, 2),
            },
            "fluid": {
                "oil_viscosity": round(used_oil_viscosity, 3),
                "oil_density": round(used_oil_density, 2),
                "initial_pressure": round(used_initial_pressure, 2),
            },
            "relperm": relperm_cfg,
            "structure": {
                "type": structure_type if mode == "builder" else "flat",
                "amplitude_m": round(float(structure_amplitude_m), 2) if mode == "builder" else 0.0,
                "top_depth_m": round(float(top_depth_m), 2) if mode == "builder" else None,
                "owc_depth_m": round(float(effective_owc), 2) if effective_owc is not None else None,
                "bottom_depth_m": bottom_depth_m,
            },
            "petrophysics": {
                "law": used_perm_law,
                "a": round(float(used_a), 4),
                "b": round(float(used_b), 4),
            },
            "well_pattern": well_pattern if mode == "builder" else "deck_wells",
            "wells": wells,
            "parameters": {
                "rx": rx,
                "ry": ry,
                "rz": effective_rz,
                "variogram_type": variogram_type,
                "perturbation_fraction": perturbation_fraction,
                "corr_factor": corr_factor,
                "aniso_z": aniso_z or calibration.get("anisotropy_z", 0.2),
                "sim_engine": "proxy",
                "collector_preset": collector_preset,
            },
            "models": [],
        }

        cube_poro = []
        cube_permx = []
        cube_permy = []
        cube_permz = []
        cube_ntg = []
        curve_fopr = []
        curve_fwpr = []
        curve_fwct = []
        csv_rows = []

        for i in range(1, n_models + 1):
            seed = base_seed + i * 17
            model_id = f"SYNTH_{i:03d}"
            msg = f"Генерация модели {i}/{n_models} ({model_id})..."
            if progress_callback:
                progress_callback(i, n_models, msg)

            model_dir = target_dir / model_id
            model_dir.mkdir(parents=True, exist_ok=True)

            # 1. Geostatistical Porosity generation
            if mode == "builder":
                grf = GeostatisticalEngine.generate_gaussian_random_field_3d(
                    shape=(nz, ny, nx),
                    rx=rx,
                    ry=ry,
                    rz=effective_rz,
                    variogram_type=variogram_type,
                    seed=seed,
                )
                coll = COLLECTOR_BUILDER_DEFAULTS.get(collector_preset, COLLECTOR_BUILDER_DEFAULTS["balanced"])
                amp = coll["poro_std"] * (0.55 + 1.4 * perturbation_fraction)
                synth_poro = np.clip(base_poro + amp * grf, 0.02, 0.40)
            else:
                synth_poro = GeostatisticalEngine.perturb_reservoir_property(
                    base_array=base_poro,
                    perturbation_fraction=perturbation_fraction,
                    rx=rx,
                    ry=ry,
                    rz=effective_rz,
                    variogram_type=variogram_type,
                    seed=seed,
                    min_val=0.01,
                    max_val=0.40,
                )

            # 2. Petrophysical Co-Simulation
            synth_props = PetrophysicsEngine.cosimulate_properties(
                synthetic_poro=synth_poro,
                calibration=calibration,
                corr_factor=corr_factor,
                aniso_z=aniso_z,
                seed=seed + 7,
                perm_law=used_perm_law,
                perm_a=perm_a if use_custom_perm_law else None,
                perm_b=perm_b if use_custom_perm_law else None,
            )

            # 3. Validation / QC
            baseline_props = self.base_model["properties"] if (mode == "deck" and self.base_model) else None
            qc_report = ReservoirValidator.validate_property_set(synth_props, baseline_props)

            # 4. Serialize Eclipse Deck (.DATA + section-sorted .INC)
            if mode == "builder":
                grid_dir = model_dir / "GRID"
                grid_dir.mkdir(parents=True, exist_ok=True)
                for kw in ("PORO", "PERMX", "PERMY", "PERMZ", "NTG"):
                    DeckParser.write_property_inc(grid_dir / f"{model_id}_{kw}.inc", kw, synth_props[kw])
                write_cartesian_deck(
                    model_dir=model_dir,
                    model_name=model_id,
                    dimens=dimens,
                    dx=dx,
                    dy=dy,
                    dz=dz,
                    oil_density=used_oil_density,
                    oil_viscosity=used_oil_viscosity,
                    initial_pressure=used_initial_pressure,
                    wells=wells,
                    timesteps_days=builder_steps,
                    top_depth=top_depth_m,
                    owc_depth=effective_owc,
                    tops_2d=tops_2d,
                    relperm_config=relperm_cfg,
                )
            else:
                _copy_deck_tree(self.base_model_path.parent, model_dir)
                unmapped_kws: List[str] = []
                grid_dir = model_dir / "GRID"
                for kw in ("PORO", "PERMX", "PERMY", "PERMZ", "NTG"):
                    if kw in prop_inc_map:
                        out_inc = model_dir / prop_inc_map[kw]
                    else:
                        grid_dir.mkdir(parents=True, exist_ok=True)
                        out_inc = grid_dir / f"{model_id}_{kw}.inc"
                        unmapped_kws.append(kw)
                    DeckParser.write_property_inc(out_inc, kw, synth_props[kw])

                master_data_file = model_dir / f"{model_id}.DATA"
                base_text = self.base_model_path.read_text(encoding="utf-8", errors="ignore")
                if (model_dir / "LIBRARY_OF_MODULS" / "SCHEDULRE.SCH").exists():
                    base_text = base_text.replace("SCHEDULE.SCH", "SCHEDULRE.SCH")
                base_text = base_text.replace(
                    "EX1 - FIRST TUTORIAL FOR SCHEDULE",
                    f"SYNTHETIC MODEL {model_id} (Seed {seed})",
                )
                if unmapped_kws:
                    base_text = _patch_deck_for_missing_includes(base_text, model_id, unmapped_kws)
                master_data_file.write_text(base_text, encoding="utf-8")

                orig_copy = model_dir / self.base_model_path.name
                if orig_copy.exists() and orig_copy.resolve() != master_data_file.resolve():
                    orig_copy.unlink()

            # 5. Hydrodynamic Simulation (3D IMPES Proxy)
            sim_results = None
            if run_simulation:
                if progress_callback:
                    progress_callback(i, n_models, f"Модель {i}/{n_models} ({model_id}): расчёт IMPES...")
                sim_results = proxy_sim.simulate(
                    synth_props["PORO"],
                    synth_props["PERMX"],
                    synth_props["PERMY"],
                    synth_props["PERMZ"],
                    timesteps_days=builder_steps,
                    wells=wells,
                )

            cube_poro.append(synth_props["PORO"])
            cube_permx.append(synth_props["PERMX"])
            cube_permy.append(synth_props["PERMY"])
            cube_permz.append(synth_props["PERMZ"])
            cube_ntg.append(synth_props["NTG"])

            if sim_results and "field" in sim_results:
                fopr_vals = sim_results["field"]["FOPR"]
                fwpr_vals = sim_results["field"]["FWPR"]
                fwct_vals = sim_results["field"]["FWCT"]
                curve_fopr.append(fopr_vals)
                curve_fwpr.append(fwpr_vals)
                curve_fwct.append(fwct_vals)

                for t_d, fo, fw, fwct in zip(sim_results["time_days"], fopr_vals, fwpr_vals, fwct_vals):
                    csv_rows.append(
                        {
                            "model_id": model_id,
                            "time_days": t_d,
                            "fopr": fo,
                            "fwpr": fw,
                            "fwct": fwct,
                            "mean_poro": round(float(np.mean(synth_props["PORO"])), 4),
                            "mean_permx": round(float(np.mean(synth_props["PERMX"])), 2),
                        }
                    )

            ensemble_meta["models"].append(
                {
                    "model_id": model_id,
                    "seed": seed,
                    "dir": model_id,
                    "data_file": f"{model_id}.DATA",
                    "qc": qc_report,
                    "simulation": {
                        "completed": sim_results is not None,
                        "engine": "proxy",
                    },
                }
            )

        # 6. Save ML Artifacts (.npz and .csv)
        npz_path = target_dir / "dataset_ml_features_targets.npz"
        np.savez_compressed(
            npz_path,
            poro=np.array(cube_poro, dtype=np.float32),
            permx=np.array(cube_permx, dtype=np.float32),
            permy=np.array(cube_permy, dtype=np.float32),
            permz=np.array(cube_permz, dtype=np.float32),
            ntg=np.array(cube_ntg, dtype=np.float32),
            fopr=np.array(curve_fopr, dtype=np.float32) if curve_fopr else np.array([]),
            fwpr=np.array(curve_fwpr, dtype=np.float32) if curve_fwpr else np.array([]),
            fwct=np.array(curve_fwct, dtype=np.float32) if curve_fwct else np.array([]),
        )

        csv_path = target_dir / "summary_production_curves.csv"
        if csv_rows:
            fieldnames = list(csv_rows[0].keys())
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(csv_rows)

        manifest_path = target_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(ensemble_meta, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )

        result_summary = {
            "success": True,
            "target_dir": str(target_dir),
            "manifest_path": str(manifest_path),
            "npz_dataset": str(npz_path),
            "csv_dataset": str(csv_path) if csv_rows else None,
            "n_generated": n_models,
            "models": ensemble_meta["models"],
        }

        if progress_callback:
            progress_callback(n_models, n_models, f"Done! {n_models} models generated successfully.")

        return result_summary
