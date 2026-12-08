"""
Cartesian Eclipse Deck Builder, Well Pattern Generator, and Deck Parameter Parser
for SynthFlowGen.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from engine.deck_io import DeckParser

MAX_WEB_CELLS = 20_000

DOMAIN_AREA_PRESETS: Dict[str, Tuple[float, float]] = {
    "500x500": (500.0, 500.0),
    "1000x1000": (1000.0, 1000.0),
    "1500x1500": (1500.0, 1500.0),
    "2000x2000": (2000.0, 2000.0),
}

THICKNESS_PRESETS_M = (2.0, 4.0, 6.0, 10.0, 12.0, 15.0)
LATERAL_CELL_SIZES_M = (25.0, 50.0, 100.0, 200.0)
VERTICAL_CELL_PRESETS_M: Dict[str, Optional[float]] = {
    "single": None,
    "0.4": 0.4,
    "0.2": 0.2,
    "0.1": 0.1,
}

WELL_PATTERNS = (
    "five_spot",
    "inverted_five_spot",
    "line_drive",
    "peripheral",
)


def compute_builder_grid(
    domain_x_m: float,
    domain_y_m: float,
    domain_z_m: float,
    dxy_m: float,
    dz_mode: str,
) -> Dict[str, float | int]:
    """Compute Cartesian grid dimensions (nx, ny, nz) and cell sizes from physical meters."""
    if dxy_m <= 0 or domain_x_m <= 0 or domain_y_m <= 0 or domain_z_m <= 0:
        raise ValueError("Размеры области и ячеек должны быть положительными.")

    nx = max(4, int(round(domain_x_m / dxy_m)))
    ny = max(4, int(round(domain_y_m / dxy_m)))
    dx = float(domain_x_m) / nx
    dy = float(domain_y_m) / ny

    if dz_mode == "single" or dz_mode is None:
        nz = 1
        dz = float(domain_z_m)
    else:
        dz_req = float(dz_mode)
        if dz_req <= 0:
            raise ValueError("Вертикальный шаг dz должен быть больше нуля.")
        nz = max(1, int(round(domain_z_m / dz_req)))
        dz = float(domain_z_m) / nz

    return {
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "dx": round(dx, 4),
        "dy": round(dy, 4),
        "dz": round(dz, 4),
        "total_cells": nx * ny * nz,
    }


def generate_well_pattern(
    nx: int,
    ny: int,
    nz: int,
    pattern: str = "five_spot",
    initial_pressure: float = 250.0,
) -> List[Dict]:
    """
    Generate well locations and BHP controls for a standard development pattern.
    Coordinates returned are 0-based (i, j, k1, k2) for ReservoirProxySimulator.
    """
    prod_bhp = max(40.0, round(float(initial_pressure) * 0.72, 1))
    inj_bhp = round(float(initial_pressure) * 1.28, 1)

    pad_x = 1 if nx >= 6 else 0
    pad_y = 1 if ny >= 6 else 0
    cx = nx // 2
    cy = ny // 2

    raw_specs: List[Tuple[str, int, int, str]] = []

    if pattern == "five_spot":
        raw_specs.append(("P1", cx, cy, "PROD"))
        raw_specs.append(("I1", pad_x, pad_y, "INJ"))
        raw_specs.append(("I2", nx - 1 - pad_x, pad_y, "INJ"))
        raw_specs.append(("I3", pad_x, ny - 1 - pad_y, "INJ"))
        raw_specs.append(("I4", nx - 1 - pad_x, ny - 1 - pad_y, "INJ"))
    elif pattern == "inverted_five_spot":
        raw_specs.append(("I1", cx, cy, "INJ"))
        raw_specs.append(("P1", pad_x, pad_y, "PROD"))
        raw_specs.append(("P2", nx - 1 - pad_x, pad_y, "PROD"))
        raw_specs.append(("P3", pad_x, ny - 1 - pad_y, "PROD"))
        raw_specs.append(("P4", nx - 1 - pad_x, ny - 1 - pad_y, "PROD"))
    elif pattern == "line_drive":
        ix_inj = max(0, min(nx - 1, nx // 5))
        ix_prod = max(0, min(nx - 1, (4 * nx) // 5))
        if ix_inj == ix_prod:
            ix_inj, ix_prod = 0, max(1, nx - 1)
        js = sorted({max(0, ny // 5), cy, min(ny - 1, (4 * ny) // 5)})
        for idx, j in enumerate(js, start=1):
            raw_specs.append((f"I{idx}", ix_inj, j, "INJ"))
        for idx, j in enumerate(js, start=1):
            raw_specs.append((f"P{idx}", ix_prod, j, "PROD"))
    elif pattern == "peripheral":
        # Inner ring of producers + outer ring of injectors
        inner_dx = max(1, nx // 5)
        inner_dy = max(1, ny // 5)
        raw_specs.extend([
            ("P1", max(0, cx - inner_dx), cy, "PROD"),
            ("P2", min(nx - 1, cx + inner_dx), cy, "PROD"),
            ("P3", cx, max(0, cy - inner_dy), "PROD"),
            ("P4", cx, min(ny - 1, cy + inner_dy), "PROD"),
            ("I1", 0, 0, "INJ"),
            ("I2", nx - 1, 0, "INJ"),
            ("I3", 0, ny - 1, "INJ"),
            ("I4", nx - 1, ny - 1, "INJ"),
            ("I5", cx, 0, "INJ"),
            ("I6", cx, ny - 1, "INJ"),
        ])
    else:
        return generate_well_pattern(nx, ny, nz, "five_spot", initial_pressure)

    wells: List[Dict] = []
    seen_coords = set()
    for name, i, j, wtype in raw_specs:
        ii = int(max(0, min(nx - 1, i)))
        jj = int(max(0, min(ny - 1, j)))
        if (ii, jj) in seen_coords:
            continue
        seen_coords.add((ii, jj))
        wells.append(
            {
                "name": name,
                "i": ii,
                "j": jj,
                "k1": 0,
                "k2": max(0, nz - 1),
                "type": wtype,
                "bhp": inj_bhp if wtype == "INJ" else prod_bhp,
                "zero_based": True,
            }
        )

    return wells


def _strip_comments(text: str) -> str:
    return re.sub(r"--[^\n]*", "", text)


def _expand_repeat_tokens(tokens: List[str]) -> List[float]:
    vals: List[float] = []
    for tok in tokens:
        t = tok.strip()
        if not t or t == "/":
            continue
        m = re.match(r"^(\d+)\*(.+)$", t)
        if m:
            cnt = min(int(m.group(1)), 500_000)
            try:
                v = float(m.group(2))
                vals.extend([v] * cnt)
            except ValueError:
                continue
        else:
            try:
                vals.append(float(t))
            except ValueError:
                continue
    return vals


def _extract_keyword_block(clean_text: str, keyword: str) -> Optional[str]:
    """Return text block immediately after standalone Eclipse keyword up to the next standalone keyword or EOF."""
    pattern = re.compile(rf"(?im)^\s*{re.escape(keyword)}\b[^\n]*\n(.*?)(?=^\s*[A-Z]{{3,}}[A-Z0-9_]*\s*(?:--.*)?$|\Z)", re.DOTALL)
    m = pattern.search(clean_text)
    return m.group(1) if m else None


def _read_safe_deck_texts(master_data_path: Path) -> List[str]:
    """Read master deck and all safe INCLUDE files within the master directory."""
    master_dir = master_data_path.parent.resolve()
    texts: List[str] = []
    visited = set()

    def _visit(path: Path) -> None:
        resolved = path.resolve()
        if resolved in visited:
            return
        try:
            if not resolved.is_relative_to(master_dir):
                return
        except ValueError:
            return
        if not resolved.is_file():
            return
        visited.add(resolved)
        raw = resolved.read_text(encoding="utf-8", errors="ignore")
        clean = _strip_comments(raw)
        texts.append(clean)

        inc_matches = re.findall(r"(?im)^\s*INCLUDE\s+['\"]([^'\"]+)['\"]", raw)
        if not inc_matches:
            inc_matches = re.findall(r"(?im)^\s*INCLUDE\s*\n\s*([^\s/]+(?:/[^\s/]+)*)\s*/?", raw)
        for inc_rel in inc_matches:
            inc_clean = inc_rel.replace("\\", "/")
            candidate = (resolved.parent / inc_clean).resolve()
            if not candidate.exists():
                candidate = (master_dir / inc_clean).resolve()
            _visit(candidate)

    _visit(master_data_path)
    return texts


def _tokenize_eclipse_records(block: str) -> List[List[str]]:
    """Split an Eclipse keyword block into slash-delimited records of stripped tokens."""
    records: List[List[str]] = []
    cur: List[str] = []
    for raw_tok in re.findall(r"'[^']*'|/|\S+", block):
        if raw_tok == "/":
            if cur:
                records.append(cur)
                cur = []
            else:
                # Empty slash ends table
                break
        elif raw_tok.endswith("/") and len(raw_tok) > 1:
            cur.append(raw_tok[:-1].strip("'"))
            records.append(cur)
            cur = []
        else:
            cur.append(raw_tok.strip("'"))
    return records


def parse_deck_simulation_params(master_data_path: Path) -> Dict:
    """
    Extract grid spacing (dx, dy, dz), fluid properties (oil_density, oil_viscosity,
    initial_pressure), and well schedule (WELSPECS/COMPDAT/WCONPROD/WCONINJE)
    from an Eclipse .DATA deck.
    """
    meta = DeckParser.parse_master_deck(master_data_path)
    dimens = meta["dimens"] or (15, 15, 6)
    nx, ny, nz = int(dimens[0]), int(dimens[1]), int(dimens[2])

    texts = _read_safe_deck_texts(master_data_path)
    combined = "\n".join(texts)

    dx, dy, dz = 50.0, 50.0, 5.0
    for axis_kw, target in (("DX", "dx"), ("DY", "dy"), ("DZ", "dz")):
        blk = _extract_keyword_block(combined, axis_kw)
        if blk:
            arr_str = blk.split("/")[0]
            vals = [v for v in _expand_repeat_tokens(arr_str.split()) if v > 0]
            if vals:
                med = float(np.median(vals))
                if target == "dx":
                    dx = med
                elif target == "dy":
                    dy = med
                else:
                    dz = med

    oil_density = 820.0
    density_blk = _extract_keyword_block(combined, "DENSITY")
    if density_blk:
        recs = _tokenize_eclipse_records(density_blk)
        if recs:
            vals = _expand_repeat_tokens(recs[0])
            if vals and 400.0 <= vals[0] <= 1200.0:
                oil_density = float(vals[0])

    initial_pressure = 250.0
    equil_blk = _extract_keyword_block(combined, "EQUIL")
    if equil_blk:
        recs = _tokenize_eclipse_records(equil_blk)
        if recs:
            vals = _expand_repeat_tokens(recs[0])
            if len(vals) >= 2 and 10.0 <= vals[1] <= 1000.0:
                initial_pressure = float(vals[1])

    oil_viscosity = 2.0
    pvto_blk = _extract_keyword_block(combined, "PVTO")
    if pvto_blk:
        recs = _tokenize_eclipse_records(pvto_blk)
        viscs: List[float] = []
        for rec in recs:
            vals = _expand_repeat_tokens(rec)
            # PVTO row: Rs  P1 Bo1 mu1  P2 Bo2 mu2 ...
            if len(vals) >= 4:
                for idx in range(3, len(vals), 3):
                    if 0.05 <= vals[idx] <= 500.0:
                        viscs.append(vals[idx])
        if viscs:
            oil_viscosity = float(np.median(viscs))
    else:
        pvdo_blk = _extract_keyword_block(combined, "PVDO")
        if pvdo_blk:
            recs = _tokenize_eclipse_records(pvdo_blk)
            viscs = []
            for rec in recs:
                vals = _expand_repeat_tokens(rec)
                for idx in range(2, len(vals), 3):
                    if 0.05 <= vals[idx] <= 500.0:
                        viscs.append(vals[idx])
            if viscs:
                oil_viscosity = float(np.median(viscs))

    # Parse wells
    well_coords: Dict[str, Tuple[int, int]] = {}
    welspecs_blk = _extract_keyword_block(combined, "WELSPECS")
    if welspecs_blk:
        for rec in _tokenize_eclipse_records(welspecs_blk):
            if len(rec) >= 4:
                wname = rec[0]
                try:
                    wi = max(0, min(nx - 1, int(float(rec[2])) - 1))
                    wj = max(0, min(ny - 1, int(float(rec[3])) - 1))
                    well_coords[wname] = (wi, wj)
                except ValueError:
                    continue

    well_comp: Dict[str, Tuple[int, int]] = {}
    compdat_blk = _extract_keyword_block(combined, "COMPDAT")
    if compdat_blk:
        for rec in _tokenize_eclipse_records(compdat_blk):
            if len(rec) >= 5:
                wname = rec[0]
                try:
                    k1 = max(0, min(nz - 1, int(float(rec[3])) - 1))
                    k2 = max(k1, min(nz - 1, int(float(rec[4])) - 1))
                    if wname in well_comp:
                        old_k1, old_k2 = well_comp[wname]
                        well_comp[wname] = (min(old_k1, k1), max(old_k2, k2))
                    else:
                        well_comp[wname] = (k1, k2)
                except ValueError:
                    continue

    inj_wells: Dict[str, float] = {}
    wconinje_blk = _extract_keyword_block(combined, "WCONINJE")
    if wconinje_blk:
        for rec in _tokenize_eclipse_records(wconinje_blk):
            if rec:
                wname = rec[0]
                bhp = round(initial_pressure * 1.28, 1)
                if len(rec) >= 7:
                    try:
                        cand = float(rec[6])
                        if cand > initial_pressure:
                            bhp = cand
                    except ValueError:
                        pass
                inj_wells[wname] = bhp

    prod_wells: Dict[str, float] = {}
    for kw in ("WCONPROD", "WCONHIST"):
        blk = _extract_keyword_block(combined, kw)
        if blk:
            for rec in _tokenize_eclipse_records(blk):
                if rec:
                    wname = rec[0]
                    bhp = max(40.0, round(initial_pressure * 0.72, 1))
                    if kw == "WCONPROD" and len(rec) >= 9:
                        try:
                            cand = float(rec[8])
                            if 10.0 <= cand < initial_pressure:
                                bhp = cand
                        except ValueError:
                            pass
                    prod_wells[wname] = bhp

    wells: List[Dict] = []
    for wname, (wi, wj) in well_coords.items():
        k1, k2 = well_comp.get(wname, (0, max(0, nz - 1)))
        if wname in inj_wells:
            wtype = "INJ"
            bhp = inj_wells[wname]
        else:
            wtype = "PROD"
            bhp = prod_wells.get(wname, max(40.0, round(initial_pressure * 0.72, 1)))
        wells.append(
            {
                "name": wname,
                "i": wi,
                "j": wj,
                "k1": k1,
                "k2": k2,
                "type": wtype,
                "bhp": float(bhp),
                "zero_based": True,
            }
        )

    # Ensure at least one injector and producer if a custom deck lacked usable controls
    if not wells:
        wells = generate_well_pattern(nx, ny, nz, "five_spot", initial_pressure)

    return {
        "dimens": (nx, ny, nz),
        "dx": round(dx, 3),
        "dy": round(dy, 3),
        "dz": round(dz, 3),
        "oil_density": round(oil_density, 2),
        "oil_viscosity": round(oil_viscosity, 3),
        "initial_pressure": round(initial_pressure, 2),
        "wells": wells,
    }


def write_cartesian_deck(
    model_dir: Path,
    model_name: str,
    dimens: Tuple[int, int, int],
    dx: float,
    dy: float,
    dz: float,
    oil_density: float,
    oil_viscosity: float,
    initial_pressure: float,
    wells: List[Dict],
    top_depth: float = 2400.0,
) -> Path:
    """
    Write a complete, standalone Cartesian Eclipse .DATA deck and LIBRARY_OF_MODULS
    matching the builder physical dimensions, fluid PVT, and well schedule.
    """
    nx, ny, nz = dimens
    total_cells = nx * ny * nz
    mod_dir = model_dir / "LIBRARY_OF_MODULS"
    mod_dir.mkdir(parents=True, exist_ok=True)

    # DENSITY.INC
    (mod_dir / "DENSITY.INC").write_text(
        "DENSITY\n"
        "-- Oil(kg/m3)  Water(kg/m3)  Gas(kg/m3)\n"
        f"  {oil_density:.2f}      1000.00       0.85 /\n",
        encoding="utf-8",
    )

    # PVTO.INC (dead-oil / low-GOR black-oil table scaled to user oil_viscosity)
    mu_hi = max(0.15, float(oil_viscosity))
    mu_lo = max(0.10, mu_hi * 0.88)
    (mod_dir / "PVTO.INC").write_text(
        "PVTO\n"
        "-- Rs        P(bar)    Bo        Viscosity(cP)\n"
        f"  10.0      50.00     1.040     {mu_hi * 1.15:.4f}\n"
        f"            {initial_pressure:.2f}  1.080     {mu_hi:.4f}\n"
        f"            {initial_pressure + 120:.2f}  1.070     {mu_hi * 1.05:.4f} /\n"
        f"  55.0      {initial_pressure:.2f}  1.150     {mu_lo:.4f}\n"
        f"            {initial_pressure + 120:.2f}  1.135     {mu_lo * 1.06:.4f} /\n"
        "/\n",
        encoding="utf-8",
    )

    # PVTW.INC & ROCK.INC
    (mod_dir / "PVTW.INC").write_text(
        "PVTW\n"
        f"  {initial_pressure:.2f}  1.005  1.45E-5  0.50  0.0 /\n",
        encoding="utf-8",
    )
    (mod_dir / "ROCK.INC").write_text(
        "ROCK\n"
        f"  {initial_pressure:.2f}  1.45E-5 /\n",
        encoding="utf-8",
    )

    # OFP.INC (2-phase / 3-phase compatible tables)
    (mod_dir / "OFP.INC").write_text(
        "SWOF\n"
        "-- Sw      Krw      Krow     Pcow(bar)\n"
        "  0.2000   0.0000   1.0000   0.500\n"
        "  0.3000   0.0150   0.6400   0.250\n"
        "  0.4000   0.0650   0.3600   0.120\n"
        "  0.5000   0.1550   0.1600   0.060\n"
        "  0.6000   0.2900   0.0450   0.020\n"
        "  0.7500   0.6200   0.0000   0.000 /\n",
        encoding="utf-8",
    )

    # EQUIL.INC
    owc = top_depth + max(50.0, nz * dz + 40.0)
    (mod_dir / "EQUIL.INC").write_text(
        "EQUIL\n"
        "-- DATUM   PRESS     OWC     PCOW    GOC     PCOG\n"
        f"  {top_depth:.2f}  {initial_pressure:.2f}  {owc:.2f}  0.000  {top_depth:.2f}  0.000  0  0  0 /\n",
        encoding="utf-8",
    )

    # SUMMARY.INC
    (mod_dir / "SUMMARY.INC").write_text(
        "FOPR\nFWPR\nFOPT\nFWPT\nFWCT\nFPR\nWBHP\n/\n",
        encoding="utf-8",
    )

    # SCHEDULE.SCH
    sched_lines = [
        "WELSPECS",
        "-- WELL    GROUP   I    J   DEPTH  PHASE",
    ]
    for w in wells:
        phase = "WATER" if w["type"] == "INJ" else "OIL"
        sched_lines.append(
            f"  '{w['name']}'  'FIELD'  {w['i'] + 1}  {w['j'] + 1}  {top_depth:.1f}  '{phase}' /"
        )
    sched_lines.append("/")
    sched_lines.append("")
    sched_lines.append("COMPDAT")
    sched_lines.append("-- WELL    I    J   K1   K2   STATUS  SAT  CF   DIAM")
    for w in wells:
        sched_lines.append(
            f"  '{w['name']}'  {w['i'] + 1}  {w['j'] + 1}  {w['k1'] + 1}  {w['k2'] + 1}  'OPEN'  1*  1*  0.20 /"
        )
    sched_lines.append("/")
    sched_lines.append("")

    prods = [w for w in wells if w["type"] == "PROD"]
    injs = [w for w in wells if w["type"] == "INJ"]
    if prods:
        sched_lines.append("WCONPROD")
        for w in prods:
            sched_lines.append(
                f"  '{w['name']}'  'OPEN'  'BHP'  5*  {w['bhp']:.1f} /"
            )
        sched_lines.append("/")
        sched_lines.append("")

    if injs:
        sched_lines.append("WCONINJE")
        for w in injs:
            sched_lines.append(
                f"  '{w['name']}'  'WATER'  'OPEN'  'BHP'  1*  1*  {w['bhp']:.1f} /"
            )
        sched_lines.append("/")
        sched_lines.append("")

    sched_lines.extend([
        "TSTEP",
        "  24*120.0 /",
    ])
    (mod_dir / "SCHEDULE.SCH").write_text("\n".join(sched_lines) + "\n", encoding="utf-8")

    # Master .DATA file
    layer_cells = nx * ny
    data_content = (
        "RUNSPEC\n\n"
        "TITLE\n"
        f"  SynthFlowGen Realization {model_name}\n\n"
        "DIMENS\n"
        f"  {nx}  {ny}  {nz} /\n\n"
        "OIL\n"
        "WATER\n"
        "METRIC\n"
        "TABDIMS\n"
        "  1  1  20  20  1  20  20  1 /\n"
        "WELLDIMS\n"
        f"  {max(10, len(wells) + 2)}  {max(4, nz)}  2  {max(10, len(wells) + 2)} /\n"
        "START\n"
        "  1 'JAN' 2026 /\n\n"
        "GRID\n\n"
        "DX\n"
        f"  {total_cells}*{dx:.4f} /\n"
        "DY\n"
        f"  {total_cells}*{dy:.4f} /\n"
        "DZ\n"
        f"  {total_cells}*{dz:.4f} /\n"
        "TOPS\n"
        f"  {layer_cells}*{top_depth:.2f} /\n\n"
        "INCLUDE\n"
        f"  'LIBRARY_OF_MODULS/{model_name}_PORO.inc' /\n"
        "INCLUDE\n"
        f"  'LIBRARY_OF_MODULS/{model_name}_PERMX.inc' /\n"
        "INCLUDE\n"
        f"  'LIBRARY_OF_MODULS/{model_name}_PERMY.inc' /\n"
        "INCLUDE\n"
        f"  'LIBRARY_OF_MODULS/{model_name}_PERMZ.inc' /\n"
        "INCLUDE\n"
        f"  'LIBRARY_OF_MODULS/{model_name}_NTG.inc' /\n\n"
        "PROPS\n\n"
        "INCLUDE\n"
        "  'LIBRARY_OF_MODULS/DENSITY.INC' /\n"
        "INCLUDE\n"
        "  'LIBRARY_OF_MODULS/PVTO.INC' /\n"
        "INCLUDE\n"
        "  'LIBRARY_OF_MODULS/PVTW.INC' /\n"
        "INCLUDE\n"
        "  'LIBRARY_OF_MODULS/ROCK.INC' /\n"
        "INCLUDE\n"
        "  'LIBRARY_OF_MODULS/OFP.INC' /\n\n"
        "SOLUTION\n\n"
        "INCLUDE\n"
        "  'LIBRARY_OF_MODULS/EQUIL.INC' /\n\n"
        "SUMMARY\n\n"
        "INCLUDE\n"
        "  'LIBRARY_OF_MODULS/SUMMARY.INC' /\n\n"
        "SCHEDULE\n\n"
        "INCLUDE\n"
        "  'LIBRARY_OF_MODULS/SCHEDULE.SCH' /\n\n"
        "END\n"
    )
    data_path = model_dir / f"{model_name}.DATA"
    data_path.write_text(data_content, encoding="utf-8")
    return data_path
