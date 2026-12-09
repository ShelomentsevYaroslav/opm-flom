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
MAX_PARSE_EXPANDED = 150_000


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


def _default_well_bhps(initial_pressure: float) -> Tuple[float, float]:
    p0 = float(initial_pressure)
    prod_bhp = max(5.0, round(min(p0 * 0.72, p0 - 5.0), 1))
    inj_bhp = round(max(p0 * 1.28, p0 + 10.0), 1)
    return prod_bhp, inj_bhp


def generate_well_pattern(
    nx: int,
    ny: int,
    nz: int,
    pattern: str = "five_spot",
    initial_pressure: float = 250.0,
) -> List[Dict]:
    """
    Generate well locations and BHP controls for a standard development pattern.
    Coordinates returned are 0-based (i, j, k1, k2) with zero_based=True.
    """
    prod_bhp, inj_bhp = _default_well_bhps(initial_pressure)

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
        inner_dx = max(1, nx // 5)
        inner_dy = max(1, ny // 5)
        raw_specs.extend(
            [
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
            ]
        )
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


def _expand_record_tokens(tokens: List[str], max_total: int = 256) -> List[Optional[str]]:
    """Expand Eclipse repeat defaults like '5*' -> [None]*5 and '3*0.2' -> ['0.2']*3 safely."""
    expanded: List[Optional[str]] = []
    for tok in tokens:
        t = tok.strip()
        if not t or t == "/":
            continue
        m = re.match(r"^(\d+)\*(.*)$", t)
        if m:
            cnt = int(m.group(1))
            if cnt <= 0 or len(expanded) + cnt > max_total:
                cnt = max(0, min(cnt, max_total - len(expanded)))
            val_raw = m.group(2).strip()
            fill: Optional[str] = val_raw if val_raw else None
            expanded.extend([fill] * cnt)
        else:
            if len(expanded) >= max_total:
                break
            expanded.append(t)
    return expanded


def _expand_numeric_array(tokens: List[str], max_total: int = MAX_PARSE_EXPANDED) -> List[float]:
    """Expand numeric Eclipse array tokens safely within a strict memory ceiling."""
    vals: List[float] = []
    for tok in tokens:
        t = tok.strip()
        if not t or t == "/":
            continue
        m = re.match(r"^(\d+)\*(.*)$", t)
        if m:
            cnt = int(m.group(1))
            if cnt <= 0 or len(vals) + cnt > max_total:
                remaining = max(0, max_total - len(vals))
                cnt = min(cnt, remaining)
            val_str = m.group(2).strip()
            if val_str:
                try:
                    v = float(val_str)
                    vals.extend([v] * cnt)
                except ValueError:
                    continue
            if len(vals) >= max_total:
                break
        else:
            if len(vals) >= max_total:
                break
            try:
                vals.append(float(t))
            except ValueError:
                continue
    return vals


def _extract_all_keyword_blocks(clean_text: str, keyword: str) -> List[str]:
    """Return all text blocks immediately after standalone Eclipse keyword up to next keyword (>=2 chars) or EOF."""
    pattern = re.compile(
        rf"(?im)^\s*{re.escape(keyword)}\b[^\n]*\n(.*?)(?=^\s*[A-Z]{{2,}}[A-Z0-9_]*\b|\Z)",
        re.DOTALL,
    )
    return [m.group(1) for m in pattern.finditer(clean_text)]


def _extract_keyword_block(clean_text: str, keyword: str) -> Optional[str]:
    """Return text block immediately after standalone Eclipse keyword up to next keyword (>=2 chars) or EOF."""
    blocks = _extract_all_keyword_blocks(clean_text, keyword)
    return blocks[0] if blocks else None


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
        if not resolved.is_file() or resolved.is_symlink():
            return
        visited.add(resolved)
        raw = resolved.read_text(encoding="utf-8", errors="ignore")
        clean = _strip_comments(raw)
        texts.append(clean)

        inc_matches = re.findall(
            r"(?im)^\s*INCLUDE\s*(?:['\"]([^'\"]+)['\"]|([^\s/]+))\s*/?",
            clean,
        )
        for q_inc, u_inc in inc_matches:
            inc_rel = (q_inc or u_inc).strip()
            if not inc_rel:
                continue
            try:
                cand = DeckParser.resolve_include_path(resolved.parent, inc_rel)
                if not cand or not cand.is_file():
                    cand = DeckParser.resolve_include_path(master_dir, inc_rel)
                if cand:
                    _visit(cand)
            except ValueError:
                continue

    _visit(master_data_path)
    return texts


def _tokenize_eclipse_records(block: str) -> List[List[str]]:
    """Split an Eclipse keyword block into slash-delimited records of stripped tokens."""
    records: List[List[str]] = []
    cur: List[str] = []
    for raw_tok in re.findall(r"'[^']*'|/|[^\s,/]+", block):
        if raw_tok == "/":
            if cur:
                records.append(cur)
                cur = []
            else:
                break
        elif raw_tok.endswith("/") and len(raw_tok) > 1:
            inner = raw_tok[:-1].strip()
            if inner.startswith("'") and inner.endswith("'") and len(inner) >= 2:
                inner = inner[1:-1].strip()
            cur.append(inner)
            records.append(cur)
            cur = []
        else:
            tok = raw_tok
            if tok.startswith("'") and tok.endswith("'") and len(tok) >= 2:
                tok = tok[1:-1].strip()
            cur.append(tok)
    return records


def _parse_float_opt(tok: Optional[str]) -> Optional[float]:
    if tok is None:
        return None
    try:
        return float(tok)
    except ValueError:
        return None


def parse_deck_simulation_params(master_data_path: Path) -> Dict:
    """
    Extract grid spacing (dx, dy, dz), fluid properties (oil_density, oil_viscosity,
    initial_pressure), and well schedule (WELSPECS/COMPDAT/WCONPROD/WCONINJE)
    from an Eclipse .DATA deck cleanly expanding n* defaults.
    """
    meta = DeckParser.parse_master_deck(master_data_path)
    dimens = meta["dimens"] or (15, 15, 6)
    nx, ny, nz = int(dimens[0]), int(dimens[1]), int(dimens[2])
    expected_cells = max(1, min(nx * ny * nz, MAX_PARSE_EXPANDED))

    texts = _read_safe_deck_texts(master_data_path)
    combined = "\n".join(texts)

    if re.search(r"(?im)^\s*METRIC\b", combined):
        units = "METRIC"
    elif re.search(r"(?im)^\s*LAB\b", combined):
        units = "LAB"
    elif re.search(r"(?im)^\s*FIELD\b", combined):
        units = "FIELD"
    else:
        units = "METRIC"

    has_gas = bool(re.search(r"(?im)^\s*GAS\b", combined))
    is_field = units == "FIELD"
    len_to_m = 0.3048 if is_field else 1.0
    press_to_bar = 0.06894757 if is_field else 1.0
    dens_to_kgm3 = 16.018463 if is_field else 1.0

    dx, dy, dz = 50.0, 50.0, 5.0
    found_axes = set()
    for axis_kws, target in ((("DX", "DXV"), "dx"), (("DY", "DYV"), "dy"), (("DZ", "DZV"), "dz")):
        for axis_kw in axis_kws:
            blk = _extract_keyword_block(combined, axis_kw)
            if blk:
                arr_str = blk.split("/")[0]
                limit = max(nx, ny, nz) if axis_kw.endswith("V") else expected_cells
                vals = [v * len_to_m for v in _expand_numeric_array(arr_str.split(), max_total=limit) if v > 0]
                if vals:
                    med = float(np.median(vals))
                    if target == "dx":
                        dx = med
                    elif target == "dy":
                        dy = med
                    else:
                        dz = med
                    found_axes.add(target)
                    break

    if len(found_axes) < 3:
        equals_axis_vals: Dict[str, List[float]] = {"DX": [], "DY": [], "DZ": []}
        for eq_m in re.finditer(r"(?im)^\s*EQUALS\b[^\n]*\n", combined):
            eq_tail = combined[eq_m.end() : eq_m.end() + 65536]
            for rec in DeckParser._tokenize_eclipse_records(eq_tail, stop_keywords=DeckParser.BLOCK_STOP_KEYWORDS):
                exp = _expand_record_tokens(rec, max_total=10)
                if len(exp) >= 2 and exp[0]:
                    kw_u = exp[0].upper()
                    if kw_u in equals_axis_vals:
                        v = _parse_float_opt(exp[1])
                        if v is not None and v > 0:
                            equals_axis_vals[kw_u].append(v * len_to_m)
        if "dx" not in found_axes and equals_axis_vals["DX"]:
            dx = float(np.median(equals_axis_vals["DX"]))
        if "dy" not in found_axes and equals_axis_vals["DY"]:
            dy = float(np.median(equals_axis_vals["DY"]))
        if "dz" not in found_axes and equals_axis_vals["DZ"]:
            dz = float(np.median(equals_axis_vals["DZ"]))

    oil_density = 820.0
    density_found = False
    density_blk = _extract_keyword_block(combined, "DENSITY")
    if density_blk:
        recs = _tokenize_eclipse_records(density_blk)
        if recs:
            exp = _expand_record_tokens(recs[0], max_total=8)
            d0 = _parse_float_opt(exp[0]) if exp else None
            if d0 is not None:
                d_kg = float(d0) * dens_to_kgm3
                if 400.0 <= d_kg <= 1200.0:
                    oil_density = d_kg
                    density_found = True

    if not density_found:
        gravity_blk = _extract_keyword_block(combined, "GRAVITY")
        if gravity_blk:
            recs = _tokenize_eclipse_records(gravity_blk)
            if recs:
                exp = _expand_record_tokens(recs[0], max_total=8)
                api = _parse_float_opt(exp[0]) if exp else None
                if api is not None and 0.0 < api <= 100.0:
                    rho = (141.5 / (131.5 + float(api))) * 1000.0
                    if 400.0 <= rho <= 1200.0:
                        oil_density = float(rho)

    initial_pressure = 250.0
    equil_blk = _extract_keyword_block(combined, "EQUIL")
    if equil_blk:
        recs = _tokenize_eclipse_records(equil_blk)
        if recs:
            exp = _expand_record_tokens(recs[0], max_total=12)
            p0 = _parse_float_opt(exp[1]) if len(exp) >= 2 else None
            if p0 is not None:
                p_bar = float(p0) * press_to_bar
                if 10.0 <= p_bar <= 1000.0:
                    initial_pressure = p_bar

    oil_viscosity = 2.0
    pvto_blk = _extract_keyword_block(combined, "PVTO")
    if pvto_blk:
        recs = _tokenize_eclipse_records(pvto_blk)
        viscs: List[float] = []
        for rec in recs:
            vals = _expand_numeric_array(rec, max_total=128)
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
                vals = _expand_numeric_array(rec, max_total=128)
                for idx in range(2, len(vals), 3):
                    if 0.05 <= vals[idx] <= 500.0:
                        viscs.append(vals[idx])
            if viscs:
                oil_viscosity = float(np.median(viscs))

    default_prod_bhp, default_inj_bhp = _default_well_bhps(initial_pressure)

    well_coords: Dict[str, Tuple[int, int]] = {}
    for welspecs_blk in _extract_all_keyword_blocks(combined, "WELSPECS"):
        for rec in _tokenize_eclipse_records(welspecs_blk):
            exp = _expand_record_tokens(rec, max_total=16)
            if len(exp) >= 4 and exp[0]:
                wname = exp[0].strip()
                wi_v = _parse_float_opt(exp[2])
                wj_v = _parse_float_opt(exp[3])
                if wi_v is not None and wj_v is not None:
                    wi = max(0, min(nx - 1, int(wi_v) - 1))
                    wj = max(0, min(ny - 1, int(wj_v) - 1))
                    well_coords[wname] = (wi, wj)

    well_comp: Dict[str, Tuple[int, int]] = {}
    for compdat_blk in _extract_all_keyword_blocks(combined, "COMPDAT"):
        for rec in _tokenize_eclipse_records(compdat_blk):
            exp = _expand_record_tokens(rec, max_total=16)
            if len(exp) >= 5 and exp[0]:
                wname = exp[0].strip()
                k1_v = _parse_float_opt(exp[3])
                k2_v = _parse_float_opt(exp[4])
                if k1_v is not None and k2_v is not None:
                    k1 = max(0, min(nz - 1, int(k1_v) - 1))
                    k2 = max(0, min(nz - 1, int(k2_v) - 1))
                    lo, hi = min(k1, k2), max(k1, k2)
                    if wname in well_comp:
                        old_k1, old_k2 = well_comp[wname]
                        well_comp[wname] = (min(old_k1, lo), max(old_k2, hi))
                    else:
                        well_comp[wname] = (lo, hi)

    inj_wells: Dict[str, float] = {}
    for wconinje_blk in _extract_all_keyword_blocks(combined, "WCONINJE"):
        for rec in _tokenize_eclipse_records(wconinje_blk):
            exp = _expand_record_tokens(rec, max_total=16)
            if exp and exp[0]:
                wname = exp[0].strip()
                bhp = default_inj_bhp
                if len(exp) >= 7:
                    cand = _parse_float_opt(exp[6])
                    if cand is not None:
                        cand_bar = float(cand) * press_to_bar
                        if cand_bar > initial_pressure:
                            bhp = cand_bar
                inj_wells[wname] = bhp

    prod_wells: Dict[str, float] = {}
    for kw in ("WCONPROD", "WCONHIST"):
        for blk in _extract_all_keyword_blocks(combined, kw):
            for rec in _tokenize_eclipse_records(blk):
                exp = _expand_record_tokens(rec, max_total=16)
                if exp and exp[0]:
                    wname = exp[0].strip()
                    bhp = default_prod_bhp
                    if kw == "WCONPROD" and len(exp) >= 9:
                        cand = _parse_float_opt(exp[8])
                        if cand is not None:
                            cand_bar = float(cand) * press_to_bar
                            if 5.0 <= cand_bar < initial_pressure:
                                bhp = cand_bar
                    prod_wells[wname] = bhp

    wells: List[Dict] = []
    for wname, (wi, wj) in well_coords.items():
        k1, k2 = well_comp.get(wname, (0, max(0, nz - 1)))
        if wname in inj_wells:
            wtype = "INJ"
            bhp = inj_wells[wname]
        else:
            wtype = "PROD"
            bhp = prod_wells.get(wname, default_prod_bhp)
        wells.append(
            {
                "name": wname,
                "i": wi,
                "j": wj,
                "k1": min(k1, k2),
                "k2": max(k1, k2),
                "type": wtype,
                "bhp": float(bhp),
                "zero_based": True,
            }
        )

    if not wells:
        wells = generate_well_pattern(nx, ny, nz, "five_spot", initial_pressure)

    return {
        "dimens": (nx, ny, nz),
        "units": units,
        "has_gas": has_gas,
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
    timesteps_days: Optional[List[float]] = None,
    top_depth: float = 2400.0,
) -> Path:
    """
    Write a valid standalone 2-phase (OIL+WATER) Cartesian Eclipse .DATA deck and
    LIBRARY_OF_MODULS matching physical dimensions, dead-oil PVDO, and well controls.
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

    # PVDO.INC (2-phase dead oil: strictly increasing P, decreasing Bo, non-decreasing mu)
    p_low = max(10.0, round(initial_pressure * 0.4, 2))
    p_mid = round(max(p_low + 15.0, float(initial_pressure)), 2)
    p_high = round(p_mid + 120.0, 2)
    mu_mid = max(0.15, float(oil_viscosity))
    mu_low = round(max(0.10, mu_mid * 0.94), 4)
    mu_high = round(mu_mid * 1.08, 4)
    (mod_dir / "PVDO.INC").write_text(
        "PVDO\n"
        "-- P(bar)   Bo(rm3/sm3)   Viscosity(cP)\n"
        f"  {p_low:.2f}    1.1200        {mu_low:.4f}\n"
        f"  {p_mid:.2f}    1.1050        {mu_mid:.4f}\n"
        f"  {p_high:.2f}    1.0920        {mu_high:.4f} /\n",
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

    # OFP.INC
    (mod_dir / "OFP.INC").write_text(
        "SWOF\n"
        "-- Sw      Krw      Krow     Pcow(bar)\n"
        "  0.2000   0.0000   1.0000   0.500\n"
        "  0.3000   0.0150   0.6400   0.250\n"
        "  0.4000   0.0650   0.3600   0.120\n"
        "  0.5000   0.1550   0.1600   0.060\n"
        "  0.6000   0.2900   0.0450   0.020\n"
        "  0.7500   0.6200   0.0000   0.000\n"
        "  1.0000   1.0000   0.0000   0.000 /\n",
        encoding="utf-8",
    )

    # EQUIL.INC (2-phase oil-water)
    owc = top_depth + max(50.0, nz * dz + 40.0)
    (mod_dir / "EQUIL.INC").write_text(
        "EQUIL\n"
        "-- DATUM   PRESS     OWC     PCOW   GOC  PCOG  RSVD  RVVD  ACCURACY\n"
        f"  {top_depth:.2f}  {initial_pressure:.2f}  {owc:.2f}  0.000  0.0  0.000  0     0     0 /\n",
        encoding="utf-8",
    )

    # SUMMARY.INC
    well_names_line = " ".join(f"'{w['name']}'" for w in wells) if wells else "/"
    wbhp_block = f"WBHP\n  {well_names_line} /\n" if wells else ""
    (mod_dir / "SUMMARY.INC").write_text(
        f"FOPR\nFWPR\nFOPT\nFWPT\nFWCT\nFPR\n{wbhp_block}",
        encoding="utf-8",
    )

    # SCHEDULE.SCH (wells belong to valid sub-group 'G1', never reserved root 'FIELD')
    sched_lines = [
        "GRUPTREE",
        "  'G1'  'FIELD' /",
        "/",
        "",
        "WELSPECS",
        "-- WELL    GROUP   I    J   DEPTH  PHASE",
    ]
    for w in wells:
        off = 1 if w.get("zero_based", True) else 0
        wi = int(w["i"]) + off
        wj = int(w["j"]) + off
        phase = "WATER" if w["type"] == "INJ" else "OIL"
        sched_lines.append(
            f"  '{w['name']}'  'G1'  {wi}  {wj}  {top_depth:.1f}  '{phase}' /"
        )
    sched_lines.append("/")
    sched_lines.append("")
    sched_lines.append("COMPDAT")
    sched_lines.append("-- WELL    I    J   K1   K2   STATUS  SAT  CF   DIAM")
    for w in wells:
        off = 1 if w.get("zero_based", True) else 0
        wi = int(w["i"]) + off
        wj = int(w["j"]) + off
        k1 = int(w["k1"]) + off
        k2 = int(w["k2"]) + off
        sched_lines.append(
            f"  '{w['name']}'  {wi}  {wj}  {min(k1, k2)}  {max(k1, k2)}  'OPEN'  1*  1*  0.20 /"
        )
    sched_lines.append("/")
    sched_lines.append("")

    prods = [w for w in wells if w["type"] == "PROD"]
    injs = [w for w in wells if w["type"] == "INJ"]
    if prods:
        sched_lines.append("WCONPROD")
        for w in prods:
            sched_lines.append(f"  '{w['name']}'  'OPEN'  'BHP'  5*  {w['bhp']:.1f} /")
        sched_lines.append("/")
        sched_lines.append("")

    if injs:
        sched_lines.append("WCONINJE")
        for w in injs:
            sched_lines.append(f"  '{w['name']}'  'WATER'  'OPEN'  'BHP'  1*  1*  {w['bhp']:.1f} /")
        sched_lines.append("/")
        sched_lines.append("")

    if timesteps_days and len(timesteps_days) >= 1:
        prev = 0.0
        dts = []
        for t in timesteps_days:
            dts.append(f"{max(1.0, float(t) - prev):.1f}")
            prev = float(t)
        tstep_str = " ".join(dts)
    else:
        tstep_str = "24*120.0"
    sched_lines.extend(["TSTEP", f"  {tstep_str} /"])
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
        "  'LIBRARY_OF_MODULS/PVDO.INC' /\n"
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
