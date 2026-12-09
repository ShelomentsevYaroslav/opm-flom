"""
Cartesian Eclipse Deck Builder, Well Pattern Generator, and Deck Parameter Parser
for SynthFlowGen.
"""

from __future__ import annotations

import fnmatch
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from engine.deck_io import DeckParser
from engine.relperm import format_swof_inc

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


def _parse_finite_float(tok: str) -> Optional[float]:
    try:
        val = float(tok.strip().replace("D", "E").replace("d", "e"))
        return val if math.isfinite(val) else None
    except ValueError:
        return None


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
                v = _parse_finite_float(val_str)
                if v is not None:
                    vals.extend([v] * cnt)
            if len(vals) >= max_total:
                break
        else:
            if len(vals) >= max_total:
                break
            v = _parse_finite_float(t)
            if v is not None:
                vals.append(v)
    return vals


def _extract_all_keyword_blocks(
    clean_text: str,
    keyword: str,
    multi_record: bool = False,
) -> List[str]:
    """
    Extract all standalone keyword blocks cleanly using Eclipse '/' termination
    (supporting unquoted names inside WELSPECS/COMPDAT/WCONPROD/WCONINJE)
    or structural stop keywords when trailing '/' is omitted.
    """
    header_pat = re.compile(rf"(?im)^\s*{re.escape(keyword)}\s*\n")
    blocks: List[str] = []
    for m in header_pat.finditer(clean_text):
        start = m.end()
        if multi_record:
            _, end_pos = DeckParser._scan_block_records_streaming(
                clean_text, start, stop_keywords=DeckParser.BLOCK_STOP_KEYWORDS
            )
            blocks.append(clean_text[start:end_pos])
        else:
            stop_pos = len(clean_text)
            for tm in re.finditer(r"'[^']*'|/|[^\s,/]+", clean_text[start:]):
                tok = tm.group(0)
                if tok == "/":
                    stop_pos = start + tm.end()
                    break
                if not tok.startswith("'") and tok.upper() in DeckParser.BLOCK_STOP_KEYWORDS:
                    stop_pos = start + tm.start()
                    break
            blocks.append(clean_text[start:stop_pos])
    return blocks


def _extract_keyword_block(clean_text: str, keyword: str, multi_record: bool = False) -> Optional[str]:
    """Return first standalone Eclipse keyword block or None."""
    blocks = _extract_all_keyword_blocks(clean_text, keyword, multi_record=multi_record)
    return blocks[0] if blocks else None


def _read_safe_deck_texts(master_data_path: Path) -> List[str]:
    """Read master deck and all safe INCLUDE files within the master directory."""
    master_dir = master_data_path.parent.resolve()
    texts: List[str] = []
    visited = set()

    def _visit(path: Path) -> None:
        resolved = path.resolve()
        if resolved in visited or len(visited) >= DeckParser.MAX_INCLUDE_FILES:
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
            r"(?im)^\s*INCLUDE\b\s*(?:['\"]([^'\"]+)['\"]|([^\s]+))(?:\s*/|\s|$)",
            clean,
        )
        for q_inc, u_inc in inc_matches:
            inc_rel = (q_inc or u_inc).strip()
            if not q_inc:
                inc_rel = inc_rel.rstrip("/")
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
    return DeckParser._tokenize_eclipse_records(block, stop_keywords=DeckParser.BLOCK_STOP_KEYWORDS)


def _parse_float_opt(tok: Optional[str]) -> Optional[float]:
    if tok is None:
        return None
    return _parse_finite_float(tok)


def parse_deck_simulation_params(master_data_path: Path) -> Dict:
    """
    Extract grid spacing (dx, dy, dz), fluid properties (oil_density, oil_viscosity,
    initial_pressure), and well schedule (WELSPECS/COMPDAT/WCONPROD/WCONINJE)
    from an Eclipse .DATA deck cleanly expanding n* defaults and converting FIELD/LAB to METRIC.
    """
    meta = DeckParser.parse_master_deck(master_data_path)
    dimens = meta["dimens"] or (15, 15, 6)
    nx, ny, nz = int(dimens[0]), int(dimens[1]), int(dimens[2])
    expected_cells = max(1, min(nx * ny * nz, MAX_PARSE_EXPANDED))

    texts = _read_safe_deck_texts(master_data_path)
    combined = "\n".join(texts)

    grid_hdr = re.search(r"(?im)^\s*GRID\b", combined)
    runspec_text = combined[: grid_hdr.start()] if grid_hdr else combined

    if re.search(r"(?im)^\s*METRIC\b", runspec_text):
        units = "METRIC"
    elif re.search(r"(?im)^\s*LAB\b", runspec_text):
        units = "LAB"
    elif re.search(r"(?im)^\s*FIELD\b", runspec_text):
        units = "FIELD"
    else:
        units = "METRIC"

    has_gas = bool(re.search(r"(?im)^\s*GAS\b", runspec_text))
    if units == "FIELD":
        len_to_m = 0.3048
        press_to_bar = 0.06894757
        dens_to_kgm3 = 16.018463
    elif units == "LAB":
        len_to_m = 0.01
        press_to_bar = 1.01325
        dens_to_kgm3 = 1000.0
    else:
        len_to_m = 1.0
        press_to_bar = 1.0
        dens_to_kgm3 = 1.0

    dx, dy, dz = 50.0, 50.0, 5.0
    found_axes = set()
    for axis_kws, target in ((("DX", "DXV"), "dx"), (("DY", "DYV"), "dy"), (("DZ", "DZV"), "dz")):
        for axis_kw in axis_kws:
            blk = _extract_keyword_block(combined, axis_kw, multi_record=False)
            if blk:
                arr_str = blk.split("/")[0]
                limit = max(nx, ny, nz) if axis_kw.endswith("V") else expected_cells
                vals = [v * len_to_m for v in _expand_numeric_array(arr_str.split(), max_total=limit) if v > 0]
                if vals:
                    mean_val = float(np.mean(vals))
                    if target == "dx":
                        dx = mean_val
                    elif target == "dy":
                        dy = mean_val
                    else:
                        dz = mean_val
                    found_axes.add(target)
                    break

    if len(found_axes) < 3:
        equals_axis_weighted: Dict[str, List[Tuple[float, int]]] = {"DX": [], "DY": [], "DZ": []}
        for eq_m in re.finditer(r"(?im)^\s*EQUALS\s*\n", combined):
            eq_recs, _ = DeckParser._scan_block_records_streaming(
                combined, eq_m.end(), stop_keywords=DeckParser.BLOCK_STOP_KEYWORDS
            )
            for rec in eq_recs:
                exp = _expand_record_tokens(rec, max_total=10)
                if len(exp) >= 2 and exp[0]:
                    kw_u = exp[0].upper()
                    if kw_u in equals_axis_weighted:
                        v = _parse_float_opt(exp[1])
                        if v is not None and v > 0:
                            try:
                                i1, i2, j1, j2, k1, k2, _ = DeckParser._parse_box_bounds(exp[2:8], (nx, ny, nz))
                                w_cells = max(1, (i2 - i1 + 1) * (j2 - j1 + 1) * (k2 - k1 + 1))
                            except ValueError:
                                w_cells = 1
                            equals_axis_weighted[kw_u].append((v * len_to_m, w_cells))
        for target, eq_kw in (("dx", "DX"), ("dy", "DY"), ("dz", "DZ")):
            pairs = equals_axis_weighted[eq_kw]
            if target not in found_axes and pairs:
                tot_w = sum(w for _, w in pairs)
                w_mean = sum(val * w for val, w in pairs) / max(1, tot_w)
                if target == "dx":
                    dx = float(w_mean)
                elif target == "dy":
                    dy = float(w_mean)
                else:
                    dz = float(w_mean)

    oil_density = 820.0
    density_found = False
    density_blk = _extract_keyword_block(combined, "DENSITY", multi_record=False)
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
        gravity_blk = _extract_keyword_block(combined, "GRAVITY", multi_record=False)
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
    equil_blk = _extract_keyword_block(combined, "EQUIL", multi_record=False)
    if equil_blk:
        recs = _tokenize_eclipse_records(equil_blk)
        if recs:
            exp = _expand_record_tokens(recs[0], max_total=12)
            p0 = _parse_float_opt(exp[1]) if len(exp) >= 2 else None
            if p0 is not None:
                p_bar = float(p0) * press_to_bar
                if 1.0 <= p_bar <= 1500.0:
                    initial_pressure = p_bar

    oil_viscosity = 2.0
    pvto_blk = _extract_keyword_block(combined, "PVTO", multi_record=True)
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
        pvdo_blk = _extract_keyword_block(combined, "PVDO", multi_record=True)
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
    for welspecs_blk in _extract_all_keyword_blocks(combined, "WELSPECS", multi_record=True):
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
    for compdat_blk in _extract_all_keyword_blocks(combined, "COMPDAT", multi_record=True):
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

    inj_rules: List[Tuple[str, Optional[float]]] = []
    for wconinje_blk in _extract_all_keyword_blocks(combined, "WCONINJE", multi_record=True):
        for rec in _tokenize_eclipse_records(wconinje_blk):
            exp = _expand_record_tokens(rec, max_total=16)
            if exp and exp[0]:
                pat = exp[0].strip()
                explicit_bhp: Optional[float] = None
                if len(exp) >= 7:
                    cand = _parse_float_opt(exp[6])
                    if cand is not None:
                        cand_bar = float(cand) * press_to_bar
                        if cand_bar > initial_pressure:
                            explicit_bhp = cand_bar
                inj_rules.append((pat, explicit_bhp))

    prod_rules: List[Tuple[str, Optional[float]]] = []
    for kw in ("WCONHIST", "WCONPROD"):
        for blk in _extract_all_keyword_blocks(combined, kw, multi_record=True):
            for rec in _tokenize_eclipse_records(blk):
                exp = _expand_record_tokens(rec, max_total=16)
                if exp and exp[0]:
                    pat = exp[0].strip()
                    explicit_bhp = None
                    if kw == "WCONPROD" and len(exp) >= 9:
                        cand = _parse_float_opt(exp[8])
                        if cand is not None:
                            cand_bar = float(cand) * press_to_bar
                            if 1.0 <= cand_bar < initial_pressure:
                                explicit_bhp = cand_bar
                    prod_rules.append((pat, explicit_bhp))

    def _match_rules(name: str, rules: List[Tuple[str, Optional[float]]]) -> Tuple[bool, Optional[float]]:
        matched = False
        best_bhp: Optional[float] = None
        for pat, val in rules:
            if pat == name or (("*" in pat or "?" in pat) and fnmatch.fnmatchcase(name, pat)):
                matched = True
                if val is not None:
                    best_bhp = val
        return matched, best_bhp

    wells: List[Dict] = []
    for wname, (wi, wj) in well_coords.items():
        k1, k2 = well_comp.get(wname, (0, max(0, nz - 1)))
        is_inj, inj_bhp = _match_rules(wname, inj_rules)
        if is_inj:
            wtype = "INJ"
            bhp = inj_bhp if inj_bhp is not None else default_inj_bhp
        else:
            wtype = "PROD"
            _, prod_bhp = _match_rules(wname, prod_rules)
            bhp = prod_bhp if prod_bhp is not None else default_prod_bhp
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


def _wrap_tokens(tokens: List[str], per_line: int = 8) -> str:
    lines: List[str] = []
    for idx in range(0, len(tokens), per_line):
        lines.append("  " + "  ".join(tokens[idx : idx + per_line]))
    return "\n".join(lines)


def build_top_surface(
    nx: int,
    ny: int,
    top_depth: float = 2400.0,
    structure_type: str = "flat",
    amplitude_m: float = 0.0,
) -> np.ndarray:
    """
    Build a 2D structural top surface (ny, nx) in TVD meters (positive downward).
    Supports 'flat', 'anticline', 'monocline', and 'syncline'.
    """
    nx_i = max(1, int(nx))
    ny_i = max(1, int(ny))
    t0 = float(top_depth)
    amp = max(0.0, float(amplitude_m))
    stype = str(structure_type or "flat").strip().lower()
    if stype == "flat" or amp <= 1e-6 or (nx_i == 1 and ny_i == 1):
        return np.full((ny_i, nx_i), t0, dtype=np.float64)

    xn = np.linspace(-1.0, 1.0, nx_i) if nx_i > 1 else np.array([0.0], dtype=np.float64)
    yn = np.linspace(-1.0, 1.0, ny_i) if ny_i > 1 else np.array([0.0], dtype=np.float64)
    if stype == "monocline":
        x_frac = np.linspace(0.0, 1.0, nx_i) if nx_i > 1 else np.linspace(0.0, 1.0, ny_i)
        if nx_i > 1:
            return t0 + amp * np.broadcast_to(x_frac[None, :], (ny_i, nx_i)).copy()
        return t0 + amp * np.broadcast_to(x_frac[:, None], (ny_i, nx_i)).copy()

    r2 = (yn[:, None] ** 2) + (xn[None, :] ** 2)
    gauss = np.exp(-2.2 * r2)
    span = max(float(np.max(gauss) - np.min(gauss)), 1e-9)
    if stype == "anticline":
        # Crest at top_depth in center, dipping downward to top_depth + amp at flanks
        frac = (float(np.max(gauss)) - gauss) / span
    elif stype == "syncline":
        # Edges at top_depth, trough dipping downward to top_depth + amp at center
        frac = (gauss - float(np.min(gauss))) / span
    else:
        raise ValueError(f"Unsupported structure_type: {structure_type}")
    return t0 + amp * frac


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
    dxv: Optional[List[float]] = None,
    dyv: Optional[List[float]] = None,
    dzv: Optional[List[float]] = None,
    owc_depth: Optional[float] = None,
    tops_2d: Optional[np.ndarray] = None,
    relperm_config: Optional[Dict] = None,
) -> Path:
    """
    Write a valid standalone 2-phase (OIL+WATER) Cartesian Eclipse .DATA deck with
    section-sorted include folders (GRID/, PROPS/, SOLUTION/, SUMMARY/, SCHEDULE/),
    structural TOPS, custom EQUIL OWC, and Corey/LET SWOF tables.
    """
    nx, ny, nz = dimens
    total_cells = nx * ny * nz
    grid_dir = model_dir / "GRID"
    props_dir = model_dir / "PROPS"
    solution_dir = model_dir / "SOLUTION"
    summary_dir = model_dir / "SUMMARY"
    schedule_dir = model_dir / "SCHEDULE"
    for sec_dir in (grid_dir, props_dir, solution_dir, summary_dir, schedule_dir):
        sec_dir.mkdir(parents=True, exist_ok=True)

    # PROPS/DENSITY.INC
    (props_dir / "DENSITY.INC").write_text(
        "DENSITY\n"
        "-- Oil(kg/m3)  Water(kg/m3)  Gas(kg/m3)\n"
        f"  {oil_density:.2f}      1000.00       0.85 /\n",
        encoding="utf-8",
    )

    # PROPS/PVDO.INC (2-phase dead oil covering full operating pressure span without extrapolation)
    prod_bhps = [float(w["bhp"]) for w in wells if w.get("type") != "INJ" and w.get("bhp") is not None]
    inj_bhps = [float(w["bhp"]) for w in wells if w.get("type") == "INJ" and w.get("bhp") is not None]
    p_low_cand = [initial_pressure * 0.4] + [b * 0.8 for b in prod_bhps]
    p_low = max(1.0, round(min(p_low_cand), 2))
    p_mid = round(max(p_low + 5.0, float(initial_pressure)), 2)
    p_high_cand = [p_mid + 120.0] + [b + 50.0 for b in inj_bhps]
    p_high = round(max(p_high_cand), 2)
    mu_mid = max(0.15, float(oil_viscosity))
    mu_low = round(max(0.10, mu_mid * 0.94), 4)
    mu_high = round(mu_mid * 1.08, 4)
    (props_dir / "PVDO.INC").write_text(
        "PVDO\n"
        "-- P(bar)   Bo(rm3/sm3)   Viscosity(cP)\n"
        f"  {p_low:.2f}    1.1200        {mu_low:.4f}\n"
        f"  {p_mid:.2f}    1.1050        {mu_mid:.4f}\n"
        f"  {p_high:.2f}    1.0920        {mu_high:.4f} /\n",
        encoding="utf-8",
    )

    # PROPS/PVTW.INC, PROPS/ROCK.INC, PROPS/SWOF.INC
    (props_dir / "PVTW.INC").write_text(
        "PVTW\n"
        f"  {initial_pressure:.2f}  1.005  1.45E-5  0.50  0.0 /\n",
        encoding="utf-8",
    )
    (props_dir / "ROCK.INC").write_text(
        "ROCK\n"
        f"  {initial_pressure:.2f}  1.45E-5 /\n",
        encoding="utf-8",
    )
    (props_dir / "SWOF.INC").write_text(
        format_swof_inc(relperm_config),
        encoding="utf-8",
    )

    # SOLUTION/EQUIL.INC (2-phase oil-water with configurable OWC)
    has_tops = tops_2d is not None and np.asarray(tops_2d).shape == (ny, nx)
    max_top = float(np.max(tops_2d)) if has_tops else float(top_depth)
    owc = float(owc_depth) if owc_depth is not None else round(max_top + max(5.0, nz * dz + 5.0), 2)
    (solution_dir / "EQUIL.INC").write_text(
        "EQUIL\n"
        "-- DATUM   PRESS     OWC     PCOW   GOC  PCOG  RSVD  RVVD  ACCURACY\n"
        f"  {top_depth:.2f}  {initial_pressure:.2f}  {owc:.2f}  0.000  0.0  0.000  0     0     0 /\n",
        encoding="utf-8",
    )

    # SUMMARY/SUMMARY.INC (wrapped cleanly under 80 columns for Eclipse compatibility)
    if wells:
        wbhp_tokens = [f"'{w['name']}'" for w in wells]
        wbhp_block = "WBHP\n" + _wrap_tokens(wbhp_tokens, per_line=5) + " /\n"
    else:
        wbhp_block = ""
    (summary_dir / "SUMMARY.INC").write_text(
        f"FOPR\nFWPR\nFOPT\nFWPT\nFWCT\nFPR\n{wbhp_block}",
        encoding="utf-8",
    )

    # SCHEDULE/SCHEDULE.SCH (wells belong to valid sub-group 'G1', never reserved root 'FIELD')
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
        wi_0 = max(0, min(nx - 1, int(w["i"]) + off - 1))
        wj_0 = max(0, min(ny - 1, int(w["j"]) + off - 1))
        wi = wi_0 + 1
        wj = wj_0 + 1
        w_depth = float(tops_2d[wj_0, wi_0]) if has_tops else float(top_depth)
        phase = "WATER" if w["type"] == "INJ" else "OIL"
        sched_lines.append(
            f"  '{w['name']}'  'G1'  {wi}  {wj}  {w_depth:.2f}  '{phase}' /"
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
        tstep_body = _wrap_tokens(dts, per_line=8) + " /"
    else:
        tstep_body = "  24*120.0 /"
    sched_lines.extend(["TSTEP", tstep_body])
    (schedule_dir / "SCHEDULE.SCH").write_text("\n".join(sched_lines) + "\n", encoding="utf-8")

    # Master .DATA file
    layer_cells = nx * ny
    if dxv is not None and len(dxv) == nx and len(set(round(float(v), 4) for v in dxv)) > 1:
        dx_sec = "DXV\n" + _wrap_tokens([f"{float(v):.4f}" for v in dxv], per_line=10) + " /\n"
    else:
        dx_sec = f"DX\n  {total_cells}*{dx:.4f} /\n"
    if dyv is not None and len(dyv) == ny and len(set(round(float(v), 4) for v in dyv)) > 1:
        dy_sec = "DYV\n" + _wrap_tokens([f"{float(v):.4f}" for v in dyv], per_line=10) + " /\n"
    else:
        dy_sec = f"DY\n  {total_cells}*{dy:.4f} /\n"
    if dzv is not None and len(dzv) == nz and len(set(round(float(v), 4) for v in dzv)) > 1:
        dz_sec = "DZV\n" + _wrap_tokens([f"{float(v):.4f}" for v in dzv], per_line=10) + " /\n"
    else:
        dz_sec = f"DZ\n  {total_cells}*{dz:.4f} /\n"

    if has_tops and np.ptp(tops_2d) > 1e-4:
        DeckParser.write_property_inc(
            grid_dir / f"{model_name}_TOPS.inc",
            "TOPS",
            np.asarray(tops_2d, dtype=np.float64).reshape((1, ny, nx)),
        )
        tops_sec = f"INCLUDE\n  'GRID/{model_name}_TOPS.inc' /\n\n"
    else:
        tops_sec = f"TOPS\n  {layer_cells}*{top_depth:.2f} /\n\n"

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
        "  1  1  25  20  1  20  20  1 /\n"
        "WELLDIMS\n"
        f"  {max(10, len(wells) + 2)}  {max(4, nz)}  2  {max(10, len(wells) + 2)} /\n"
        "START\n"
        "  1 'JAN' 2026 /\n\n"
        "GRID\n\n"
        f"{dx_sec}{dy_sec}{dz_sec}"
        f"{tops_sec}"
        "INCLUDE\n"
        f"  'GRID/{model_name}_PORO.inc' /\n"
        "INCLUDE\n"
        f"  'GRID/{model_name}_PERMX.inc' /\n"
        "INCLUDE\n"
        f"  'GRID/{model_name}_PERMY.inc' /\n"
        "INCLUDE\n"
        f"  'GRID/{model_name}_PERMZ.inc' /\n"
        "INCLUDE\n"
        f"  'GRID/{model_name}_NTG.inc' /\n\n"
        "PROPS\n\n"
        "INCLUDE\n"
        "  'PROPS/DENSITY.INC' /\n"
        "INCLUDE\n"
        "  'PROPS/PVDO.INC' /\n"
        "INCLUDE\n"
        "  'PROPS/PVTW.INC' /\n"
        "INCLUDE\n"
        "  'PROPS/ROCK.INC' /\n"
        "INCLUDE\n"
        "  'PROPS/SWOF.INC' /\n\n"
        "SOLUTION\n\n"
        "INCLUDE\n"
        "  'SOLUTION/EQUIL.INC' /\n\n"
        "SUMMARY\n\n"
        "INCLUDE\n"
        "  'SUMMARY/SUMMARY.INC' /\n\n"
        "SCHEDULE\n\n"
        "INCLUDE\n"
        "  'SCHEDULE/SCHEDULE.SCH' /\n\n"
        "END\n"
    )
    data_path = model_dir / f"{model_name}.DATA"
    data_path.write_text(data_content, encoding="utf-8")
    return data_path
