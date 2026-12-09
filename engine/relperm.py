"""
Relative Permeability (OFP / SWOF) Module for 2-Phase Oil-Water Systems.
Supports Brooks-Corey and LET analytical correlations with full endpoint control
and monotonic SWOF table generation for Eclipse / tNavigator decks and 3D IMPES.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

DEFAULT_RELPERM: Dict[str, Any] = {
    "model": "corey",
    "swc": 0.20,
    "sor": 0.25,
    "krw_max": 0.65,
    "kro_max": 1.00,
    "nw": 2.0,
    "no": 2.0,
    "lw": 2.0,
    "ew": 1.0,
    "tw": 2.0,
    "lo": 2.0,
    "eo": 1.0,
    "to": 2.0,
    "pc_max": 0.50,
}


def normalize_relperm_config(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Validate and clamp Corey/LET relative permeability parameters."""
    raw = dict(DEFAULT_RELPERM)
    if cfg:
        for k, v in cfg.items():
            if k in raw and v is not None:
                raw[k] = v

    model = str(raw["model"]).strip().lower()
    if model not in {"corey", "let"}:
        raise ValueError(f"Неподдерживаемая модель ОФП: {model}. Доступны 'corey' и 'let'.")

    swc = float(np.clip(float(raw["swc"]), 0.02, 0.45))
    sor = float(np.clip(float(raw["sor"]), 0.02, 0.45))
    if (swc + sor) > 0.85 + 1e-9:
        raise ValueError(
            f"Сумма концевых насыщенностей Swc + Sor ({swc + sor:.2f}) не должна превышать 0.85."
        )

    return {
        "model": model,
        "swc": round(swc, 4),
        "sor": round(sor, 4),
        "krw_max": round(float(np.clip(float(raw["krw_max"]), 0.05, 1.0)), 4),
        "kro_max": round(float(np.clip(float(raw["kro_max"]), 0.10, 1.0)), 4),
        "nw": round(float(np.clip(float(raw["nw"]), 0.5, 6.0)), 3),
        "no": round(float(np.clip(float(raw["no"]), 0.5, 6.0)), 3),
        "lw": round(float(np.clip(float(raw["lw"]), 0.5, 6.0)), 3),
        "ew": round(float(np.clip(float(raw["ew"]), 0.1, 10.0)), 3),
        "tw": round(float(np.clip(float(raw["tw"]), 0.5, 6.0)), 3),
        "lo": round(float(np.clip(float(raw["lo"]), 0.5, 6.0)), 3),
        "eo": round(float(np.clip(float(raw["eo"]), 0.1, 10.0)), 3),
        "to": round(float(np.clip(float(raw["to"]), 0.5, 6.0)), 3),
        "pc_max": round(float(np.clip(float(raw["pc_max"]), 0.0, 5.0)), 3),
    }


def evaluate_relperm(
    sw: np.ndarray | float,
    cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate oil-water relative permeabilities (krw, kro) for water saturation sw.
    Handles mobile two-phase zone [Swc, 1 - Sor] via Corey or LET, and pure-water
    extension (1 - Sor, 1.0] up to Krw(1.0) = 1.0, Kro = 0.0.
    """
    c = normalize_relperm_config(cfg)
    sw_arr = np.asarray(sw, dtype=np.float64)
    swc = float(c["swc"])
    sor = float(c["sor"])
    krw_max = float(c["krw_max"])
    kro_max = float(c["kro_max"])
    span = max(1.0 - swc - sor, 1e-6)
    swn = np.clip((sw_arr - swc) / span, 0.0, 1.0)

    if c["model"] == "corey":
        krw_mob = krw_max * (swn ** float(c["nw"]))
        kro_mob = kro_max * ((1.0 - swn) ** float(c["no"]))
    else:
        lw, ew, tw = float(c["lw"]), float(c["ew"]), float(c["tw"])
        lo, eo, to = float(c["lo"]), float(c["eo"]), float(c["to"])
        one_minus = 1.0 - swn
        swn_lw = swn ** lw
        omp_tw = one_minus ** tw
        krw_ratio = np.where(
            swn <= 0.0,
            0.0,
            np.where(swn >= 1.0, 1.0, swn_lw / np.maximum(swn_lw + ew * omp_tw, 1e-15)),
        )
        omp_lo = one_minus ** lo
        swn_to = swn ** to
        kro_ratio = np.where(
            swn >= 1.0,
            0.0,
            np.where(swn <= 0.0, 1.0, omp_lo / np.maximum(omp_lo + eo * swn_to, 1e-15)),
        )
        krw_mob = krw_max * krw_ratio
        kro_mob = kro_max * kro_ratio

    sw_max_oil = 1.0 - sor
    water_tail = krw_max + (1.0 - krw_max) * np.clip((sw_arr - sw_max_oil) / max(sor, 1e-6), 0.0, 1.0)
    krw = np.where(sw_arr > sw_max_oil, water_tail, krw_mob)
    kro = np.where(sw_arr >= sw_max_oil - 1e-12, 0.0, kro_mob)
    return np.clip(krw, 0.0, 1.0), np.clip(kro, 0.0, 1.0)


def build_swof_table(
    cfg: Optional[Dict[str, Any]] = None,
    n_points: int = 15,
) -> List[Tuple[float, float, float, float]]:
    """Build monotonic Eclipse SWOF table [(Sw, Krw, Kro, Pcow_bar), ...]."""
    c = normalize_relperm_config(cfg)
    swc = float(c["swc"])
    sor = float(c["sor"])
    pc_max = float(c["pc_max"])
    sw_end = round(1.0 - sor, 6)

    n_pts = max(5, int(n_points))
    sw_vals = np.linspace(swc, sw_end, n_pts)
    krw_arr, kro_arr = evaluate_relperm(sw_vals, c)
    span = max(sw_end - swc, 1e-6)
    swn = np.clip((sw_vals - swc) / span, 0.0, 1.0)
    pcow_arr = pc_max * ((1.0 - swn) ** 2.0)

    # Enforce strict monotonicity for Eclipse/tNavigator compatibility
    krw_list: List[float] = []
    kro_list: List[float] = []
    pc_list: List[float] = []
    prev_kw = 0.0
    prev_ko = float(c["kro_max"])
    prev_pc = pc_max
    for idx in range(len(sw_vals)):
        kw = max(prev_kw, float(krw_arr[idx]))
        ko = min(prev_ko, float(kro_arr[idx]))
        pc = min(prev_pc, float(pcow_arr[idx]))
        if idx == 0:
            kw = 0.0
            ko = float(c["kro_max"])
        elif idx == len(sw_vals) - 1:
            ko = 0.0
            pc = 0.0
        prev_kw, prev_ko, prev_pc = kw, ko, pc
        krw_list.append(round(kw, 5))
        kro_list.append(round(ko, 5))
        pc_list.append(round(pc, 4))

    rows: List[Tuple[float, float, float, float]] = [
        (round(float(sw_vals[i]), 4), krw_list[i], kro_list[i], pc_list[i])
        for i in range(len(sw_vals))
    ]
    if sw_end < 0.9999:
        rows.append((1.0000, 1.00000, 0.00000, 0.0000))
    return rows


def format_swof_inc(cfg: Optional[Dict[str, Any]] = None) -> str:
    """Format an Eclipse SWOF include file from Corey or LET configuration."""
    c = normalize_relperm_config(cfg)
    rows = build_swof_table(c)
    header = (
        "SWOF\n"
        f"-- Model: {c['model'].upper()} | Swc={c['swc']:.2f}, Sor={c['sor']:.2f}, "
        f"Krw_max={c['krw_max']:.2f}, Kro_max={c['kro_max']:.2f}\n"
        "-- Sw      Krw       Krow      Pcow(bar)\n"
    )
    body_lines = [
        f"  {sw:.4f}   {kw:.5f}   {ko:.5f}   {pc:.4f}" + (" /" if idx == len(rows) - 1 else "")
        for idx, (sw, kw, ko, pc) in enumerate(rows)
    ]
    return header + "\n".join(body_lines) + "\n"
