"""
Pure Python (NumPy + SciPy) Reservoir Upscaling Engine for SynthFlowGen.
Supports volume-preserving porosity/NTG averaging and 6 permeability upscaling methods
including analytical Cardwell-Parsons and local steady-state Flow-based Darcy solves.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

MAX_UPSCALE_UPLOAD_CELLS = 150_000
MAX_FLOW_BLOCK_CELLS = 512

UPSCALE_METHODS: Dict[str, str] = {
    "cardwell_parsons": "Кардвелл–Парсонс (арифм.-гарм.)",
    "flow_based": "Гидродинамический (Flow-based Дарси)",
    "harmonic_arithmetic": "Гармонико-арифметический (слоистый)",
    "geometric": "Среднее геометрическое",
    "arithmetic": "Среднее арифметическое (верхняя граница)",
    "harmonic": "Среднее гармоническое (нижняя граница)",
}


def partition_axis(n_fine: int, factor: int) -> List[Tuple[int, int]]:
    """Split a fine grid axis [0..n_fine) into contiguous slices of width up to `factor`."""
    n = max(1, int(n_fine))
    f = max(1, min(int(factor), n))
    return [(start, min(start + f, n)) for start in range(0, n, f)]


def suggest_upscale_factors(
    dimens: Tuple[int, int, int],
    max_cells: int = 20_000,
) -> Tuple[int, int, int]:
    """Greedily pick integer (fx, fy, fz) so coarse cell count <= max_cells."""
    nx, ny, nz = max(1, int(dimens[0])), max(1, int(dimens[1])), max(1, int(dimens[2]))
    factors = [1, 1, 1]
    dims = (nx, ny, nz)

    def coarse_count(f: List[int]) -> int:
        return (
            math.ceil(dims[0] / f[0])
            * math.ceil(dims[1] / f[1])
            * math.ceil(dims[2] / f[2])
        )

    while coarse_count(factors) > max_cells:
        best_axis = None
        best_c = -1
        for axis in range(3):
            if factors[axis] < min(8, dims[axis]):
                c_axis = math.ceil(dims[axis] / factors[axis])
                if c_axis > best_c:
                    best_c = c_axis
                    best_axis = axis
        if best_axis is None:
            break
        factors[best_axis] += 1

    return (factors[0], factors[1], factors[2])


class ReservoirUpscaler:
    """Computes upscaled reservoir properties, QA metrics, and coarse well locations."""

    K_FLOOR = 1e-4

    @classmethod
    def _arith(cls, blk: np.ndarray) -> float:
        return float(np.mean(np.maximum(blk, cls.K_FLOOR)))

    @classmethod
    def _harm(cls, blk: np.ndarray) -> float:
        safe = np.maximum(blk, cls.K_FLOOR)
        return float(1.0 / np.mean(1.0 / safe))

    @classmethod
    def _geom(cls, blk: np.ndarray) -> float:
        safe = np.maximum(blk, cls.K_FLOOR)
        return float(np.exp(np.mean(np.log(safe))))

    @classmethod
    def _harmonic_arithmetic(cls, blk: np.ndarray, flow_axis: int) -> float:
        """Harmonic mean along flow direction, then arithmetic mean across transverse axes."""
        safe = np.maximum(blk, cls.K_FLOOR)
        harm_along = 1.0 / np.mean(1.0 / safe, axis=flow_axis)
        return float(np.mean(harm_along))

    @classmethod
    def _arithmetic_harmonic(cls, blk: np.ndarray, flow_axis: int) -> float:
        """Arithmetic mean across transverse plane, then harmonic mean along flow direction."""
        safe = np.maximum(blk, cls.K_FLOOR)
        other_axes = tuple(ax for ax in (0, 1, 2) if ax != flow_axis)
        arith_plane = np.mean(safe, axis=other_axes)
        return float(1.0 / np.mean(1.0 / arith_plane))

    @classmethod
    def _cardwell_parsons(cls, blk: np.ndarray, flow_axis: int) -> float:
        k_ha = cls._harmonic_arithmetic(blk, flow_axis)
        k_ah = cls._arithmetic_harmonic(blk, flow_axis)
        return float(np.sqrt(max(k_ha, cls.K_FLOOR) * max(k_ah, cls.K_FLOOR)))

    @classmethod
    def _flow_based(
        cls,
        blk: np.ndarray,
        flow_axis: int,
        dx: float,
        dy: float,
        dz: float,
    ) -> float:
        """
        Solve steady-state single-phase Darcy flow div(K * grad P) = 0 on local block
        with fixed Dirichlet pressures P=1 on inlet face, P=0 on outlet face, no-flow sides.
        """
        safe = np.maximum(blk, cls.K_FLOOR)
        arr = np.moveaxis(safe, flow_axis, 0)
        nf, np1, np2 = arr.shape

        if nf == 1:
            return float(np.mean(arr))
        if np1 == 1 and np2 == 1:
            return float(1.0 / np.mean(1.0 / arr))
        if arr.size > MAX_FLOW_BLOCK_CELLS:
            return cls._cardwell_parsons(blk, flow_axis)

        sizes = (float(dz), float(dy), float(dx))
        other_axes = [ax for ax in (0, 1, 2) if ax != flow_axis]
        d_flow = sizes[flow_axis]
        d_p1 = sizes[other_axes[0]]
        d_p2 = sizes[other_axes[1]]

        n_cells = arr.size
        idx = np.arange(n_cells, dtype=np.int32).reshape((nf, np1, np2))

        rows: List[np.ndarray] = []
        cols: List[np.ndarray] = []
        vals: List[np.ndarray] = []
        diag = np.zeros(n_cells, dtype=np.float64)

        def _add_face_pairs(u: np.ndarray, v: np.ndarray, k_u: np.ndarray, k_v: np.ndarray, geom: float) -> None:
            t = (2.0 * k_u * k_v / (k_u + k_v)) * geom
            u_f = u.ravel()
            v_f = v.ravel()
            t_f = t.ravel()
            rows.append(u_f)
            cols.append(v_f)
            vals.append(-t_f)
            rows.append(v_f)
            cols.append(u_f)
            vals.append(-t_f)
            np.add.at(diag, u_f, t_f)
            np.add.at(diag, v_f, t_f)

        if nf > 1:
            _add_face_pairs(
                idx[:-1, :, :],
                idx[1:, :, :],
                arr[:-1, :, :],
                arr[1:, :, :],
                (d_p1 * d_p2) / d_flow,
            )
        if np1 > 1:
            _add_face_pairs(
                idx[:, :-1, :],
                idx[:, 1:, :],
                arr[:, :-1, :],
                arr[:, 1:, :],
                (d_flow * d_p2) / d_p1,
            )
        if np2 > 1:
            _add_face_pairs(
                idx[:, :, :-1],
                idx[:, :, 1:],
                arr[:, :, :-1],
                arr[:, :, 1:],
                (d_flow * d_p1) / d_p2,
            )

        # Inlet Dirichlet P=1.0, Outlet Dirichlet P=0.0
        in_idx = idx[0, :, :].ravel()
        out_idx = idx[-1, :, :].ravel()
        t_in = (2.0 * arr[0, :, :].ravel()) * (d_p1 * d_p2) / d_flow
        t_out = (2.0 * arr[-1, :, :].ravel()) * (d_p1 * d_p2) / d_flow

        np.add.at(diag, in_idx, t_in)
        np.add.at(diag, out_idx, t_out)

        rhs = np.zeros(n_cells, dtype=np.float64)
        rhs[in_idx] = t_in * 1.0

        diag_idx = np.arange(n_cells, dtype=np.int32)
        rows.append(diag_idx)
        cols.append(diag_idx)
        vals.append(diag)

        mat = sp.csc_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_cells, n_cells),
        )
        p = spla.spsolve(mat, rhs)
        if not np.isfinite(p).all():
            return cls._cardwell_parsons(blk, flow_axis)

        q_in = float(np.sum(t_in * (1.0 - p[in_idx])))
        total_area = (np1 * d_p1) * (np2 * d_p2)
        total_len = nf * d_flow
        k_eff = (q_in * total_len) / max(total_area, 1e-12)

        k_low = cls._harm(arr)
        k_high = cls._arith(arr)
        if not np.isfinite(k_eff) or k_eff <= 0:
            return cls._cardwell_parsons(blk, flow_axis)
        return float(np.clip(k_eff, k_low, k_high))

    @classmethod
    def _upscale_block_k(
        cls,
        blk: np.ndarray,
        flow_axis: int,
        method: str,
        dx: float,
        dy: float,
        dz: float,
    ) -> float:
        if blk.size == 1:
            return float(max(float(blk.flat[0]), cls.K_FLOOR))
        if method == "arithmetic":
            return cls._arith(blk)
        if method == "harmonic":
            return cls._harm(blk)
        if method == "geometric":
            return cls._geom(blk)
        if method == "harmonic_arithmetic":
            return cls._harmonic_arithmetic(blk, flow_axis)
        if method == "flow_based":
            return cls._flow_based(blk, flow_axis, dx, dy, dz)
        return cls._cardwell_parsons(blk, flow_axis)

    @classmethod
    def upscale_properties(
        cls,
        properties: Dict[str, np.ndarray],
        factors: Tuple[int, int, int] = (2, 2, 1),
        method: str = "cardwell_parsons",
        cell_size_m: Tuple[float, float, float] = (50.0, 50.0, 5.0),
    ) -> Dict:
        """
        Upscale 3D reservoir property arrays (Nz, Ny, Nx) using coarsening factors (fx, fy, fz).
        Preserves exact pore volume and bulk dimensions.
        """
        if method not in UPSCALE_METHODS:
            raise ValueError(f"Unsupported upscaling method: {method}")
        if "PORO" not in properties:
            raise ValueError("PORO array is required for upscaling")

        t_start = time.perf_counter()
        poro_fine = np.asarray(properties["PORO"], dtype=np.float64)
        nz, ny, nx = poro_fine.shape
        fx = max(1, min(int(factors[0]), nx))
        fy = max(1, min(int(factors[1]), ny))
        fz = max(1, min(int(factors[2]), nz))

        dx, dy, dz = float(cell_size_m[0]), float(cell_size_m[1]), float(cell_size_m[2])
        x_parts = partition_axis(nx, fx)
        y_parts = partition_axis(ny, fy)
        z_parts = partition_axis(nz, fz)

        cnx, cny, cnz = len(x_parts), len(y_parts), len(z_parts)
        dx_c = (nx * dx) / cnx
        dy_c = (ny * dy) / cny
        dz_c = (nz * dz) / cnz

        x_lens = np.array([x1 - x0 for x0, x1 in x_parts], dtype=np.float64)
        y_lens = np.array([y1 - y0 for y0, y1 in y_parts], dtype=np.float64)
        z_lens = np.array([z1 - z0 for z0, z1 in z_parts], dtype=np.float64)
        block_vol = np.einsum("k,j,i->kji", z_lens, y_lens, x_lens) * (dx * dy * dz)

        coarse_props: Dict[str, np.ndarray] = {}

        # 1. Volume-weighted arithmetic averaging for scalar additive properties
        for scalar_kw in ("PORO", "NTG"):
            if scalar_kw in properties:
                fine_arr = np.asarray(properties[scalar_kw], dtype=np.float64)
                out_arr = np.zeros((cnz, cny, cnx), dtype=np.float64)
                for kc, (k0, k1) in enumerate(z_parts):
                    for jc, (j0, j1) in enumerate(y_parts):
                        for ic, (i0, i1) in enumerate(x_parts):
                            out_arr[kc, jc, ic] = float(np.mean(fine_arr[k0:k1, j0:j1, i0:i1]))
                coarse_props[scalar_kw] = out_arr

        # 2. Directional permeability upscaling
        perm_axes = (("PERMX", 2), ("PERMY", 1), ("PERMZ", 0))
        for perm_kw, flow_axis in perm_axes:
            if perm_kw in properties:
                fine_arr = np.asarray(properties[perm_kw], dtype=np.float64)
                out_arr = np.zeros((cnz, cny, cnx), dtype=np.float64)
                for kc, (k0, k1) in enumerate(z_parts):
                    for jc, (j0, j1) in enumerate(y_parts):
                        for ic, (i0, i1) in enumerate(x_parts):
                            blk = fine_arr[k0:k1, j0:j1, i0:i1]
                            out_arr[kc, jc, ic] = cls._upscale_block_k(
                                blk, flow_axis=flow_axis, method=method, dx=dx, dy=dy, dz=dz
                            )
                coarse_props[perm_kw] = out_arr

        pv_fine = float(np.sum(poro_fine) * dx * dy * dz)
        pv_coarse = float(np.sum(coarse_props["PORO"] * block_vol))
        pv_rel_err_pct = abs(pv_coarse - pv_fine) / max(pv_fine, 1e-12) * 100.0

        prop_stats: Dict[str, Dict[str, float]] = {}
        for kw, fine_arr in properties.items():
            if kw in coarse_props:
                c_arr = coarse_props[kw]
                prop_stats[kw] = {
                    "fine_mean": round(float(np.mean(fine_arr)), 4),
                    "coarse_mean": round(float(np.mean(c_arr)), 4),
                    "fine_std": round(float(np.std(fine_arr)), 4),
                    "coarse_std": round(float(np.std(c_arr)), 4),
                }

        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        fine_total = nx * ny * nz
        coarse_total = cnx * cny * cnz

        return {
            "properties": coarse_props,
            "fine_dimens": (nx, ny, nz),
            "coarse_dimens": (cnx, cny, cnz),
            "factors_applied": (fx, fy, fz),
            "cell_size_m_coarse": (round(dx_c, 3), round(dy_c, 3), round(dz_c, 3)),
            "partitions": (z_parts, y_parts, x_parts),
            "metrics": {
                "fine_cells": fine_total,
                "coarse_cells": coarse_total,
                "reduction_ratio": round(fine_total / max(1, coarse_total), 2),
                "pv_fine_m3": round(pv_fine, 2),
                "pv_coarse_m3": round(pv_coarse, 2),
                "pv_rel_error_pct": round(pv_rel_err_pct, 6),
                "property_stats": prop_stats,
                "elapsed_ms": elapsed_ms,
            },
        }

    @staticmethod
    def remap_wells(
        wells: List[Dict],
        fine_dimens: Tuple[int, int, int],
        partitions: Tuple[List[Tuple[int, int]], List[Tuple[int, int]], List[Tuple[int, int]]],
    ) -> List[Dict]:
        """Map fine-grid 0-based well indices (i, j, k1..k2) onto upscaled coarse cells."""
        nx, ny, nz = int(fine_dimens[0]), int(fine_dimens[1]), int(fine_dimens[2])
        z_parts, y_parts, x_parts = partitions
        cnx, cny, cnz = len(x_parts), len(y_parts), len(z_parts)

        i_map = [0] * nx
        for ic, (x0, x1) in enumerate(x_parts):
            for idx in range(x0, x1):
                i_map[idx] = ic

        j_map = [0] * ny
        for jc, (y0, y1) in enumerate(y_parts):
            for idx in range(y0, y1):
                j_map[idx] = jc

        k_map = [0] * nz
        for kc, (z0, z1) in enumerate(z_parts):
            for idx in range(z0, z1):
                k_map[idx] = kc

        remapped: List[Dict] = []
        for w in wells:
            fi = max(0, min(nx - 1, int(w.get("i", 0))))
            fj = max(0, min(ny - 1, int(w.get("j", 0))))
            fk1 = max(0, min(nz - 1, int(w.get("k1", 0))))
            fk2 = max(0, min(nz - 1, int(w.get("k2", nz - 1))))

            ci = max(0, min(cnx - 1, i_map[fi]))
            cj = max(0, min(cny - 1, j_map[fj]))
            ck1 = max(0, min(cnz - 1, k_map[min(fk1, fk2)]))
            ck2 = max(0, min(cnz - 1, k_map[max(fk1, fk2)]))

            remapped.append(
                {
                    "name": str(w.get("name", "W1")),
                    "i": ci,
                    "j": cj,
                    "k1": min(ck1, ck2),
                    "k2": max(ck1, ck2),
                    "type": str(w.get("type", "PROD")),
                    "bhp": float(w.get("bhp", 150.0)),
                    "zero_based": True,
                }
            )
        return remapped
