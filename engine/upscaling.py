"""
Pure Python (NumPy + SciPy) Reservoir Upscaling Engine for SynthFlowGen.
Supports net-pore-volume-preserving porosity/NTG averaging and 6 permeability
upscaling methods including full diagonal-tensor local Flow-based Darcy solves.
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
MAX_FLOW_COARSE_CELLS = 4_000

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
    K_CEIL = 1e6

    @classmethod
    def _sanitize_perm(cls, arr: np.ndarray) -> np.ndarray:
        return np.clip(
            np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=cls.K_FLOOR, posinf=cls.K_CEIL, neginf=cls.K_FLOOR),
            cls.K_FLOOR,
            cls.K_CEIL,
        )

    @classmethod
    def _sanitize_scalar(cls, arr: np.ndarray) -> np.ndarray:
        return np.clip(
            np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        )

    @classmethod
    def _arith(cls, blk: np.ndarray) -> float:
        return float(np.mean(cls._sanitize_perm(blk)))

    @classmethod
    def _harm(cls, blk: np.ndarray) -> float:
        safe = cls._sanitize_perm(blk)
        return float(1.0 / np.mean(1.0 / safe))

    @classmethod
    def _geom(cls, blk: np.ndarray) -> float:
        safe = cls._sanitize_perm(blk)
        return float(np.exp(np.mean(np.log(safe))))

    @classmethod
    def _harmonic_arithmetic(cls, blk: np.ndarray, flow_axis: int) -> float:
        safe = cls._sanitize_perm(blk)
        harm_along = 1.0 / np.mean(1.0 / safe, axis=flow_axis)
        return float(np.mean(harm_along))

    @classmethod
    def _arithmetic_harmonic(cls, blk: np.ndarray, flow_axis: int) -> float:
        safe = cls._sanitize_perm(blk)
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
        kx_blk: np.ndarray,
        ky_blk: np.ndarray,
        kz_blk: np.ndarray,
        flow_axis: int,
        dx: float,
        dy: float,
        dz: float,
    ) -> float:
        """
        Solve steady-state single-phase Darcy flow div(K_diag * grad P) = 0 on a local block
        using true diagonal tensor components (Kx, Ky, Kz) along each cell face,
        with P=1 on inlet face, P=0 on outlet face, and no-flow lateral walls.
        """
        k_map = (cls._sanitize_perm(kz_blk), cls._sanitize_perm(ky_blk), cls._sanitize_perm(kx_blk))
        other_axes = [ax for ax in (0, 1, 2) if ax != flow_axis]

        arr_flow = np.moveaxis(k_map[flow_axis], flow_axis, 0)
        arr_p1 = np.moveaxis(k_map[other_axes[0]], flow_axis, 0)
        arr_p2 = np.moveaxis(k_map[other_axes[1]], flow_axis, 0)

        nf, np1, np2 = arr_flow.shape
        if nf == 1:
            return float(np.mean(arr_flow))
        if np1 == 1 and np2 == 1:
            return float(1.0 / np.mean(1.0 / arr_flow))
        if arr_flow.size > MAX_FLOW_BLOCK_CELLS:
            return cls._cardwell_parsons(k_map[flow_axis], flow_axis)

        sizes = (float(dz), float(dy), float(dx))
        d_flow = sizes[flow_axis]
        d_p1 = sizes[other_axes[0]]
        d_p2 = sizes[other_axes[1]]

        n_cells = arr_flow.size
        idx = np.arange(n_cells, dtype=np.int32).reshape((nf, np1, np2))

        in_idx = idx[0, :, :].ravel()
        out_idx = idx[-1, :, :].ravel()
        t_in = (2.0 * arr_flow[0, :, :].ravel()) * (d_p1 * d_p2) / d_flow
        t_out = (2.0 * arr_flow[-1, :, :].ravel()) * (d_p1 * d_p2) / d_flow

        rhs = np.zeros(n_cells, dtype=np.float64)
        rhs[in_idx] = t_in * 1.0

        def _harm_t(k_u: np.ndarray, k_v: np.ndarray, geom: float) -> np.ndarray:
            return (2.0 / (1.0 / k_u + 1.0 / k_v)) * geom

        if n_cells <= 27:
            mat = np.zeros((n_cells, n_cells), dtype=np.float64)
            diag = np.zeros(n_cells, dtype=np.float64)
            for item in (
                (idx[:-1, :, :], idx[1:, :, :], arr_flow, (d_p1 * d_p2) / d_flow) if nf > 1 else None,
                (idx[:, :-1, :], idx[:, 1:, :], arr_p1, (d_flow * d_p2) / d_p1) if np1 > 1 else None,
                (idx[:, :, :-1], idx[:, :, 1:], arr_p2, (d_flow * d_p1) / d_p2) if np2 > 1 else None,
            ):
                if item is None:
                    continue
                u, v, k_face, geom = item
                if k_face is arr_flow:
                    k_u, k_v = k_face[:-1, :, :], k_face[1:, :, :]
                elif k_face is arr_p1:
                    k_u, k_v = k_face[:, :-1, :], k_face[:, 1:, :]
                else:
                    k_u, k_v = k_face[:, :, :-1], k_face[:, :, 1:]
                t_f = _harm_t(k_u, k_v, geom).ravel()
                u_f, v_f = u.ravel(), v.ravel()
                mat[u_f, v_f] -= t_f
                mat[v_f, u_f] -= t_f
                np.add.at(diag, u_f, t_f)
                np.add.at(diag, v_f, t_f)
            np.add.at(diag, in_idx, t_in)
            np.add.at(diag, out_idx, t_out)
            mat[np.arange(n_cells), np.arange(n_cells)] = diag
            try:
                p = np.linalg.solve(mat, rhs)
            except np.linalg.LinAlgError:
                return cls._cardwell_parsons(k_map[flow_axis], flow_axis)
        else:
            rows: List[np.ndarray] = []
            cols: List[np.ndarray] = []
            vals: List[np.ndarray] = []
            diag = np.zeros(n_cells, dtype=np.float64)

            def _add_face_pairs(u: np.ndarray, v: np.ndarray, k_u: np.ndarray, k_v: np.ndarray, geom: float) -> None:
                t_f = _harm_t(k_u, k_v, geom).ravel()
                u_f = u.ravel()
                v_f = v.ravel()
                rows.append(u_f)
                cols.append(v_f)
                vals.append(-t_f)
                rows.append(v_f)
                cols.append(u_f)
                vals.append(-t_f)
                np.add.at(diag, u_f, t_f)
                np.add.at(diag, v_f, t_f)

            if nf > 1:
                _add_face_pairs(idx[:-1, :, :], idx[1:, :, :], arr_flow[:-1, :, :], arr_flow[1:, :, :], (d_p1 * d_p2) / d_flow)
            if np1 > 1:
                _add_face_pairs(idx[:, :-1, :], idx[:, 1:, :], arr_p1[:, :-1, :], arr_p1[:, 1:, :], (d_flow * d_p2) / d_p1)
            if np2 > 1:
                _add_face_pairs(idx[:, :, :-1], idx[:, :, 1:], arr_p2[:, :, :-1], arr_p2[:, :, 1:], (d_flow * d_p1) / d_p2)

            np.add.at(diag, in_idx, t_in)
            np.add.at(diag, out_idx, t_out)
            diag_idx = np.arange(n_cells, dtype=np.int32)
            rows.append(diag_idx)
            cols.append(diag_idx)
            vals.append(diag)

            mat_sp = sp.csc_matrix(
                (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                shape=(n_cells, n_cells),
            )
            p = spla.spsolve(mat_sp, rhs)

        if not np.isfinite(p).all():
            return cls._cardwell_parsons(k_map[flow_axis], flow_axis)

        q_in = float(np.sum(t_in * (1.0 - p[in_idx])))
        total_area = (np1 * d_p1) * (np2 * d_p2)
        total_len = nf * d_flow
        k_eff = (q_in * total_len) / max(total_area, 1e-12)

        k_low = cls._harm(arr_flow)
        k_high = cls._arith(arr_flow)
        if not np.isfinite(k_eff) or k_eff <= 0:
            return cls._cardwell_parsons(k_map[flow_axis], flow_axis)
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
        safe = cls._sanitize_perm(blk)
        if safe.size == 1:
            return float(safe.flat[0])
        if method == "arithmetic":
            return cls._arith(safe)
        if method == "harmonic":
            return cls._harm(safe)
        if method == "geometric":
            return cls._geom(safe)
        if method == "harmonic_arithmetic":
            return cls._harmonic_arithmetic(safe, flow_axis)
        if method == "flow_based":
            return cls._flow_based(safe, safe, safe, flow_axis, dx, dy, dz)
        return cls._cardwell_parsons(safe, flow_axis)

    @classmethod
    def _vectorized_analytical_perm(
        cls,
        fine_arr: np.ndarray,
        fx: int,
        fy: int,
        fz: int,
        flow_axis: int,
        method: str,
    ) -> np.ndarray:
        """Fast vectorized analytical reduction on uniform interior blocks + edge loop."""
        nz, ny, nx = fine_arr.shape
        x_parts = partition_axis(nx, fx)
        y_parts = partition_axis(ny, fy)
        z_parts = partition_axis(nz, fz)
        cnx, cny, cnz = len(x_parts), len(y_parts), len(z_parts)
        out = np.zeros((cnz, cny, cnx), dtype=np.float64)

        cnz_f = nz // fz
        cny_f = ny // fy
        cnx_f = nx // fx
        if cnz_f > 0 and cny_f > 0 and cnx_f > 0:
            sub = fine_arr[: cnz_f * fz, : cny_f * fy, : cnx_f * fx].reshape(
                cnz_f, fz, cny_f, fy, cnx_f, fx
            )
            axes_all = (1, 3, 5)
            if method == "arithmetic":
                out[:cnz_f, :cny_f, :cnx_f] = np.mean(sub, axis=axes_all)
            elif method == "harmonic":
                out[:cnz_f, :cny_f, :cnx_f] = 1.0 / np.mean(1.0 / sub, axis=axes_all)
            elif method == "geometric":
                out[:cnz_f, :cny_f, :cnx_f] = np.exp(np.mean(np.log(sub), axis=axes_all))
            elif method == "harmonic_arithmetic":
                f_ax_in_sub = 1 if flow_axis == 0 else (3 if flow_axis == 1 else 5)
                rem_axes = tuple(ax for ax in axes_all if ax != f_ax_in_sub)
                # Map rem_axes indices after squeezing f_ax_in_sub
                squeeze_rem = tuple(ax if ax < f_ax_in_sub else ax - 1 for ax in rem_axes)
                harm_1d = 1.0 / np.mean(1.0 / sub, axis=f_ax_in_sub)
                out[:cnz_f, :cny_f, :cnx_f] = np.mean(harm_1d, axis=squeeze_rem)
            else:  # cardwell_parsons
                f_ax_in_sub = 1 if flow_axis == 0 else (3 if flow_axis == 1 else 5)
                rem_axes = tuple(ax for ax in axes_all if ax != f_ax_in_sub)
                squeeze_rem = tuple(ax if ax < f_ax_in_sub else ax - 1 for ax in rem_axes)
                harm_1d = 1.0 / np.mean(1.0 / sub, axis=f_ax_in_sub)
                k_ha = np.mean(harm_1d, axis=squeeze_rem)
                arith_2d = np.mean(sub, axis=rem_axes)
                # Remaining flow axis after reducing rem_axes: always axis 1 (between coarse dims 0,1,2)
                #Wait: after reducing (3,5) -> remaining dims (cnz_f, fz, cny_f, cnx_f) -> axis 1;
                # after reducing (1,5) -> remaining dims (cnz_f, cny_f, fy, cnx_f) -> axis 2;
                # after reducing (1,3) -> remaining dims (cnz_f, cny_f, cnx_f, fx) -> axis 3!
                post_f_ax = flow_axis + 1
                k_ah = 1.0 / np.mean(1.0 / arith_2d, axis=post_f_ax)
                out[:cnz_f, :cny_f, :cnx_f] = np.sqrt(np.maximum(k_ha, cls.K_FLOOR) * np.maximum(k_ah, cls.K_FLOOR))

        # Handle non-divisible edge slices (if any)
        has_edge_z = cnz > cnz_f
        has_edge_y = cny > cny_f
        has_edge_x = cnx > cnx_f
        if has_edge_z or has_edge_y or has_edge_x:
            for kc, (k0, k1) in enumerate(z_parts):
                for jc, (j0, j1) in enumerate(y_parts):
                    for ic, (i0, i1) in enumerate(x_parts):
                        if kc < cnz_f and jc < cny_f and ic < cnx_f:
                            continue
                        out[kc, jc, ic] = cls._upscale_block_k(
                            fine_arr[k0:k1, j0:j1, i0:i1],
                            flow_axis=flow_axis,
                            method=method,
                            dx=1.0,
                            dy=1.0,
                            dz=1.0,
                        )
        return out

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
        Preserves exact net pore volume and bulk dimensions.
        """
        if method not in UPSCALE_METHODS:
            raise ValueError(f"Unsupported upscaling method: {method}")
        if "PORO" not in properties:
            raise ValueError("PORO array is required for upscaling")

        dx, dy, dz = float(cell_size_m[0]), float(cell_size_m[1]), float(cell_size_m[2])
        if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz) and dx > 0 and dy > 0 and dz > 0):
            raise ValueError("Размеры ячеек dx, dy, dz должны быть конечными положительными числами.")

        t_start = time.perf_counter()
        poro_fine = cls._sanitize_scalar(properties["PORO"])
        nz, ny, nx = poro_fine.shape
        fx = max(1, min(int(factors[0]), nx))
        fy = max(1, min(int(factors[1]), ny))
        fz = max(1, min(int(factors[2]), nz))

        x_parts = partition_axis(nx, fx)
        y_parts = partition_axis(ny, fy)
        z_parts = partition_axis(nz, fz)

        cnx, cny, cnz = len(x_parts), len(y_parts), len(z_parts)
        coarse_total = cnx * cny * cnz
        if method == "flow_based" and coarse_total > MAX_FLOW_COARSE_CELLS:
            raise ValueError(
                f"Для гидродинамического апскейлинга (Flow-based) число укрупнённых ячеек "
                f"({coarse_total:,}) не должно превышать {MAX_FLOW_COARSE_CELLS:,}. "
                "Увеличьте коэффициенты укрупнения или выберите метод Кардвелла–Парсонса."
            )

        dx_c = (nx * dx) / cnx
        dy_c = (ny * dy) / cny
        dz_c = (nz * dz) / cnz

        x_lens = np.array([x1 - x0 for x0, x1 in x_parts], dtype=np.float64)
        y_lens = np.array([y1 - y0 for y0, y1 in y_parts], dtype=np.float64)
        z_lens = np.array([z1 - z0 for z0, z1 in z_parts], dtype=np.float64)
        block_vol = np.einsum("k,j,i->kji", z_lens, y_lens, x_lens) * (dx * dy * dz)

        dxv_coarse = [round(float(w * dx), 4) for w in x_lens]
        dyv_coarse = [round(float(w * dy), 4) for w in y_lens]
        dzv_coarse = [round(float(w * dz), 4) for w in z_lens]

        sanitized_props: Dict[str, np.ndarray] = {"PORO": poro_fine}
        ntg_fine = cls._sanitize_scalar(properties["NTG"]) if "NTG" in properties else None
        if ntg_fine is not None:
            sanitized_props["NTG"] = ntg_fine
        for perm_kw in ("PERMX", "PERMY", "PERMZ"):
            if perm_kw in properties:
                sanitized_props[perm_kw] = cls._sanitize_perm(properties[perm_kw])

        coarse_props: Dict[str, np.ndarray] = {}

        cnz_f, cny_f, cnx_f = nz // fz, ny // fy, nx // fx

        # 1. Exact volume-weighted NTG and NTG-weighted PORO (conserves net pore volume V*NTG*PORO)
        if ntg_fine is not None:
            ntg_c = np.zeros((cnz, cny, cnx), dtype=np.float64)
            poro_c = np.zeros((cnz, cny, cnx), dtype=np.float64)
            if cnz_f > 0 and cny_f > 0 and cnx_f > 0:
                n_sub = ntg_fine[: cnz_f * fz, : cny_f * fy, : cnx_f * fx].reshape(
                    cnz_f, fz, cny_f, fy, cnx_f, fx
                )
                p_sub = poro_fine[: cnz_f * fz, : cny_f * fy, : cnx_f * fx].reshape(
                    cnz_f, fz, cny_f, fy, cnx_f, fx
                )
                ntg_c[:cnz_f, :cny_f, :cnx_f] = np.mean(n_sub, axis=(1, 3, 5))
                n_sum = np.sum(n_sub, axis=(1, 3, 5))
                np_sum = np.sum(n_sub * p_sub, axis=(1, 3, 5))
                p_mean = np.mean(p_sub, axis=(1, 3, 5))
                poro_c[:cnz_f, :cny_f, :cnx_f] = np.where(n_sum > 1e-12, np_sum / np.maximum(n_sum, 1e-12), p_mean)
            for kc, (k0, k1) in enumerate(z_parts):
                for jc, (j0, j1) in enumerate(y_parts):
                    for ic, (i0, i1) in enumerate(x_parts):
                        if kc < cnz_f and jc < cny_f and ic < cnx_f:
                            continue
                        n_b = ntg_fine[k0:k1, j0:j1, i0:i1]
                        p_b = poro_fine[k0:k1, j0:j1, i0:i1]
                        ntg_c[kc, jc, ic] = float(np.mean(n_b))
                        n_s = float(np.sum(n_b))
                        poro_c[kc, jc, ic] = float(np.sum(n_b * p_b) / n_s) if n_s > 1e-12 else float(np.mean(p_b))
            coarse_props["NTG"] = ntg_c
            coarse_props["PORO"] = poro_c
        else:
            poro_c = np.zeros((cnz, cny, cnx), dtype=np.float64)
            if cnz_f > 0 and cny_f > 0 and cnx_f > 0:
                p_sub = poro_fine[: cnz_f * fz, : cny_f * fy, : cnx_f * fx].reshape(
                    cnz_f, fz, cny_f, fy, cnx_f, fx
                )
                poro_c[:cnz_f, :cny_f, :cnx_f] = np.mean(p_sub, axis=(1, 3, 5))
            for kc, (k0, k1) in enumerate(z_parts):
                for jc, (j0, j1) in enumerate(y_parts):
                    for ic, (i0, i1) in enumerate(x_parts):
                        if kc < cnz_f and jc < cny_f and ic < cnx_f:
                            continue
                        poro_c[kc, jc, ic] = float(np.mean(poro_fine[k0:k1, j0:j1, i0:i1]))
            coarse_props["PORO"] = poro_c

        # 2. Directional permeability upscaling
        perm_axes = (("PERMX", 2), ("PERMY", 1), ("PERMZ", 0))
        if method == "flow_based":
            kx_full = sanitized_props.get("PERMX")
            ky_full = sanitized_props.get("PERMY", kx_full)
            kz_full = sanitized_props.get("PERMZ", kx_full)
            for perm_kw, flow_axis in perm_axes:
                if perm_kw not in sanitized_props:
                    continue
                out_arr = np.zeros((cnz, cny, cnx), dtype=np.float64)
                for kc, (k0, k1) in enumerate(z_parts):
                    for jc, (j0, j1) in enumerate(y_parts):
                        for ic, (i0, i1) in enumerate(x_parts):
                            kx_b = kx_full[k0:k1, j0:j1, i0:i1]
                            ky_b = ky_full[k0:k1, j0:j1, i0:i1]
                            kz_b = kz_full[k0:k1, j0:j1, i0:i1]
                            out_arr[kc, jc, ic] = cls._flow_based(kx_b, ky_b, kz_b, flow_axis, dx, dy, dz)
                coarse_props[perm_kw] = out_arr
        else:
            for perm_kw, flow_axis in perm_axes:
                if perm_kw in sanitized_props:
                    coarse_props[perm_kw] = cls._vectorized_analytical_perm(
                        sanitized_props[perm_kw], fx, fy, fz, flow_axis, method
                    )

        if ntg_fine is not None:
            pv_fine = float(np.sum(poro_fine * ntg_fine) * dx * dy * dz)
            pv_coarse = float(np.sum(coarse_props["PORO"] * coarse_props["NTG"] * block_vol))
        else:
            pv_fine = float(np.sum(poro_fine) * dx * dy * dz)
            pv_coarse = float(np.sum(coarse_props["PORO"] * block_vol))
        pv_rel_err_pct = abs(pv_coarse - pv_fine) / max(pv_fine, 1e-12) * 100.0

        total_vol = float(np.sum(block_vol))
        prop_stats: Dict[str, Dict[str, float]] = {}
        for kw, fine_arr in sanitized_props.items():
            if kw in coarse_props:
                c_arr = coarse_props[kw]
                c_wmean = float(np.sum(c_arr * block_vol) / max(total_vol, 1e-12))
                c_wvar = float(np.sum(((c_arr - c_wmean) ** 2) * block_vol) / max(total_vol, 1e-12))
                prop_stats[kw] = {
                    "fine_mean": round(float(np.mean(fine_arr)), 4),
                    "coarse_mean": round(c_wmean, 4),
                    "fine_std": round(float(np.std(fine_arr)), 4),
                    "coarse_std": round(float(math.sqrt(max(0.0, c_wvar))), 4),
                }

        elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        fine_total = nx * ny * nz

        return {
            "properties": coarse_props,
            "fine_dimens": (nx, ny, nz),
            "coarse_dimens": (cnx, cny, cnz),
            "factors_applied": (fx, fy, fz),
            "cell_size_m_coarse": (round(dx_c, 3), round(dy_c, 3), round(dz_c, 3)),
            "dxv_coarse": dxv_coarse,
            "dyv_coarse": dyv_coarse,
            "dzv_coarse": dzv_coarse,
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
        """
        Map fine-grid well indices (0- or 1-based) onto upscaled coarse cells,
        avoiding opposite-type (INJ vs PROD) well collisions when coarse space allows.
        """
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

        occupied: Dict[Tuple[int, int], set] = {}
        remapped: List[Dict] = []
        for w in wells:
            off = 0 if w.get("zero_based", True) else 1
            fi = max(0, min(nx - 1, int(w.get("i", off)) - off))
            fj = max(0, min(ny - 1, int(w.get("j", off)) - off))
            fk1 = max(0, min(nz - 1, int(w.get("k1", off)) - off))
            fk2 = max(0, min(nz - 1, int(w.get("k2", nz - 1 + off)) - off))

            ci = max(0, min(cnx - 1, i_map[fi]))
            cj = max(0, min(cny - 1, j_map[fj]))
            ck1 = max(0, min(cnz - 1, k_map[min(fk1, fk2)]))
            ck2 = max(0, min(cnz - 1, k_map[max(fk1, fk2)]))
            wtype = str(w.get("type", "PROD")).upper()

            if (cnx * cny > 1) and ((ci, cj) in occupied) and (wtype not in occupied[(ci, cj)] or len(occupied) < cnx * cny):
                # Relocate colliding well (priority on separating opposite types or stacked wells)
                best_coord = None
                for radius in range(1, max(cnx, cny) + 1):
                    for di in range(-radius, radius + 1):
                        for dj in range(-radius, radius + 1):
                            if max(abs(di), abs(dj)) != radius:
                                continue
                            ni, nj = ci + di, cj + dj
                            if 0 <= ni < cnx and 0 <= nj < cny and (ni, nj) not in occupied:
                                best_coord = (ni, nj)
                                break
                        if best_coord is not None:
                            break
                    if best_coord is not None:
                        break
                if best_coord is not None:
                    ci, cj = best_coord

            occupied.setdefault((ci, cj), set()).add(wtype)
            entry = {
                "name": str(w.get("name", "W1")),
                "i": ci,
                "j": cj,
                "k1": min(ck1, ck2),
                "k2": max(ck1, ck2),
                "type": wtype,
                "bhp": float(w.get("bhp", 150.0)),
                "zero_based": True,
            }
            if "target_rate" in w and w["target_rate"] is not None:
                entry["target_rate"] = float(w["target_rate"])
            remapped.append(entry)
        return remapped
