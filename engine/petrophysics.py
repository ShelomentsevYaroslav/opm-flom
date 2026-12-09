"""
Petrophysical Co-Simulation Module.
Ensures physically consistent relationships between Porosity (PORO),
Permeability (PERMX, PERMY, PERMZ), and Net-to-Gross (NTG).
"""

from typing import Dict, Optional, Tuple
import numpy as np


class PetrophysicsEngine:
    """
    Calibrates and co-simulates reservoir petrophysical properties
    preserving functional K(phi) trends (log10, power, exp),
    cross-correlation coefficients, and directional anisotropy (Kx, Ky, Kz).
    """

    PERM_LAWS = ("log10", "power", "exp")
    PERM_LAW_DEFAULTS: Dict[str, Dict[str, float]] = {
        "log10": {"a": 6.0, "b": 0.8},
        "power": {"a": 15000.0, "b": 3.0},
        "exp": {"a": 1.5, "b": 20.0},
    }

    @classmethod
    def resolve_perm_params(
        cls,
        perm_law: str = "log10",
        perm_a: Optional[float] = None,
        perm_b: Optional[float] = None,
        calibration: Optional[Dict[str, float]] = None,
    ) -> Tuple[float, float]:
        law = str(perm_law or "log10").strip().lower()
        if law not in cls.PERM_LAWS:
            raise ValueError(f"Unsupported permeability law: {perm_law}")
        defaults = cls.PERM_LAW_DEFAULTS[law]
        if law == "log10" and perm_a is None and perm_b is None and calibration is not None:
            return float(calibration.get("slope", defaults["a"])), float(calibration.get("intercept", defaults["b"]))
        a = float(defaults["a"]) if perm_a is None else float(perm_a)
        b = float(defaults["b"]) if perm_b is None else float(perm_b)
        return a, b

    @classmethod
    def evaluate_perm_curve(
        cls,
        poro: np.ndarray,
        perm_law: str = "log10",
        perm_a: Optional[float] = None,
        perm_b: Optional[float] = None,
        min_perm: float = 0.01,
        max_perm: float = 10000.0,
    ) -> np.ndarray:
        """Evaluate deterministic K(phi) curve safely without NaN/Inf overflow."""
        law = str(perm_law or "log10").strip().lower()
        if law not in cls.PERM_LAWS:
            raise ValueError(f"Unsupported permeability law: {perm_law}")
        a, b = cls.resolve_perm_params(law, perm_a, perm_b)
        phi = np.clip(np.asarray(poro, dtype=np.float64), 0.01, 0.60)
        if law == "log10":
            k_det = 10.0 ** np.clip(a * phi + b, -4.0, 6.0)
        elif law == "power":
            k_det = max(a, 1e-6) * (phi ** float(np.clip(b, 0.1, 10.0)))
        else:
            k_det = max(a, 1e-6) * np.exp(np.clip(b * phi, -12.0, 14.0))
        return np.clip(k_det, min_perm, max_perm)

    @classmethod
    def calibrate_from_model(cls, properties: Dict[str, np.ndarray]) -> Dict[str, float]:
        """
        Extracts empirical petrophysical relationships from a baseline reservoir model:
        log10(Kx) = slope * PORO + intercept + residual_std
        anisotropy_y = mean(PERMY / PERMX)
        anisotropy_z = mean(PERMZ / PERMX)
        """
        poro = properties.get("PORO")
        permx = properties.get("PERMX")
        permy = properties.get("PERMY")
        permz = properties.get("PERMZ")
        ntg = properties.get("NTG")

        calib = {
            "slope": 5.0,
            "intercept": 1.0,
            "residual_std": 0.15,
            "anisotropy_y": 0.8,
            "anisotropy_z": 0.2,
            "ntg_mean": 0.85,
            "ntg_poro_corr": 0.6
        }

        if poro is not None and permx is not None:
            p_flat = poro.flatten()
            k_flat = np.maximum(permx.flatten(), 1e-3)
            log_k = np.log10(k_flat)

            # Linear regression: log10(K) ~ slope * P + intercept
            if np.std(p_flat) > 1e-5:
                cov = np.cov(p_flat, log_k)
                slope = cov[0, 1] / cov[0, 0]
                p_std = float(np.std(p_flat))
                k_std = float(np.std(log_k))
                emp_r = float(cov[0, 1] / (p_std * k_std)) if (p_std > 1e-9 and k_std > 1e-9) else 0.0
                if (not np.isfinite(slope)) or slope <= 0.5 or emp_r < 0.1:
                    slope = 5.0
                else:
                    slope = float(np.clip(slope, 1.5, 15.0))
                intercept = float(np.mean(log_k) - slope * np.mean(p_flat))
                pred = slope * p_flat + intercept
                residual_std = float(np.std(log_k - pred))

                calib["slope"] = float(slope)
                calib["intercept"] = float(intercept)
                calib["residual_std"] = max(0.05, residual_std)
            else:
                # Center regression on uniform baseline PORO/PERMX so mean PERMX matches uploaded deck
                calib["intercept"] = float(np.mean(log_k) - calib["slope"] * np.mean(p_flat))

            if permy is not None:
                calib["anisotropy_y"] = float(np.clip(np.mean(permy / np.maximum(permx, 1e-3)), 0.1, 2.0))
            if permz is not None:
                calib["anisotropy_z"] = float(np.clip(np.mean(permz / np.maximum(permx, 1e-3)), 0.001, 1.0))
            if ntg is not None:
                calib["ntg_mean"] = float(np.mean(ntg))

        return calib

    @classmethod
    def cosimulate_properties(
        cls,
        synthetic_poro: np.ndarray,
        calibration: Optional[Dict[str, float]] = None,
        corr_factor: float = 0.90,       # correlation coefficient (0.5 to 0.99)
        aniso_z: Optional[float] = None, # custom vertical anisotropy ratio Kz/Kh
        min_perm: float = 0.01,
        max_perm: float = 10000.0,
        seed: Optional[int] = None,
        perm_law: str = "log10",
        perm_a: Optional[float] = None,
        perm_b: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Co-simulates PERMX, PERMY, PERMZ, and NTG conditioned on synthetic PORO.
        """
        rng = np.random.default_rng(seed)

        calib = calibration or {
            "slope": 6.0,
            "intercept": 0.8,
            "residual_std": 0.2,
            "anisotropy_y": 0.7,
            "anisotropy_z": 0.2,
            "ntg_mean": 0.85
        }

        law = str(perm_law or "log10").strip().lower()
        aniso_y = calib.get("anisotropy_y", 0.7)
        ratio_z = aniso_z if aniso_z is not None else calib.get("anisotropy_z", 0.2)

        # 1. Generate correlated log10(PERMX)
        shape = synthetic_poro.shape
        if law == "log10" and perm_a is None and perm_b is None:
            slope = calib.get("slope", 6.0)
            intercept = calib.get("intercept", 0.8)
            mean_log_k = slope * synthetic_poro + intercept
        else:
            det_k = cls.evaluate_perm_curve(
                synthetic_poro,
                perm_law=law,
                perm_a=perm_a,
                perm_b=perm_b,
                min_perm=min_perm,
                max_perm=max_perm,
            )
            mean_log_k = np.log10(np.maximum(det_k, 1e-6))

        # Match the exact requested Pearson correlation R between PORO and log10(PERMX):
        # R = signal_std / sqrt(signal_std^2 + scatter_std^2)
        signal_std = max(1e-4, float(np.std(mean_log_k)))
        r_clamped = float(np.clip(corr_factor, 0.10, 0.999))
        scatter_std = signal_std * np.sqrt(1.0 - r_clamped ** 2) / r_clamped
        noise_k = rng.normal(0.0, scatter_std, size=shape)

        log_kx = mean_log_k + noise_k
        permx = 10.0 ** log_kx
        permx = np.clip(permx, min_perm, max_perm)

        # 2. Horizontal permeability PERMY (with mild random variance)
        noise_y = rng.normal(0.0, 0.05, size=shape)
        permy = permx * aniso_y * np.exp(noise_y)
        permy = np.clip(permy, min_perm, max_perm)

        # 3. Vertical permeability PERMZ (Kz/Kh anisotropy with geological layering)
        noise_z = rng.normal(0.0, 0.08, size=shape)
        permz = permx * ratio_z * np.exp(noise_z)
        permz = np.clip(permz, min_perm * 0.1, max_perm)

        # 4. Net-to-Gross (NTG)
        # NTG is higher for higher porosity, bounded in [0.05, 1.0]
        poro_norm = (synthetic_poro - synthetic_poro.min()) / (synthetic_poro.max() - synthetic_poro.min() + 1e-6)
        ntg = np.clip(0.3 + 0.65 * poro_norm + rng.normal(0.0, 0.03, size=shape), 0.05, 1.0)

        return {
            "PORO": synthetic_poro,
            "PERMX": permx,
            "PERMY": permy,
            "PERMZ": permz,
            "NTG": ntg
        }
