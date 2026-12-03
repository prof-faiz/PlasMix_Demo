"""Read + interpolate precomputed thermodynamic-property CSVs.

The precompute step (see ``precompute_thermo.py``) writes one CSV pair
per (species, pressure) into::

    cache/thermo/<Species>/P<pressure_Pa>Pa/
        Calculated_Number_Densities_<Sym>.csv
        Calculated_Enthalpy_Cp_<Sym>.csv

At runtime the GUI calls :func:`try_fill_outputs` before spawning the
subprocess.  On a cache hit we synthesise the same two CSVs for the
requested (Tmin, Tmax, Npts, P) by

  * finding the two cached pressure slices bracketing P (log-P);
  * interpolating each column linearly in T on the requested grid;
  * blending the two P slices with a log-P weight.

Endpoints outside the cached P range are extrapolated by clamping to
the nearest edge (safer than log-linear extrapolation for exotic P).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from species import SpeciesSpec


CACHE_ROOT = Path(__file__).resolve().parent / "cache" / "thermo"

_PRESSURE_DIR_RE = re.compile(r"^P(\d+)Pa$")

DEFAULT_IPD_MODEL = "Stewart-Pyatt"
CACHE_TMAX_K = 100_000.0


def _reaches_cache_temperature(csv_path: Path) -> bool:
    """Reject interrupted/legacy tables that stop before the cache grid end."""
    try:
        df = pd.read_csv(csv_path, usecols=["T_K"])
        return not df.empty and float(df["T_K"].iloc[-1]) >= CACHE_TMAX_K
    except (OSError, ValueError, KeyError, pd.errors.ParserError):
        return False


def cache_dir_for(spec: SpeciesSpec, root: Path = CACHE_ROOT,
                  ipd_model: str = DEFAULT_IPD_MODEL) -> Path:
    """Preferred cache dir for (species, model).

    Falls back to the legacy layout ``<root>/<species>/`` when the model
    is Stewart-Pyatt and no per-model subdir exists yet, so old caches
    remain usable without a migration step.
    """
    per_model = root / spec.folder / ipd_model
    if per_model.is_dir():
        return per_model
    legacy = root / spec.folder
    if (ipd_model == DEFAULT_IPD_MODEL
            and legacy.is_dir()
            and not per_model.exists()):
        return legacy
    return per_model


def available_pressures(spec: SpeciesSpec,
                        root: Path = CACHE_ROOT,
                        ipd_model: str = DEFAULT_IPD_MODEL) -> List[float]:
    """Sorted list of pressures (Pa) with a complete cache slice."""
    base = cache_dir_for(spec, root, ipd_model)
    if not base.is_dir():
        return []
    out: List[float] = []
    for child in base.iterdir():
        if not child.is_dir():
            continue
        m = _PRESSURE_DIR_RE.match(child.name)
        if not m:
            continue
        nd_path = child / spec.nd_csv
        hcp_path = child / spec.hcp_csv
        if not nd_path.exists():
            continue
        if not hcp_path.exists():
            continue
        if (not _reaches_cache_temperature(nd_path)
                or not _reaches_cache_temperature(hcp_path)):
            continue
        out.append(float(m.group(1)))
    out.sort()
    return out


def _bracket(sorted_vals: List[float],
             x: float) -> Tuple[float, float, float]:
    """Return (lo, hi, w_hi) where the interpolated value is
    ``(1-w_hi)*f(lo) + w_hi*f(hi)`` in log-P.  Clamps to edges."""
    if x <= sorted_vals[0]:
        return sorted_vals[0], sorted_vals[0], 0.0
    if x >= sorted_vals[-1]:
        return sorted_vals[-1], sorted_vals[-1], 0.0
    for i in range(len(sorted_vals) - 1):
        lo = sorted_vals[i]
        hi = sorted_vals[i + 1]
        if lo <= x <= hi:
            w = (np.log10(x) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
            return lo, hi, float(w)
    return sorted_vals[-1], sorted_vals[-1], 0.0


def _interp_slice(csv_path: Path, t_grid: np.ndarray) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    t_col = df["T_K"].to_numpy(dtype=float)
    order = np.argsort(t_col)
    t_col = t_col[order]
    cols = {"T_K": t_grid}
    for name in df.columns:
        if name == "T_K":
            continue
        y = df[name].to_numpy(dtype=float)[order]
        cols[name] = np.interp(t_grid, t_col, y,
                               left=y[0], right=y[-1])
    return pd.DataFrame(cols)


def _blend(df_lo: pd.DataFrame, df_hi: pd.DataFrame,
           w_hi: float) -> pd.DataFrame:
    if w_hi <= 0.0:
        return df_lo
    out = {"T_K": df_lo["T_K"].to_numpy()}
    for name in df_lo.columns:
        if name == "T_K":
            continue
        y_lo = df_lo[name].to_numpy(dtype=float)
        y_hi = df_hi[name].to_numpy(dtype=float)
        out[name] = (1.0 - w_hi) * y_lo + w_hi * y_hi
    return pd.DataFrame(out)


def _load_and_blend(spec: SpeciesSpec, csv_name: str,
                    p_lo: float, p_hi: float, w_hi: float,
                    t_grid: np.ndarray,
                    root: Path,
                    ipd_model: str = DEFAULT_IPD_MODEL) -> pd.DataFrame:
    base = cache_dir_for(spec, root, ipd_model)
    lo_dir = base / f"P{int(round(p_lo))}Pa"
    df_lo = _interp_slice(lo_dir / csv_name, t_grid)
    if w_hi <= 0.0 or p_hi == p_lo:
        return df_lo
    hi_dir = base / f"P{int(round(p_hi))}Pa"
    df_hi = _interp_slice(hi_dir / csv_name, t_grid)
    return _blend(df_lo, df_hi, w_hi)


def try_fill_outputs(spec: SpeciesSpec,
                     tmin: float, tmax: float, npts: int,
                     pressure_pa: float,
                     out_dir: Path,
                     root: Path = CACHE_ROOT,
                     ipd_model: str = DEFAULT_IPD_MODEL,
                     ) -> Tuple[bool, Optional[str]]:
    """Try to populate ``out_dir`` from the precomputed cache.

    Returns ``(True, note)`` on success (``note`` describes what was done)
    or ``(False, reason)`` if the cache cannot serve this request.
    """
    if not ipd_model:
        ipd_model = DEFAULT_IPD_MODEL
    if tmax <= tmin or npts < 2:
        return False, "invalid T range"
    pressures = available_pressures(spec, root, ipd_model)
    if not pressures:
        return False, f"no cached pressures for IPD='{ipd_model}'"

    t_grid = np.linspace(float(tmin), float(tmax), int(npts))
    if t_grid[0] < 500.0 or t_grid[-1] > 100_000.0:
        return False, ("T out of cached grid "
                       f"[{500}, {100000}] K")

    p_lo, p_hi, w_hi = _bracket(pressures, float(pressure_pa))
    clamped = (float(pressure_pa) < pressures[0]
               or float(pressure_pa) > pressures[-1])

    out_dir.mkdir(parents=True, exist_ok=True)
    df_nd = _load_and_blend(spec, spec.nd_csv, p_lo, p_hi, w_hi,
                            t_grid, root, ipd_model)
    df_h  = _load_and_blend(spec, spec.hcp_csv, p_lo, p_hi, w_hi,
                            t_grid, root, ipd_model)
    df_nd.to_csv(out_dir / spec.nd_csv, index=False)
    df_h.to_csv(out_dir / spec.hcp_csv, index=False)

    if p_lo == p_hi and clamped:
        note = (f"clamped to nearest cached slice P={p_lo:.4g} Pa "
                f"(request {pressure_pa:.4g} Pa outside cache range)")
    elif p_lo == p_hi:
        note = f"exact hit at P={p_lo:.4g} Pa"
    else:
        note = (f"log-P blend between {p_lo:.4g} and {p_hi:.4g} Pa "
                f"(w_hi={w_hi:.3f})")
    return True, note
