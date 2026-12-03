"""PlasMix - Argon transport-property orchestrator (in-process).

The Chapman-Enskog / screened-Coulomb machinery for argon lives under

    Plasma Bulk\\Transport Properties\\Archive\\Integration
        Viscosity\\viscosity.py
        Thermal Conductivity\\thermal_conductivity.py
        Electrical Conductivity\\electrical_conductivity.py

Those modules were written as standalone scripts (interactive plots,
hard-coded reference paths, PNG side-effects). This module imports them
cleanly and calls only their *pure-Python compute helpers* to build
mu(T), kappa(T) and sigma(T) tables without touching the file system.

Design notes
------------
* Matplotlib is switched to the non-interactive Agg backend before
  importing viscosity.py so any residual plt.show() call becomes a
  no-op.
* Stdout is captured via a context-manager and streamed to the GUI log.
* Each temperature loop is wrapped so a single failure does not abort
  the whole sweep - the offending point becomes NaN and the run
  continues.
"""
from __future__ import annotations

import contextlib
import importlib
import io
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

# Force a non-interactive backend before the transport modules are
# imported, so that their internal plt.show()/plt.savefig() calls do not
# steal the GUI focus or create pop-up windows.
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib  # noqa: E402
matplotlib.use("Agg", force=True)

INTEGRATION_ROOT = Path(
    r"C:\Users\khanm\OneDrive - K1-MET GmbH\My Files\My Files\My Codes"
    r"\Plasma Bulk\Transport Properties\Archive\Integration"
)


# ------------------------------------------------------------------- state
_LOADED: Dict[str, object] = {}
_IMPORT_LOCK = threading.Lock()


def _ensure_imports(archive_root: Optional[Path] = None,
                    on_line: Optional[Callable[[str], None]] = None
                    ) -> Tuple[object, object, object]:
    """Import viscosity, thermal_conductivity, electrical_conductivity once.

    The three modules must sit under Integration/{Viscosity, Thermal
    Conductivity, Electrical Conductivity}. Import order matters:
    viscosity first, because the other two do `import viscosity as V`.
    """
    with _IMPORT_LOCK:
        if "V" in _LOADED:
            return _LOADED["V"], _LOADED["TC"], _LOADED["EC"]

        root = archive_root or INTEGRATION_ROOT
        visc_dir = root / "Viscosity"
        tc_dir   = root / "Thermal Conductivity"
        ec_dir   = root / "Electrical Conductivity"
        for p in (visc_dir, tc_dir, ec_dir):
            if not p.is_dir():
                raise FileNotFoundError(f"Integration folder missing: {p}")
            s = str(p)
            if s not in sys.path:
                sys.path.insert(0, s)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            V  = importlib.import_module("viscosity")
            TC = importlib.import_module("thermal_conductivity")
            EC = importlib.import_module("electrical_conductivity")
        if on_line and buf.getvalue().strip():
            for line in buf.getvalue().splitlines():
                on_line("  [import] " + line)

        _LOADED["V"]  = V
        _LOADED["TC"] = TC
        _LOADED["EC"] = EC
        return V, TC, EC


# ------------------------------------------------------------ result types
@dataclass
class TransportResult:
    T: np.ndarray                       # temperature grid [K]
    values: Dict[str, np.ndarray]       # branch label -> array (Pa*s / W/mK / S/m)
    unit: str                           # SI unit string
    reference: Optional[Tuple[np.ndarray, np.ndarray, str]] = None
    # branch style hints: color, linestyle, marker
    style_hints: Dict[str, Dict[str, str]] = None  # type: ignore[assignment]


# ------------------------------------------------------- reference loading
_LOCAL_AR_MISC = Path(__file__).resolve().parent / "backend" / "Argon" / "misc"
_REF_CANDIDATES = [
    _LOCAL_AR_MISC / "Prop_Ar_100kPA.csv",
    Path(r"C:\Users\khanm\OneDrive - K1-MET GmbH\My Files\My Files\My Codes"
         r"\Plasma Bulk\Plasma Density\Data\CSV Files\Prop_Ar_100kPA.csv"),
    Path(r"C:\Users\khanm\OneDrive - K1-MET GmbH\My Files\My Files\My Codes"
         r"\Plasma Bulk\Plasma Density\Data\CSV Files\Prop_Ar_100kPA1.csv"),
    Path(r"C:\Users\khanm\OneDrive - K1-MET GmbH\My Files\My Files\My Codes"
         r"\Plasma Bulk\Plasma Density\Data\Thermodynamic Properties"
         r"\Prop_Ar_100kPa1.csv"),
    Path(r"C:\Users\khanm\OneDrive - K1-MET GmbH\My Files\My Files\My Codes"
         r"\Plasma Bulk\Transport Properties\Archive\Argon\misc"
         r"\Prop_Ar_100kPA.csv"),
]


def _load_reference(column: str) -> Optional[Tuple[np.ndarray, np.ndarray, str]]:
    import pandas as pd
    for p in _REF_CANDIDATES:
        if not p.exists():
            continue
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        if column not in df.columns or "T(K)" not in df.columns:
            continue
        T = df["T(K)"].to_numpy(float)
        y = df[column].to_numpy(float)
        return T, y, "Murphy 2016"
    return None


# ================================================================ compute
def _cancelled(stop_event: Optional[threading.Event]) -> bool:
    return stop_event is not None and stop_event.is_set()


# ============================================================ CSV cache
# Transport values are pre-computed and stored to CSV by
# ``precompute_transport.py`` (offline backend step). At runtime the
# compute functions consult these CSVs *first* and interpolate onto the
# requested temperature grid. Only points that the CSV cannot serve
# (missing file, out-of-range T, non-finite entries) trigger a live
# Chapman-Enskog / Devoto calculation, and those live results are NOT
# written back -- keeping the CSVs strictly what the backend produced.
CACHE_DIR = Path(__file__).parent / "cache" / "transport"
_CACHE_LOCK = threading.Lock()
# Filename pattern: argon_<prop>_<pressure_Pa>Pa.csv
_CACHE_NAME_RE = None  # lazy-compiled below


def _cache_path(prop: str, pressure: float) -> Path:
    return CACHE_DIR / f"argon_{prop}_{int(round(pressure))}Pa.csv"


def _available_pressures(prop: str) -> List[float]:
    """Sorted list of Pa values for which a transport CSV exists."""
    global _CACHE_NAME_RE
    if _CACHE_NAME_RE is None:
        import re
        _CACHE_NAME_RE = re.compile(r"^argon_(.+)_(\d+)Pa\.csv$")
    if not CACHE_DIR.is_dir():
        return []
    out: List[float] = []
    for f in CACHE_DIR.iterdir():
        m = _CACHE_NAME_RE.match(f.name)
        if not m or m.group(1) != prop:
            continue
        out.append(float(m.group(2)))
    out.sort()
    return out


def _log_bracket(sorted_vals: List[float],
                 x: float) -> Tuple[float, float, float]:
    """Return ``(lo, hi, w_hi)`` for log-P linear blending; clamps to edges."""
    if not sorted_vals:
        return 0.0, 0.0, 0.0
    if x <= sorted_vals[0]:
        return sorted_vals[0], sorted_vals[0], 0.0
    if x >= sorted_vals[-1]:
        return sorted_vals[-1], sorted_vals[-1], 0.0
    for i in range(len(sorted_vals) - 1):
        lo, hi = sorted_vals[i], sorted_vals[i + 1]
        if lo <= x <= hi:
            w = (np.log10(x) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
            return lo, hi, float(w)
    return sorted_vals[-1], sorted_vals[-1], 0.0


def _interp_from_csv(path: Path, T_grid: np.ndarray,
                     value_keys: List[str]
                     ) -> Optional[Dict[str, np.ndarray]]:
    """Read a cache CSV and return each ``value_keys`` column interpolated
    onto ``T_grid``. Returns ``None`` if the file is unreadable."""
    try:
        import pandas as pd
        df = pd.read_csv(path)
    except Exception:
        return None
    if "T_K" not in df.columns:
        return None
    df = (df.dropna(subset=["T_K"])
            .sort_values("T_K")
            .drop_duplicates(subset="T_K"))
    T_c = df["T_K"].to_numpy(float)
    if T_c.size < 2:
        return None
    # Legacy CSVs saved a single 'model' column instead of separate
    # 'analytical' / 'empirical' branches. Serve those to any requested
    # key that is otherwise missing so the cache stays useful without
    # forcing a full recompute.
    value_cols = [c for c in df.columns if c != "T_K"]
    fallback_col = None
    if "model" in df.columns:
        fallback_col = "model"
    elif len(value_cols) == 1:
        fallback_col = value_cols[0]

    out: Dict[str, np.ndarray] = {}
    for k in value_keys:
        arr = np.full_like(T_grid, np.nan, dtype=float)
        col = k if k in df.columns else fallback_col
        if col is None:
            out[k] = arr
            continue
        y_c = df[col].to_numpy(float)
        finite = np.isfinite(y_c)
        if finite.sum() < 2:
            out[k] = arr
            continue
        Tk, yk = T_c[finite], y_c[finite]
        in_range = (T_grid >= Tk[0]) & (T_grid <= Tk[-1])
        arr[in_range] = np.interp(T_grid[in_range], Tk, yk)
        out[k] = arr
    return out


def _cache_lookup(prop: str, pressure: float, T_grid: np.ndarray,
                  value_keys: List[str]
                  ) -> Tuple[Dict[str, np.ndarray], np.ndarray, bool]:
    """Serve ``T_grid`` from the CSV cache with log-P blending across the
    two nearest cached pressures.

    Returns ``(values, need_compute, cache_exists)``. ``values[k][i]`` is
    the (possibly blended) interpolated value or NaN. ``need_compute[i]``
    is True whenever any requested key could not be served.
    """
    values = {k: np.full_like(T_grid, np.nan, dtype=float)
              for k in value_keys}
    need = np.ones_like(T_grid, dtype=bool)

    # Fast path: exact pressure match.
    exact = _cache_path(prop, pressure)
    if exact.exists():
        got = _interp_from_csv(exact, T_grid, value_keys)
        if got is not None:
            values = got
            satisfied = np.ones_like(T_grid, dtype=bool)
            for k in value_keys:
                satisfied &= np.isfinite(values[k])
            return values, ~satisfied, True

    # Slow path: log-P blend between the two nearest cached pressures.
    pressures = _available_pressures(prop)
    if not pressures:
        return values, need, False
    p_lo, p_hi, w_hi = _log_bracket(pressures, float(pressure))
    lo_vals = _interp_from_csv(_cache_path(prop, p_lo), T_grid, value_keys)
    if lo_vals is None:
        return values, need, True
    if w_hi <= 0.0 or p_lo == p_hi:
        values = lo_vals
    else:
        hi_vals = _interp_from_csv(_cache_path(prop, p_hi), T_grid, value_keys)
        if hi_vals is None:
            values = lo_vals
        else:
            for k in value_keys:
                values[k] = (1.0 - w_hi) * lo_vals[k] + w_hi * hi_vals[k]
    satisfied = np.ones_like(T_grid, dtype=bool)
    for k in value_keys:
        satisfied &= np.isfinite(values[k])
    return values, ~satisfied, True


def _cache_store(prop: str, pressure: float, T_grid: np.ndarray,
                 values: Dict[str, np.ndarray]) -> Path:
    """Persist ``T_grid`` + ``values`` to the CSV. Merges with any prior
    file so a broader/denser grid grows the table monotonically."""
    import pandas as pd
    idx = [int(i) for i in range(len(T_grid))
           if any(np.isfinite(values[k][i]) for k in values)]
    if not idx:
        return _cache_path(prop, pressure)
    new_df = pd.DataFrame({
        "T_K": np.asarray(T_grid, float)[idx],
        **{k: np.asarray(v, float)[idx] for k, v in values.items()},
    })
    with _CACHE_LOCK:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = _cache_path(prop, pressure)
        if path.exists():
            try:
                old = pd.read_csv(path)
                merged = pd.concat([old, new_df], ignore_index=True)
            except Exception:
                merged = new_df
        else:
            merged = new_df
        merged["_Tkey"] = merged["T_K"].round(3)
        merged = (merged.sort_values("T_K")
                        .drop_duplicates(subset="_Tkey", keep="last")
                        .drop(columns="_Tkey")
                        .reset_index(drop=True))
        merged.to_csv(path, index=False)
        return path


# ------------------------------------------------------- live calculators
# Bare kernels used both by the runtime fallback path and the offline
# precompute script. They fill the target arrays in place at every index
# where ``need_mask`` is True.

def _live_viscosity(T_grid: np.ndarray, pressure: float,
                    ana: np.ndarray, emp: np.ndarray,
                    need_mask: np.ndarray,
                    on_line: Callable[[str], None],
                    stop_event: Optional[threading.Event],
                    archive_root: Optional[Path]) -> None:
    """Populate analytical (screened Coulomb DCS) and empirical (Devoto
    closed form) viscosity branches. The empirical path uses the fast
    ``viscosity.calculate_*`` kernels; the analytical path uses the
    ``viscosity_comparison._viscosity_at_T`` closed integral so both
    branches share ``viscosity.py``'s q-hat / b-solve backend."""
    _ensure_imports(archive_root, on_line)
    try:
        import viscosity_comparison as VC  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        on_line(f"  ! viscosity_comparison import failed ({exc}); "
                f"analytical branch unavailable")
        VC = None
    V = _LOADED["V"]
    for i, T in enumerate(T_grid):
        if not need_mask[i]:
            continue
        if _cancelled(stop_event):
            on_line("! viscosity sweep aborted")
            break
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            try:
                q = V.calculate_q_matrix(T, V.masses, pressure)
                b = V.calculate_b_coefficients(T, q, V.masses, pressure)
                emp[i] = V.calculate_viscosity(T, b, pressure)
            except Exception as exc:  # noqa: BLE001
                on_line(f"  ! T={T:7.1f} K empirical failed "
                        f"({exc.__class__.__name__})")
            if VC is not None:
                try:
                    ana[i] = VC._viscosity_at_T(T, pressure, "analytical")
                except Exception as exc:  # noqa: BLE001
                    on_line(f"  ! T={T:7.1f} K analytical failed "
                            f"({exc.__class__.__name__})")
        on_line(f"  T = {T:8.1f} K   ana = {ana[i]:.3e}  "
                f"emp = {emp[i]:.3e} Pa\u00b7s")


def _live_two_branches(T_grid: np.ndarray, pressure: float,
                       ana: np.ndarray, emp: np.ndarray,
                       need_mask: np.ndarray,
                       calc_fn: Callable,
                       on_line: Callable[[str], None],
                       stop_event: Optional[threading.Event],
                       unit_symbol: str = "") -> None:
    for i, T in enumerate(T_grid):
        if not need_mask[i]:
            continue
        if _cancelled(stop_event):
            on_line("! sweep aborted")
            break
        with contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            try:
                emp[i] = calc_fn(T, pressure, "empirical")
            except Exception as exc:  # noqa: BLE001
                on_line(f"  ! T={T:7.1f} K empirical failed "
                        f"({exc.__class__.__name__})")
            try:
                ana[i] = calc_fn(T, pressure, "analytical")
            except Exception as exc:  # noqa: BLE001
                on_line(f"  ! T={T:7.1f} K analytical failed "
                        f"({exc.__class__.__name__})")
        on_line(f"  T = {T:8.1f} K   ana = {ana[i]:.3e}  "
                f"emp = {emp[i]:.3e} {unit_symbol}")


# ------------------------------------------------------- runtime compute
# ---------------------------------------------------------------------- oxygen
# Oxygen transport is produced by the self-contained backend pipeline under
# ``backend/Oxygen/transport_prop/{Viscosity,Thermal Conductivity,Electrical
# Conductivity}``.  Each module assembles the Chapman-Enskog / Devoto system
# from stored DCS collision integrals (ie / ii / ee, under
# ``backend/Oxygen/oxygen/{ie,ii,ee}/CI``) as the primary source and falls back
# to the empirical minplascalc model for every pair/order without a stored DCS
# value.  Every output table carries two branches -- a primary column (stored
# DCS + empirical backup) and an ``*_empirical_*`` column (empirical only) --
# which we surface as the ``analytical`` / ``empirical`` branches so the GUI,
# the error panels and the results dashboard treat oxygen exactly like argon.
_OXY_TP_DIR = (Path(__file__).resolve().parent / "backend" / "Oxygen"
               / "transport_prop")
# The stored oxygen composition / CI tables are tabulated at 100 kPa only.
_OXY_SUPPORTED_P = 1e5

# prop -> (sub-folder, script, output csv, primary col, empirical col,
#          SI unit, symbol)
_OXY_PROP: Dict[str, Tuple[str, str, str, str, str, str, str]] = {
    "viscosity": (
        "Viscosity", "viscosity.py", "viscosity_O_plasma_100kPa.csv",
        "eta_Pa_s", "eta_empirical_Pa_s", "Pa\u00b7s", "\u03bc"),
    "thermal_conductivity": (
        "Thermal Conductivity", "thermal_conductivity.py",
        "thermal_conductivity_O_plasma_100kPa.csv",
        "kappa_W_mK", "kappa_empirical_W_mK",
        "W m\u207b\u00b9 K\u207b\u00b9", "\u03ba"),
    "electrical_conductivity": (
        "Electrical Conductivity", "electrical_conductivity.py",
        "electrical_conductivity_O_plasma_100kPa.csv",
        "sigma_S_m", "sigma_empirical_S_m", "S m\u207b\u00b9", "\u03c3"),
}


def _ensure_oxygen_csv(prop: str, on_line: Callable[[str], None]) -> bool:
    """Make sure the oxygen output table for ``prop`` exists, running the
    corresponding backend module once if necessary.  Returns True on success."""
    sub, script, out_name, *_ = _OXY_PROP[prop]
    out_csv = _OXY_TP_DIR / sub / "outputs" / out_name
    script_path = _OXY_TP_DIR / sub / script
    if out_csv.exists():
        return True
    if not script_path.exists():
        on_line(f"  ! oxygen {prop} backend missing: {script_path}")
        return False
    on_line(f"  oxygen {prop} table not found \u2014 running backend "
            f"{script} (stored DCS + empirical backup) \u2026")
    import subprocess
    try:
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(script_path.parent), capture_output=True, text=True,
            timeout=1800)
    except Exception as exc:  # noqa: BLE001
        on_line(f"  ! oxygen {prop} backend failed to launch: {exc}")
        return False
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
        for ln in tail:
            on_line("    " + ln)
        on_line(f"  ! oxygen {prop} backend exited {proc.returncode}")
        return False
    return out_csv.exists()


def _compute_transport_oxygen(prop: str, T_grid: np.ndarray, pressure: float,
                              on_line: Callable[[str], None]
                              ) -> TransportResult:
    """Oxygen plasma transport ``prop`` from the stored-DCS + empirical table."""
    import pandas as pd
    sub, script, out_name, pcol, ecol, unit, sym = _OXY_PROP[prop]
    out_csv = _OXY_TP_DIR / sub / "outputs" / out_name
    T_grid = np.asarray(T_grid, dtype=float)
    ana = np.full_like(T_grid, np.nan, dtype=float)   # DCS primary + backup
    emp = np.full_like(T_grid, np.nan, dtype=float)   # empirical only
    on_line(f"{prop.replace('_', ' ').capitalize()}  {sym}(T)  \u2014  "
            f"oxygen plasma, {len(T_grid)} temperatures at "
            f"P = {pressure/1e3:.1f} kPa  [stored DCS ie/ii/ee + "
            f"empirical backup]")
    if abs(pressure - _OXY_SUPPORTED_P) / _OXY_SUPPORTED_P > 1e-6:
        on_line(f"  note: the oxygen collision-integral / composition tables "
                f"are tabulated at {_OXY_SUPPORTED_P/1e3:.0f} kPa; serving "
                f"that curve.")

    if _ensure_oxygen_csv(prop, on_line):
        try:
            df = (pd.read_csv(out_csv)
                    .dropna(subset=["T_K"]).sort_values("T_K"))
            T_c = df["T_K"].to_numpy(float)
            for col, dst in ((pcol, ana), (ecol, emp)):
                if col not in df.columns:
                    continue
                y_c = df[col].to_numpy(float)
                fin = np.isfinite(y_c)
                if fin.sum() < 2:
                    continue
                Tk, yk = T_c[fin], y_c[fin]
                in_range = (T_grid >= Tk[0]) & (T_grid <= Tk[-1])
                dst[in_range] = np.interp(T_grid[in_range], Tk, yk)
            n_ok = int(np.isfinite(ana).sum())
            on_line(f"  served {n_ok}/{len(T_grid)} points from stored table "
                    f"(T range {T_c[0]:.0f}\u2013{T_c[-1]:.0f} K)")
        except Exception as exc:  # noqa: BLE001
            on_line(f"  ! failed to read oxygen {prop} table: {exc}")

    return TransportResult(
        T=T_grid,
        values={"analytical": ana, "empirical": emp},
        unit=unit,
        reference=None,
        style_hints={
            "analytical": {"color": "#8ecae6", "ls": "-",  "marker": "o"},
            "empirical":  {"color": "#264653", "ls": "--", "marker": "s"},
        },
    )


def compute_viscosity(T_grid: np.ndarray, pressure: float,
                      on_line: Callable[[str], None],
                      stop_event: Optional[threading.Event] = None,
                      archive_root: Optional[Path] = None,
                      spec: Optional[object] = None) -> TransportResult:
    # Species-aware dispatch: oxygen uses its own stored-DCS pipeline; every
    # other species falls through to the shared argon Chapman-Enskog path.
    if spec is not None and getattr(spec, "key", None) == "O":
        return _compute_transport_oxygen("viscosity", T_grid, pressure, on_line)
    T_grid = np.asarray(T_grid, dtype=float)
    cached, need, cache_exists = _cache_lookup(
        "viscosity", pressure, T_grid, ["analytical", "empirical"])
    ana, emp = cached["analytical"], cached["empirical"]
    n_hit, n_miss = int((~need).sum()), int(need.sum())
    tag = "hit" if cache_exists else "no CSV"
    on_line(f"Viscosity  \u03bc(T)  \u2014  {len(T_grid)} temperatures at "
            f"P = {pressure/1e3:.1f} kPa  "
            f"[cache {tag}: {n_hit} served, {n_miss} live]")

    if n_miss > 0:
        if cache_exists:
            on_line("  cache miss \u2014 running live Chapman\u2013Enskog "
                    "for uncovered T's")
        _live_viscosity(T_grid, pressure, ana, emp, need,
                        on_line, stop_event, archive_root)

    ref = _load_reference("Viscosity (kg/m.s)")
    return TransportResult(
        T=T_grid,
        values={"analytical": ana, "empirical": emp},
        unit="Pa\u00b7s",
        reference=ref,
        style_hints={
            "analytical": {"color": "#8ecae6", "ls": "-",  "marker": "o"},
            "empirical":  {"color": "#264653", "ls": "--", "marker": "s"},
        },
    )


def compute_thermal_conductivity(T_grid: np.ndarray, pressure: float,
                                 on_line: Callable[[str], None],
                                 stop_event: Optional[threading.Event] = None,
                                 archive_root: Optional[Path] = None,
                                 spec: Optional[object] = None
                                 ) -> TransportResult:
    if spec is not None and getattr(spec, "key", None) == "O":
        return _compute_transport_oxygen(
            "thermal_conductivity", T_grid, pressure, on_line)
    T_grid = np.asarray(T_grid, dtype=float)
    cached, need, cache_exists = _cache_lookup(
        "thermal_conductivity", pressure, T_grid,
        ["analytical", "empirical"])
    ana, emp = cached["analytical"], cached["empirical"]
    n_hit, n_miss = int((~need).sum()), int(need.sum())
    tag = "hit" if cache_exists else "no CSV"
    on_line(f"Thermal conductivity  \u03ba(T)  \u2014  {len(T_grid)} "
            f"temperatures at P = {pressure/1e3:.1f} kPa  "
            f"[cache {tag}: {n_hit} served, {n_miss} live]")
    if n_miss > 0:
        if cache_exists:
            on_line("  cache miss \u2014 running live calculation for "
                    "uncovered T's")
        _, TC, _ = _ensure_imports(archive_root, on_line)
        _live_two_branches(T_grid, pressure, ana, emp, need,
                           TC._kappa_at_T, on_line, stop_event,
                           unit_symbol="W/mK")
    ref = _load_reference("Therm cond (W/m.K)")
    return TransportResult(
        T=T_grid,
        values={"analytical": ana, "empirical": emp},
        unit="W m\u207b\u00b9 K\u207b\u00b9",
        reference=ref,
        style_hints={
            "analytical": {"color": "#e63946", "ls": "-",  "marker": "o"},
            "empirical":  {"color": "#457b9d", "ls": "--", "marker": "s"},
        },
    )


def compute_electrical_conductivity(T_grid: np.ndarray, pressure: float,
                                    on_line: Callable[[str], None],
                                    stop_event: Optional[threading.Event] = None,
                                    archive_root: Optional[Path] = None,
                                    spec: Optional[object] = None
                                    ) -> TransportResult:
    if spec is not None and getattr(spec, "key", None) == "O":
        return _compute_transport_oxygen(
            "electrical_conductivity", T_grid, pressure, on_line)
    T_grid = np.asarray(T_grid, dtype=float)
    cached, need, cache_exists = _cache_lookup(
        "electrical_conductivity", pressure, T_grid,
        ["analytical", "empirical"])
    ana, emp = cached["analytical"], cached["empirical"]
    n_hit, n_miss = int((~need).sum()), int(need.sum())
    tag = "hit" if cache_exists else "no CSV"
    on_line(f"Electrical conductivity  \u03c3(T)  \u2014  {len(T_grid)} "
            f"temperatures at P = {pressure/1e3:.1f} kPa  "
            f"[cache {tag}: {n_hit} served, {n_miss} live]")
    if n_miss > 0:
        if cache_exists:
            on_line("  cache miss \u2014 running live calculation for "
                    "uncovered T's")
        _, _, EC = _ensure_imports(archive_root, on_line)
        _live_two_branches(T_grid, pressure, ana, emp, need,
                           EC._sigma_at_T, on_line, stop_event,
                           unit_symbol="S/m")
    ref = _load_reference("Elec cond (S/m)")
    return TransportResult(
        T=T_grid,
        values={"analytical": ana, "empirical": emp},
        unit="S m\u207b\u00b9",
        reference=ref,
        style_hints={
            "analytical": {"color": "#2a9d8f", "ls": "-",  "marker": "o"},
            "empirical":  {"color": "#264653", "ls": "--", "marker": "s"},
        },
    )


TRANSPORT_COMPUTE = {
    "viscosity":               compute_viscosity,
    "thermal_conductivity":    compute_thermal_conductivity,
    "electrical_conductivity": compute_electrical_conductivity,
}


# ============================================================ precompute
# Exposed for the offline backend script (``precompute_transport.py``).
# These run the actual Chapman-Enskog / Devoto calculation across the
# supplied grid and write the CSVs to CACHE_DIR.

_TRANSPORT_KEYS = {
    "viscosity":               ["analytical", "empirical"],
    "thermal_conductivity":    ["analytical", "empirical"],
    "electrical_conductivity": ["analytical", "empirical"],
}


def precompute_property(prop: str, T_grid: np.ndarray, pressure: float,
                        on_line: Callable[[str], None] = print,
                        stop_event: Optional[threading.Event] = None,
                        archive_root: Optional[Path] = None) -> Path:
    """Run the live calculator over every T on ``T_grid`` and write the
    resulting values to the transport CSV cache. Returns the CSV path."""
    T_grid = np.asarray(T_grid, dtype=float)
    need = np.ones_like(T_grid, dtype=bool)
    if prop == "viscosity":
        ana = np.full_like(T_grid, np.nan, dtype=float)
        emp = np.full_like(T_grid, np.nan, dtype=float)
        on_line(f"[precompute] viscosity \u2014 {len(T_grid)} pts at "
                f"P = {pressure/1e3:.1f} kPa")
        _live_viscosity(T_grid, pressure, ana, emp, need,
                        on_line, stop_event, archive_root)
        return _cache_store(prop, pressure, T_grid,
                            {"analytical": ana, "empirical": emp})
    if prop in ("thermal_conductivity", "electrical_conductivity"):
        ana = np.full_like(T_grid, np.nan, dtype=float)
        emp = np.full_like(T_grid, np.nan, dtype=float)
        _, TC, EC = _ensure_imports(archive_root, on_line)
        calc_fn = TC._kappa_at_T if prop == "thermal_conductivity" \
            else EC._sigma_at_T
        unit = "W/mK" if prop == "thermal_conductivity" else "S/m"
        on_line(f"[precompute] {prop} \u2014 {len(T_grid)} pts at "
                f"P = {pressure/1e3:.1f} kPa")
        _live_two_branches(T_grid, pressure, ana, emp, need, calc_fn,
                           on_line, stop_event, unit_symbol=unit)
        return _cache_store(prop, pressure, T_grid,
                            {"analytical": ana, "empirical": emp})
    raise ValueError(f"unknown transport property: {prop!r}")
