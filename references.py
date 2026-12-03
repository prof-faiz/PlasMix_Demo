"""Reference-data loader for thermodynamic + transport plots.

Central catalogue of external benchmark datasets used to overlay
PlasMix calculations. Four independent reference families are
supported:

* **minplascalc** \u2014 ``Minplascalc_Benchmark_<tag>_100kPa.csv`` under
  ``<archive>/<Species>/benchmark/outputs``. Clean, universal schema
  (``T_K, Density_kg_m3, Enthalpy_J_kg, SpecificHeat_J_kgK`` and, for
  Helium/Nitrogen/Oxygen, the transport columns as well).
* **author** \u2014 the literature table transcribed for each species
  (Murphy for Ar/H/N/O, Boulos for He), living in
  ``<archive>/<Species>/misc``. These files carry ``#`` comment
  headers; some are still templates and simply yield no data (handled
  gracefully). Argon additionally has the rich legacy ``Prop_Ar`` table.
* **cross_fade** \u2014 the Vagnoni/Murphy/Ghedini Ar/Kr/Xe tables
  (Zenodo record 20260747, companion paper ``Cross_Fade.pdf``) produced
  by the PPFM C++ engine. Shipped with PlasMix in
  ``backend/databases/Ar_Kr_Xe_Data/`` and covering seven pressures
  (1, 2, 5, 10, 20, 50, 100\u00a0atm) for density, Cp, enthalpy,
  the electron number density (overlaid against the PlasMix composition
  plot), viscosity, electrical and total thermal conductivity. The
  shipped transport tables come in a traditional and a phenomenological
  flavour; both are addressable (see ``ref_mode = "cross_fade_phenom"``).
* **ppfm** \u2014 fresh output from the locally-built PPFM 0.2.0 C++
  engine, read from
  ``backend/databases/PPFM-0.2.0/out/demo/PureAr4Species/Transport/``.
  Currently restricted to pure argon at 1\u00a0atm with the Zhang\u2013Murphy
  2013 transport module, Theta=1 (LTE); provides \u03bc, \u03c3 and
  \u03ba_total = k\u2091 + k\u2095. Lets the user compare the shipped
  Cross_Fade reference against a re-run of the solver that produced it.

Species coverage, by database:

* **minplascalc / author** — Ar, H, He, N, O (all PlasMix species).
* **cross_fade** — Ar (Kr and Xe also present but not in the PlasMix
  species registry); 1–100 atm.
* **ppfm** — Ar only, pinned to 1 atm.

For any (species, property, pressure) combination outside a given
database's coverage the loader returns an empty list, so turning the
overlay on from the GUI never raises.

``load_references`` returns a list of :class:`RefCurve` (possibly empty)
so a plot can overlay all four families at once.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:  # allow standalone import without the design package present
    from species import DEFAULT_ARCHIVE_ROOT
except Exception:  # pragma: no cover
    DEFAULT_ARCHIVE_ROOT = Path(
        r"C:\Users\khanm\OneDrive - K1-MET GmbH\My Files\My Files\My Codes"
        r"\Plasma Bulk\Transport Properties\Archive"
    )


# ------------------------------------------------------------------ types
@dataclass(frozen=True)
class RefCurve:
    """A single reference dataset ready to overlay on an axis."""
    T: np.ndarray          # temperature [K]
    y: np.ndarray          # property in the plot's display unit
    label: str             # legend label
    style: str             # key into design.REFERENCE_STYLES ("minplascalc"/"author")


# --------------------------------------------------------------- catalogue
#  species_key -> (folder, minplascalc-tag, author-filename, author-label)
_CATALOG: Dict[str, Tuple[str, str, str, str]] = {
    "Ar": ("Argon",    "Ar", "Murphy_Table5_Argon_100kPa.csv",    "Murphy 2016"),
    "H":  ("Hydrogen", "H2", "Murphy_Table3_Hydrogen_100kPa.csv", "Murphy 2000"),
    "He": ("Helium",   "He", "Boulos_Table2_Helium_100kPa.csv",   "Boulos 2013"),
    "N":  ("Nitrogen", "N2", "Murphy_Table5_Nitrogen_100kPa.csv",  "Murphy 2001"),
    "O":  ("Oxygen",   "O2", "Murphy_Table5_Oxygen_100kPa.csv",    "Murphy 2001"),
}

# Extra local fallback files that carry the same data under legacy column names.
_AUTHOR_FALLBACKS: Dict[str, Tuple[str, ...]] = {
    "Argon": ("Prop_Ar_100kPA.csv",),
}

# Extra legacy Prop_Ar locations (identical columns across copies).
_AR_LEGACY_EXTRA: Sequence[Path] = (
    Path(r"C:\Users\khanm\OneDrive - K1-MET GmbH\My Files\My Files\My Codes"
         r"\Plasma Bulk\Plasma Density\Data\CSV Files\Prop_Ar_100kPA.csv"),
    Path(r"C:\Users\khanm\OneDrive - K1-MET GmbH\My Files\My Files\My Codes"
         r"\Plasma Bulk\Plasma Density\Data\Thermodynamic Properties"
         r"\Prop_Ar_100kPa1.csv"),
)

# property -> (candidate columns, unit scale) for the *standard* schema
#   thermo display units: density kg m^-3, enthalpy MJ kg^-1, cp J kg^-1 K^-1
#   transport display units: viscosity Pa s, kappa W m^-1 K^-1, sigma S m^-1
_STD_COLS: Dict[str, Tuple[Tuple[str, ...], float]] = {
    "density":                  (("Density_kg_m3",), 1.0),
    "enthalpy":                 (("Enthalpy_J_kg",), 1e-6),
    "cp":                       (("SpecificHeat_J_kgK", "Cp_J_kgK"), 1.0),
    "viscosity":                (("Viscosity_Pa_s", "Viscosity_kg_ms"), 1.0),
    "thermal_conductivity":     (("ThermalCond_W_mK",), 1.0),
    "electrical_conductivity":  (("ElectricalCond_S_m",), 1.0),
}

# property -> (column, scale) for the legacy Prop_Ar schema
_LEGACY_COLS: Dict[str, Tuple[str, float]] = {
    "density":                  ("Density (kg/m3)",    1.0),
    "enthalpy":                 ("Enthalpy (J/kg)",    1e-6),
    "cp":                       ("Spec heat (J/kg.K)", 1.0),
    "viscosity":                ("Viscosity (kg/m.s)", 1.0),
    "thermal_conductivity":     ("Therm cond (W/m.K)", 1.0),
    "electrical_conductivity":  ("Elec cond (S/m)",    1.0),
}

_T_CANDIDATES = ("T_K", "T(K)", "T [K]", "Temperature_K", "T",
                 "Te [K]", "Th [K]")


# ------------------------------------------------- Cross_Fade (Zenodo data)
#  Zenodo record 20260747, Vagnoni/Murphy/Ghedini 2026. Companion paper is
#  the ``Cross_Fade.pdf`` next to the dataset. Shipped locally under
#  ``PlasMix/backend/databases/Ar_Kr_Xe_Data``.
CROSS_FADE_ROOT = (Path(__file__).resolve().parent
                   / "backend" / "databases" / "Ar_Kr_Xe_Data")

#  Local PPFM 0.2.0 C++ engine source + build tree.
PPFM_ENGINE_ROOT = (Path(__file__).resolve().parent
                    / "backend" / "databases" / "PPFM-0.2.0")

#  species_key -> (folder, element symbol used in filenames)
_CROSS_FADE_SPECIES: Dict[str, Tuple[str, str]] = {
    "Ar": ("Argon",   "Ar"),
    "Kr": ("Krypton", "Kr"),
    "Xe": ("Xenon",   "Xe"),
}

#  pressure [Pa] -> atm label used in the shipped filenames.
_CROSS_FADE_PRESSURES: Dict[int, float] = {
    1:   1 * 101_325.0,
    2:   2 * 101_325.0,
    5:   5 * 101_325.0,
    10:  10 * 101_325.0,
    20:  20 * 101_325.0,
    50:  50 * 101_325.0,
    100: 100 * 101_325.0,
}

# property -> Cross_Fade column header (whitespace-stripped). Thermal
# conductivity is reconstructed as the sum of the four lambda
# contributions (electrons, heavies, reactive, internal); composition
# overlays the electron number density (the single scalar both PlasMix
# and Cross_Fade compute, and the one that drives sigma, kappa_e and
# radiation).
_CROSS_FADE_COLS: Dict[str, Tuple[str, float]] = {
    "density":                  ("\u03c1 [kg/m\u00b3]",          1.0),
    "enthalpy":                 ("h\u2091 + h\u2095 [J/kg]",     1e-6),
    "cp":                       ("C\u209a [J/(kg\u00b7K)]",      1.0),
    "viscosity":                ("\u03bc [Pa\u00b7s]",           1.0),
    "electrical_conductivity":  ("\u03c3 [S/m]",                 1.0),
    "number_density":           ("n_{e-}[#/m^3]",                1.0),
}

# Columns summed for the total thermal conductivity.
_CROSS_FADE_KAPPA_COLS: Tuple[str, ...] = (
    "\u03bb\u2091 [W/(m\u00b7K)]",
    "\u03bb\u2095 [W/(m\u00b7K)]",
    "\u03bb\u1d63 [W/(m\u00b7K)]",
    "\u03bbint [W/(m\u00b7K)]",
)


# --------------------------------------------------------------- extractors
def _read_csv(path: Path) -> Optional[pd.DataFrame]:
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path, comment="#")
    except Exception:
        try:
            return pd.read_csv(path)
        except Exception:
            return None


def _temperature_column(df: pd.DataFrame) -> Optional[str]:
    for c in _T_CANDIDATES:
        if c in df.columns:
            return c
    return None


def _extract(df: pd.DataFrame, prop: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Pull (T, y) for ``prop`` from either the standard or legacy schema."""
    if df is None:
        return None
    tcol = _temperature_column(df)
    if tcol is None:
        return None

    col: Optional[str] = None
    scale = 1.0
    cols_std, scale_std = _STD_COLS.get(prop, ((), 1.0))
    for c in cols_std:
        if c in df.columns:
            col, scale = c, scale_std
            break
    if col is None:  # fall back to legacy Prop_Ar naming
        legacy = _LEGACY_COLS.get(prop)
        if legacy and legacy[0] in df.columns:
            col, scale = legacy
    if col is None:
        return None

    T = pd.to_numeric(df[tcol], errors="coerce").to_numpy(float)
    y = pd.to_numeric(df[col], errors="coerce").to_numpy(float) * scale
    mask = np.isfinite(T) & np.isfinite(y)
    if mask.sum() < 2:
        return None
    order = np.argsort(T[mask])
    return T[mask][order], y[mask][order]


def _minplascalc_path(archive_root: Path, folder: str, tag: str) -> Path:
    return (archive_root / folder / "benchmark" / "outputs"
            / f"Minplascalc_Benchmark_{tag}_100kPa.csv")


def _author_paths(archive_root: Path, folder: str, filename: str) -> List[Path]:
    paths = [archive_root / folder / "misc" / filename]
    for extra in _AUTHOR_FALLBACKS.get(folder, ()):
        paths.append(archive_root / folder / "misc" / extra)
    if folder == "Argon":
        paths.extend(_AR_LEGACY_EXTRA)
    return paths


# ------------------------------------------------------ Cross_Fade extraction
def _cross_fade_match_pressure(pressure: float, tol: float = 0.05
                               ) -> Optional[int]:
    """Return the closest shipped Cross_Fade pressure (atm) within ``tol``."""
    best_atm: Optional[int] = None
    best_rel = tol
    for atm, pa in _CROSS_FADE_PRESSURES.items():
        rel = abs(pressure - pa) / pa
        if rel <= best_rel:
            best_rel = rel
            best_atm = atm
    return best_atm


def _cross_fade_file(species_key: str, prop: str, atm: int,
                     branch: str = "Traditional") -> Optional[Path]:
    """Return the shipped CSV for ``(species, prop, pressure)``.

    ``branch`` selects between the two transport theory families
    (``"Traditional"`` or ``"Phenomenological"``) and is ignored for
    thermodynamic and composition props which carry only one branch.
    """
    entry = _CROSS_FADE_SPECIES.get(species_key)
    if entry is None:
        return None
    folder, sym = entry
    if prop in ("density", "enthalpy", "cp"):
        sub = CROSS_FADE_ROOT / "Thermodynamic Properties" / folder
        return sub / f"TH_{sym} Thermodynamics {atm} atm.csv"
    if prop == "number_density":
        sub = CROSS_FADE_ROOT / "Compositions" / folder
        return sub / f"Comp_{sym} Composition {atm} atm.csv"
    if prop in ("viscosity", "thermal_conductivity",
                "electrical_conductivity"):
        sub = CROSS_FADE_ROOT / "Transport Properties" / folder / branch
        return sub / f"TP_{sym} Transport {atm} atm.csv"
    return None


def _cross_fade_extract(df: pd.DataFrame, prop: str
                        ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    tcol = _temperature_column(df)
    if tcol is None:
        return None

    if prop == "thermal_conductivity":
        parts = [c for c in _CROSS_FADE_KAPPA_COLS if c in df.columns]
        if not parts:
            return None
        y = sum(pd.to_numeric(df[c], errors="coerce") for c in parts)
        scale = 1.0
    else:
        entry = _CROSS_FADE_COLS.get(prop)
        if entry is None or entry[0] not in df.columns:
            return None
        y = pd.to_numeric(df[entry[0]], errors="coerce")
        scale = entry[1]

    T = pd.to_numeric(df[tcol], errors="coerce").to_numpy(float)
    y_arr = y.to_numpy(float) * scale
    mask = np.isfinite(T) & np.isfinite(y_arr)
    if mask.sum() < 2:
        return None
    order = np.argsort(T[mask])
    return T[mask][order], y_arr[mask][order]


def _load_cross_fade(species_key: str, prop: str, pressure: float,
                     branch: str = "Traditional"
                     ) -> Optional[Tuple[np.ndarray, np.ndarray, str]]:
    """Load a single Cross_Fade reference curve (T, y, label).

    ``branch`` is only consulted for transport properties and must be
    either ``"Traditional"`` or ``"Phenomenological"``.
    """
    if species_key not in _CROSS_FADE_SPECIES:
        return None
    atm = _cross_fade_match_pressure(pressure)
    if atm is None:
        return None
    path = _cross_fade_file(species_key, prop, atm, branch=branch)
    if path is None or not path.is_file():
        return None
    # Cross_Fade composition headers contain '#' inside the unit label
    # (e.g. n_{Ar}[#/m^3]); skip the comment-stripping reader for them.
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    got = _cross_fade_extract(df, prop)
    if got is None:
        return None
    if prop == "number_density":
        label = f"Cross_Fade n\u2091, {atm} atm"
    elif prop in ("viscosity", "thermal_conductivity",
                  "electrical_conductivity"):
        suffix = "" if branch == "Traditional" else " (phenom.)"
        label = f"Cross_Fade {atm} atm{suffix}"
    else:
        label = f"Cross_Fade {atm} atm"
    return got[0], got[1], label


# ----------------------------------------------------- PPFM engine extraction
#  Transport output written by the ``mainPureArZhang`` demo of the local
#  PPFM 0.2.0 C++ engine (Zhang-Murphy 2013 module), one CSV per
#  non-equilibrium parameter theta = Te/Th. The engine demo is hard-coded to
#  pure argon at 101325 Pa, so this source is only enabled near that
#  pressure for the Argon species.
#  Columns (header carries leading whitespace which we strip):
#    Th [K], k_e [W/(m*K)], k_h [W/(m*K)], mu [Pa*s], sigma [S/m],
#    k_e_theta [W/m], k_h_theta [W/m]
_PPFM_DEMO_DIR = (PPFM_ENGINE_ROOT / "out" / "demo"
                  / "PureAr4Species" / "Transport")

_PPFM_COLS: Dict[str, Tuple[str, float]] = {
    "viscosity":                ("\u03bc [Pa\u00b7s]", 1.0),
    "electrical_conductivity":  ("\u03c3 [S/m]",       1.0),
}

_PPFM_KAPPA_COLS: Tuple[str, ...] = (
    "k\u2091 [W/(m\u00b7K)]",
    "k\u2095 [W/(m\u00b7K)]",
)


def _ppfm_extract(df: pd.DataFrame, prop: str
                  ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    tcol = _temperature_column(df)
    if tcol is None:
        return None

    if prop == "thermal_conductivity":
        parts = [c for c in _PPFM_KAPPA_COLS if c in df.columns]
        if not parts:
            return None
        y = sum(pd.to_numeric(df[c], errors="coerce") for c in parts)
        scale = 1.0
    else:
        entry = _PPFM_COLS.get(prop)
        if entry is None or entry[0] not in df.columns:
            return None
        y = pd.to_numeric(df[entry[0]], errors="coerce")
        scale = entry[1]

    T = pd.to_numeric(df[tcol], errors="coerce").to_numpy(float)
    y_arr = y.to_numpy(float) * scale
    mask = np.isfinite(T) & np.isfinite(y_arr)
    if mask.sum() < 2:
        return None
    order = np.argsort(T[mask])
    return T[mask][order], y_arr[mask][order]


def _load_ppfm(species_key: str, prop: str, pressure: float
               ) -> Optional[Tuple[np.ndarray, np.ndarray, str]]:
    """Load the PPFM-engine Zhang-Murphy Theta=1 LTE curve for pure Ar."""
    # Engine demo only covers pure Ar at 1 atm, LTE (Theta=1).
    if species_key != "Ar":
        return None
    if prop not in ("viscosity", "thermal_conductivity",
                    "electrical_conductivity"):
        return None
    if abs(pressure - 101_325.0) / 101_325.0 > 0.05:
        return None
    path = _PPFM_DEMO_DIR / "TP_ZM2013_Theta1.csv"
    if not path.is_file():
        return None
    df = _read_csv(path)
    if df is None:
        return None
    got = _ppfm_extract(df, prop)
    if got is None:
        return None
    return got[0], got[1], "PPFM engine (Zhang\u2013Murphy)"


# ------------------------------------------------- PPFM engine (C++ build)
#  Executables land in ``PPFM-0.2.0/executables/*.out.exe`` on Windows after
#  running ``cmake --build build`` for each demo main. The GUI only cares
#  which demos are usable right now so it can show the user whether the
#  engine itself is locally buildable or they are relying on shipped CSVs.

_PPFM_DEMOS = ("main", "mainPureArZhang", "mainArKrXe", "mainArH2")


def ppfm_engine_status() -> Dict[str, object]:
    """Report locally-built PPFM demo executables (name -> mtime iso)."""
    exe_dir = PPFM_ENGINE_ROOT / "executables"
    built: Dict[str, str] = {}
    if exe_dir.is_dir():
        for name in _PPFM_DEMOS:
            # On Windows the Ninja/MSYS build appends .exe; on Linux it does not.
            for cand in (exe_dir / f"{name}.out.exe", exe_dir / f"{name}.out"):
                if cand.is_file():
                    from datetime import datetime
                    built[name] = datetime.fromtimestamp(
                        cand.stat().st_mtime).isoformat(timespec="seconds")
                    break
    return {
        "root": PPFM_ENGINE_ROOT,
        "version": "0.2.0",
        "built": built,
        "cross_fade_root": CROSS_FADE_ROOT,
        "cross_fade_available": CROSS_FADE_ROOT.is_dir(),
    }


# --------------------------------------------------------------- public API
def load_references(species_key: str, prop: str, pressure: float,
                    ref_mode: str = "all",
                    archive_root: Optional[Path] = None) -> List[RefCurve]:
    """Return reference overlays for ``(species, prop)``.

    ``ref_mode`` follows the GUI selector: ``"none"``, ``"mpc"``, the
    per-species author key (``"murphy"`` / ``"boulos"``), ``"cross_fade"``
    (Vagnoni/Murphy/Ghedini Ar/Kr/Xe tables, traditional transport
    branch), ``"cross_fade_phenom"`` (same tables, phenomenological
    transport branch; only transport props exist in that folder),
    ``"ppfm"`` (locally-built PPFM engine, pure argon LTE), or
    ``"all"``. The minplascalc and author datasets are curated at
    100 kPa and are therefore only emitted within \u00b110 % of that
    pressure; Cross_Fade carries native tables at 1, 2, 5, 10, 20, 50
    and 100 atm and is matched independently; PPFM is pinned to 1 atm
    Ar. The legacy value ``"ppfm_engine"`` is accepted as an alias for
    ``"ppfm"``.
    """
    if ref_mode in (None, "none", ""):
        return []
    entry = _CATALOG.get(species_key)
    root = Path(archive_root) if archive_root else Path(DEFAULT_ARCHIVE_ROOT)

    want_mpc    = ref_mode in ("mpc", "all")
    want_author = ref_mode == "all" or ref_mode in ("author", "murphy",
                                                   "boulos")
    want_cf     = ref_mode in ("cross_fade", "all")
    want_cf_ph  = ref_mode in ("cross_fade_phenom", "all")
    want_ppfm   = ref_mode in ("ppfm", "ppfm_engine", "all")

    # mpc + author only make sense within +/-10 % of 100 kPa.
    near_atm = abs(pressure - 100_000.0) / 100_000.0 <= 0.10

    curves: List[RefCurve] = []

    if want_mpc and near_atm and entry is not None:
        folder, tag, _, _ = entry
        df = _read_csv(_minplascalc_path(root, folder, tag))
        got = _extract(df, prop) if df is not None else None
        if got is not None:
            curves.append(RefCurve(got[0], got[1], "minplascalc",
                                   "minplascalc"))

    if want_author and near_atm and entry is not None:
        folder, _, author_file, author_label = entry
        for p in _author_paths(root, folder, author_file):
            df = _read_csv(p)
            got = _extract(df, prop) if df is not None else None
            if got is not None:
                curves.append(RefCurve(got[0], got[1], author_label,
                                       "author"))
                break

    if want_cf:
        got = _load_cross_fade(species_key, prop, pressure,
                               branch="Traditional")
        if got is not None:
            T, y, label = got
            curves.append(RefCurve(T, y, label, "cross_fade"))

    # Second Cross_Fade theory branch (phenomenological collision model);
    # only transport props exist in that folder.
    if want_cf_ph and prop in ("viscosity", "thermal_conductivity",
                               "electrical_conductivity"):
        got = _load_cross_fade(species_key, prop, pressure,
                               branch="Phenomenological")
        if got is not None:
            T, y, label = got
            curves.append(RefCurve(T, y, label, "cross_fade_phenom"))

    if want_ppfm:
        got = _load_ppfm(species_key, prop, pressure)
        if got is not None:
            T, y, label = got
            curves.append(RefCurve(T, y, label, "ppfm"))

    return curves


# ---------------------------------------------------- backward-compatible API
def load_thermo_reference(species_key: str, prop: str, pressure: float,
                          ref_mode: str = "all",
                          archive_root: Optional[Path] = None) -> List[RefCurve]:
    """List of thermodynamic reference curves (see :func:`load_references`)."""
    return load_references(species_key, prop, pressure, ref_mode, archive_root)


def load_transport_reference(species_key: str, prop: str, pressure: float,
                             ref_mode: str = "all",
                             archive_root: Optional[Path] = None) -> List[RefCurve]:
    """List of transport reference curves (see :func:`load_references`)."""
    return load_references(species_key, prop, pressure, ref_mode, archive_root)


__all__ = [
    "RefCurve",
    "load_references",
    "load_thermo_reference",
    "load_transport_reference",
    "ppfm_engine_status",
]
