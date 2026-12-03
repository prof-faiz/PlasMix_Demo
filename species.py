"""PlasMix - species registry.

Central description of every plasma species backend that the unified
PlasMix front-end can drive. Each entry points at a self-contained
species toolkit (Helium, Hydrogen, Nitrogen, Oxygen ...) that exposes
the shared CLI:

    python <root>/run.py --cli --tmin ... --tmax ... --npts ... \
        -P <Pa> --ref <name> --properties <csv> --out <dir> \
        --plots <dir> --no-show

Adding a new species is a matter of appending a new SpeciesSpec here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Root of the tree that hosts the species-specific toolkits.  These
# backends now live inside PlasMix itself under ``backend/`` so the
# application is self-contained.  This constant can be overridden at
# runtime from the GUI to point at an external Archive tree if desired.
DEFAULT_ARCHIVE_ROOT = Path(__file__).resolve().parent / "backend"


@dataclass(frozen=True)
class SpeciesSpec:
    key: str                       # short id, e.g. "He"
    name: str                      # human name, e.g. "Helium"
    formula: str                   # display formula, e.g. "He"
    folder: str                    # sub-folder inside archive root
    toolkit: str                   # brand name of the backend
    references: List[str]          # allowed --ref values (excluding "none" / "all")
    default_ref: str               # default reference for the GUI
    reference_labels: Dict[str, str]     # value -> pretty label
    nd_csv: str                    # basename of number-density CSV
    hcp_csv: str                   # basename of enthalpy/Cp CSV
    accent: str                    # accent color for the UI dot
    tmin: float                    # sensible default T-min [K]
    tmax: float                    # sensible default T-max [K]
    npts: int                      # sensible default point count
    available: bool = True         # False -> disabled / "coming soon"
    note: str = ""
    # Which transport properties are supported by this species.
    # Empty tuple = transport not yet integrated for this species.
    transport: Tuple[str, ...] = ()

    def root(self, archive_root: Path) -> Path:
        return archive_root / self.folder

    def run_py(self, archive_root: Path) -> Path:
        return self.root(archive_root) / "run.py"

    def outputs_dir(self, archive_root: Path) -> Path:
        return self.root(archive_root) / "thermodynamic_prop" / "outputs"

    def plots_dir(self, archive_root: Path) -> Path:
        return self.root(archive_root) / "thermodynamic_prop" / "plots"

    def exists(self, archive_root: Path) -> bool:
        return self.run_py(archive_root).is_file()


# ------------------------------------------------------------------ registry
SPECIES: List[SpeciesSpec] = [
    SpeciesSpec(
        key="Ar", name="Argon", formula="Ar",
        folder="Argon", toolkit="ArTherm",
        references=["mpc", "murphy"], default_ref="all",
        reference_labels={"mpc": "minplascalc", "murphy": "Murphy 2001"},
        nd_csv="Calculated_Number_Densities_Ar.csv",
        hcp_csv="Calculated_Enthalpy_Cp_Ar.csv",
        accent="#6A5A9E",  # argon discharge: muted violet — design/tokens.py
        tmin=500.0, tmax=25000.0, npts=500,
        available=True,
        note="Full thermodynamics + Chapman-Enskog transport (Integration).",
        transport=("viscosity", "thermal_conductivity",
                   "electrical_conductivity"),
    ),
    SpeciesSpec(
        key="H", name="Hydrogen", formula="H\u2082 / H",
        folder="Hydrogen", toolkit="HydroTherm",
        references=["mpc", "murphy"], default_ref="all",
        reference_labels={"mpc": "minplascalc", "murphy": "Murphy 2000"},
        nd_csv="Calculated_Number_Densities_H.csv",
        hcp_csv="Calculated_Enthalpy_Cp_H.csv",
        accent="#A8506F",  # hydrogen Balmer: muted crimson
        tmin=400.0, tmax=50000.0, npts=497,
    ),
    SpeciesSpec(
        key="He", name="Helium", formula="He",
        folder="Helium", toolkit="HelioTherm",
        references=["mpc", "boulos"], default_ref="all",
        reference_labels={"mpc": "minplascalc", "boulos": "Boulos 2013"},
        nd_csv="Calculated_Number_Densities_He.csv",
        hcp_csv="Calculated_Enthalpy_Cp_He.csv",
        accent="#A97E2F",  # helium discharge: ochre
        tmin=500.0, tmax=30000.0, npts=500,
    ),
    SpeciesSpec(
        key="N", name="Nitrogen", formula="N\u2082 / N",
        folder="Nitrogen", toolkit="NitroTherm",
        references=["mpc", "murphy"], default_ref="all",
        reference_labels={"mpc": "minplascalc", "murphy": "Murphy 2001"},
        nd_csv="Calculated_Number_Densities_N.csv",
        hcp_csv="Calculated_Enthalpy_Cp_N.csv",
        accent="#3F6E96",  # ionised nitrogen: steel blue
        tmin=500.0, tmax=50000.0, npts=500,
    ),
    SpeciesSpec(
        key="O", name="Oxygen", formula="O\u2082 / O",
        folder="Oxygen", toolkit="OxyTherm",
        references=["mpc", "murphy"], default_ref="all",
        reference_labels={"mpc": "minplascalc", "murphy": "Murphy 2001"},
        nd_csv="Calculated_Number_Densities_O.csv",
        hcp_csv="Calculated_Enthalpy_Cp_O.csv",
        accent="#3B7D5E",  # oxygen airglow: viridian
        tmin=500.0, tmax=25000.0, npts=500,
        note="Full thermodynamics + Chapman-Enskog transport "
             "(stored DCS ie/ii/ee collision integrals, empirical backup).",
        transport=("viscosity", "thermal_conductivity",
                   "electrical_conductivity"),
    ),
]


PROPERTIES = ["density", "enthalpy", "cp", "number_density"]
PROPERTY_LABELS = {
    "density":        "Mass density   \u03c1(T)",
    "enthalpy":       "Specific enthalpy   h(T)",
    "cp":             "Specific heat   c\u209a(T)",
    "number_density": "Species composition   n\u1d62(T)",
}

TRANSPORT_PROPERTIES = ["viscosity", "thermal_conductivity",
                        "electrical_conductivity"]
TRANSPORT_LABELS = {
    "viscosity":               "Viscosity   \u03bc(T)",
    "thermal_conductivity":    "Thermal conductivity   \u03ba(T)",
    "electrical_conductivity": "Electrical conductivity   \u03c3(T)",
}
TRANSPORT_UNITS = {
    "viscosity":               "Pa\u00b7s",
    "thermal_conductivity":    "W m\u207b\u00b9 K\u207b\u00b9",
    "electrical_conductivity": "S m\u207b\u00b9",
}


def by_key(key: str) -> SpeciesSpec:
    for s in SPECIES:
        if s.key == key:
            return s
    raise KeyError(key)


def species_supports_transport(spec: SpeciesSpec, prop: str) -> bool:
    return prop in spec.transport
