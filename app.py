"""PlasMix Web - Streamlit front-end for the PlasMix plasma toolkit.

Mobile-friendly, cache-first companion to the Tk desktop GUI
(``plasmix.py``). Every result is served from the precomputed tables in
``cache/`` (thermodynamics: 5 species x 6 IPD models x 26 pressures,
500 K - 100 kK; argon transport: 26 pressures) and the stored oxygen
transport tables, interpolated onto the requested grid exactly like the
desktop app's cache path. No solver runs on the server, so many people
can use it at once.

Run locally:   streamlit run app.py

Author: Mohammad Faiz Khan  ·  K1-MET GmbH
"""
from __future__ import annotations

import io
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import references
import thermo_cache
import transport_runner
from plasmix_tokens import (
    APP, BRANCH_STYLES, FIGURE_QUALITATIVE, REFERENCE_STYLES, SPECIES_ACCENTS,
)
from species import (
    SPECIES, SpeciesSpec, TRANSPORT_UNITS, by_key,
)

# ------------------------------------------------------------------ setup
st.set_page_config(
    page_title="PlasMix · Plasma properties",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

T_LO, T_HI = 500.0, 100_000.0          # thermo cache grid [K]
P_LO, P_HI = 10.0, 1.0e8               # thermo cache pressures [Pa]
IPD_MODELS = [
    ("Stewart-Pyatt", "Stewart & Pyatt 1966"),
    ("Debye-Huckel",  "Classical screening, 1923"),
    ("Ebeling",       "DH + Kelbg quantum floor"),
    ("Ion-Sphere",    "Zimmermann–More 1980"),
    ("Ecker-Kroll",   "mEK, C=1 (Preston 2013)"),
    ("Zaghloul",      "SP + Kelbg quantum floor"),
]
IPD_COLOURS = {
    "Stewart-Pyatt": FIGURE_QUALITATIVE[0], "Debye-Huckel": FIGURE_QUALITATIVE[1],
    "Ebeling": FIGURE_QUALITATIVE[2], "Ion-Sphere": FIGURE_QUALITATIVE[4],
    "Ecker-Kroll": FIGURE_QUALITATIVE[3], "Zaghloul": FIGURE_QUALITATIVE[6],
}
P_UNITS = {"atm": 101_325.0, "bar": 1e5, "kPa": 1e3, "Pa": 1.0, "MPa": 1e6}

THERMO = {
    # key: (title, frame, column, scale, y label, log_y)
    "density":  ("Mass density ρ(T)", "nd", "rho_kg_m3", 1.0,
                 "ρ [kg m⁻³]", True),
    "enthalpy": ("Specific enthalpy h(T)", "h", "H_J_kg", 1e-6,
                 "h [MJ kg⁻¹]", False),
    "cp":       ("Specific heat cₚ(T)", "h", "Cp_J_kg_K", 1.0,
                 "cₚ [J kg⁻¹ K⁻¹]", False),
}
TRANSPORT = {
    "viscosity":               ("Viscosity μ(T)", "μ"),
    "thermal_conductivity":    ("Thermal conductivity κ(T)", "κ"),
    "electrical_conductivity": ("Electrical conductivity σ(T)", "σ"),
}
REF_PLOTLY = {  # matplotlib style -> plotly (dash, marker symbol)
    "minplascalc":       ("dot", "triangle-up-open"),
    "author":            ("dashdot", "triangle-down-open"),
    "cross_fade":        ("longdashdot", "square-open"),
    "cross_fade_phenom": ("dot", "pentagon-open"),
    "ppfm":              ("dash", "diamond-open"),
}
DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.4rem; padding-bottom: 2rem;
                        max-width: 1200px;}
      h1 {font-size: 1.9rem !important; margin-bottom: 0 !important;}
      .pm-tag {color:#66707F; font-size:0.95rem; margin-top:0.1rem;}
      .pm-chip {display:inline-block; padding:2px 10px; margin:2px 4px 2px 0;
                border-radius:12px; font-size:0.82rem; color:#fff;}
      div[data-testid="stMetricValue"] {font-size: 1.25rem;}
      footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------ helpers
def fmt_p(pa: float) -> str:
    if abs(pa - 101_325.0) / 101_325.0 < 1e-3:
        return "1 atm"
    if pa >= 1e6:
        return f"{pa / 1e6:.3g} MPa"
    if pa >= 1e3:
        return f"{pa / 1e3:.3g} kPa"
    return f"{pa:.3g} Pa"


def ion_label(col: str) -> str:
    """'n_Ar2+' -> 'Ar²⁺', 'n_N2' -> 'N₂', 'n_e' -> 'e⁻'."""
    sup = str.maketrans("0123456789+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺")
    sub = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
    name = col[2:] if col.startswith("n_") else col
    if name == "e":
        return "e⁻"
    if name.endswith("+"):
        core = name.rstrip("+")
        digits = ""
        while core and core[-1].isdigit():
            digits = core[-1] + digits
            core = core[:-1]
        return core + (digits + "+").translate(sup)
    return name.translate(sub)


def base_fig(title: str, ylabel: str, log_y: bool = False,
             height: int = 440) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title=dict(text=title, x=0.0, xanchor="left",
                   font=dict(size=16, color="#1F2733")),
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=48, b=10),
        legend=dict(orientation="h", yanchor="top", y=-0.18,
                    xanchor="left", x=0.0, font=dict(size=11)),
        hovermode="closest",
        font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif",
                  color="#1F2733"),
        xaxis=dict(title="Temperature T [K]", showline=True, mirror=True,
                   linecolor="#CBD1DC", gridcolor="#E7EAF0", ticks="outside"),
        yaxis=dict(title=ylabel, showline=True, mirror=True,
                   linecolor="#CBD1DC", gridcolor="#E7EAF0", ticks="outside",
                   type="log" if log_y else "linear",
                   exponentformat="power"),
    )
    return fig


def add_refs(fig: go.Figure, curves, tmin: float, tmax: float,
             suffix: str = "") -> None:
    for c in curves:
        m = (c.T >= tmin) & (c.T <= tmax) & np.isfinite(c.y)
        if m.sum() < 2:
            continue
        dash, symbol = REF_PLOTLY.get(c.style, ("dot", "circle-open"))
        color = REFERENCE_STYLES.get(c.style, {}).get("color", "#3A4356")
        n = int(m.sum())
        step = max(1, n // 40)                    # thin markers on dense data
        fig.add_trace(go.Scatter(
            x=c.T[m], y=c.y[m], name=f"{c.label}{suffix}",
            mode="lines+markers",
            line=dict(color=color, dash=dash, width=1.4),
            marker=dict(symbol=symbol, size=6, color=color,
                        maxdisplayed=0 if step == 1 else n // step),
            hovertemplate="T=%{x:.0f} K<br>%{y:.4g}<extra>%{fullData.name}"
                          "</extra>",
        ))


# The modebar is hidden: on phones it sits on top of the title. Pinch /
# drag still zooms and a double-tap resets the view.
PLOT_CFG = {"displaylogo": False, "scrollZoom": False,
            "displayModeBar": False}


def show(fig: go.Figure) -> None:
    # Legend goes underneath the plot, anchored to the figure container so
    # it never collides with the x-axis title; reserve room for one
    # legend entry per row (the phone layout).
    n = sum(1 for t in fig.data if t.showlegend is not False)
    legend_px = 20 * n + 16
    fig.update_layout(
        height=380 + legend_px,
        margin=dict(l=10, r=10, t=44, b=legend_px + 10),
        legend=dict(orientation="h", yref="container", y=0.0,
                    yanchor="bottom", xanchor="left", x=0.0,
                    font=dict(size=11)),
    )
    st.plotly_chart(fig, width="stretch", config=PLOT_CFG)


# ------------------------------------------------------------ data layer
@st.cache_data(show_spinner=False, max_entries=512)
def load_thermo(key: str, pressure: float, ipd: str, tmin: float,
                tmax: float, npts: int
                ) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], str]:
    """Interpolate the precomputed cache onto the requested grid."""
    spec = by_key(key)
    pressures = thermo_cache.available_pressures(spec, ipd_model=ipd)
    if not pressures:
        return None, None, f"no cached data for IPD model '{ipd}'"
    t_grid = np.linspace(tmin, tmax, int(npts))
    p_lo, p_hi, w = thermo_cache._bracket(pressures, pressure)
    nd = thermo_cache._load_and_blend(spec, spec.nd_csv, p_lo, p_hi, w,
                                      t_grid, thermo_cache.CACHE_ROOT, ipd)
    h = thermo_cache._load_and_blend(spec, spec.hcp_csv, p_lo, p_hi, w,
                                     t_grid, thermo_cache.CACHE_ROOT, ipd)
    if p_lo == p_hi:
        note = f"exact cached slice at {fmt_p(p_lo)}"
    else:
        note = f"log-P blend of {fmt_p(p_lo)} and {fmt_p(p_hi)}"
    return nd, h, note


@st.cache_data(show_spinner=False, max_entries=256)
def load_transport(key: str, prop: str, pressure: float, tmin: float,
                   tmax: float, npts: int) -> Optional[Dict[str, np.ndarray]]:
    """Two-branch transport curve served from stored tables only."""
    t_grid = np.linspace(tmin, tmax, int(npts))
    if key == "O":
        res = transport_runner._compute_transport_oxygen(
            prop, t_grid, pressure, on_line=lambda _l: None)
        vals = res.values
    elif key == "Ar":
        vals, _need, exists = transport_runner._cache_lookup(
            prop, pressure, t_grid, ["analytical", "empirical"])
        if not exists:
            return None
    else:
        return None
    return {"T": t_grid, "analytical": np.asarray(vals["analytical"]),
            "empirical": np.asarray(vals["empirical"])}


@st.cache_data(show_spinner=False, max_entries=512)
def load_refs(key: str, prop: str, pressure: float):
    return references.load_references(key, prop, pressure, "all")


# ------------------------------------------------------------ header
st.markdown(f"# ⚡ {APP.name}")
st.markdown(
    f"<div class='pm-tag'>{APP.tagline} · thermodynamic & transport "
    f"properties of thermal plasmas · {APP.author}, K1-MET GmbH</div>",
    unsafe_allow_html=True,
)

with st.expander("ℹ️ What is PlasMix?", expanded=False):
    st.markdown(
        """
**PlasMix** computes the equilibrium properties of thermal plasmas
(Ar, H₂, He, N₂, O₂) from 500 K up to 100 000 K.

* **Thermodynamics** — Gibbs free-energy minimisation with
  ionisation-potential depression (six selectable IPD models); NIST atomic
  levels and molecular partition functions; closed-form cₚ.
* **Transport (Ar)** — 3rd-order Chapman–Enskog (Devoto 1966) with two
  collision-integral branches: *analytical* screened-Coulomb integrals
  vs. *empirical* Devoto (1967) closed form.
* **Transport (O)** — Chapman–Enskog/Devoto with first-principles
  DCS-derived charged-particle collision integrals, empirical backup.
* **Validation** — overlays of minplascalc, Murphy / Boulos tables,
  the Vagnoni–Murphy–Ghedini Ar dataset and the PPFM engine.

This web edition serves results from PlasMix's precomputed tables
(interpolated in T and log-P), so results appear instantly.
        """
    )

# ------------------------------------------------------------ inputs
st.markdown("#### Calculation setup")
# Mode lives outside the form so switching it re-renders the inputs below.
mode = st.radio(
    "Mode", ["Single run", "Pressure sweep", "IPD model sweep"],
    horizontal=True,
    help="Sweep modes overlay several pressures or IPD models.")

with st.form("setup"):
    names = {s.name: s.key for s in SPECIES if s.available}
    picked = st.multiselect("Gas species", list(names), default=["Argon"])

    c1, c2 = st.columns([2, 1])
    if mode == "Pressure sweep":
        sweep_choices = ["100 Pa", "1 kPa", "10 kPa", "1 atm", "1 MPa",
                         "10 MPa", "100 MPa"]
        sweep_pa = {"100 Pa": 100.0, "1 kPa": 1e3, "10 kPa": 1e4,
                    "1 atm": 101_325.0, "1 MPa": 1e6, "10 MPa": 1e7,
                    "100 MPa": 1e8}
        p_pick = c1.multiselect("Pressures", sweep_choices,
                                default=["10 kPa", "1 atm", "1 MPa"])
        pressures = [sweep_pa[p] for p in p_pick]
        c2.markdown("&nbsp;")
    else:
        p_val = c1.number_input("Pressure", min_value=0.0, value=1.0,
                                step=0.5, format="%g")
        p_unit = c2.selectbox("Unit", list(P_UNITS), index=0)
        pressures = [p_val * P_UNITS[p_unit]]

    c3, c4, c5 = st.columns(3)
    tmin = c3.number_input("T min [K]", min_value=T_LO, max_value=T_HI,
                           value=500.0, step=500.0, format="%g")
    tmax = c4.number_input("T max [K]", min_value=T_LO, max_value=T_HI,
                           value=25_000.0, step=1000.0, format="%g")
    npts = c5.number_input("Points", min_value=20, max_value=1000,
                           value=400, step=50)

    ipd_names = [m for m, _ in IPD_MODELS]
    if mode == "IPD model sweep":
        ipds = st.multiselect("IPD models", ipd_names, default=ipd_names)
    else:
        ipd_one = st.selectbox(
            "IPD model (ionisation-potential depression)", ipd_names,
            format_func=lambda m: f"{m} — {dict(IPD_MODELS)[m]}")
        ipds = [ipd_one]

    show_refs = st.toggle("Overlay literature / benchmark references",
                          value=True)
    submitted = st.form_submit_button("▶ Run calculation", type="primary",
                                      width="stretch")

if submitted:
    st.session_state["run"] = dict(
        mode=mode, species=[names[n] for n in picked],
        pressures=pressures, tmin=float(tmin), tmax=float(tmax),
        npts=int(npts), ipds=ipds, refs=show_refs)

run = st.session_state.get("run")
if not run:
    st.info("Choose your gas and conditions, then press **Run calculation**.")
    st.stop()

# ------------------------------------------------------------ validation
errors = []
if not run["species"]:
    errors.append("Pick at least one gas species.")
if not run["pressures"] or min(run["pressures"]) <= 0:
    errors.append("Pressure must be positive.")
if run["tmax"] <= run["tmin"]:
    errors.append("T max must be greater than T min.")
if not run["ipds"]:
    errors.append("Pick at least one IPD model.")
if errors:
    for e in errors:
        st.error(e)
    st.stop()

warn_p = [p for p in run["pressures"] if p < P_LO or p > P_HI]
if warn_p:
    st.warning(f"Pressures outside the tabulated range "
               f"({fmt_p(P_LO)} – {fmt_p(P_HI)}) are clamped to the nearest "
               f"table: {', '.join(fmt_p(p) for p in warn_p)}.")

# ------------------------------------------------------------ compute
cases = []   # dicts: spec, P, ipd, nd, h, note
with st.spinner("Interpolating precomputed tables …"):
    for key in run["species"]:
        for P in run["pressures"]:
            for ipd in run["ipds"]:
                nd, h, note = load_thermo(key, P, ipd, run["tmin"],
                                          run["tmax"], run["npts"])
                if nd is None:
                    st.warning(f"{by_key(key).name}: {note}")
                    continue
                cases.append(dict(spec=by_key(key), P=P, ipd=ipd,
                                  nd=nd, h=h, note=note))
if not cases:
    st.stop()

mode = run["mode"]
multi_species = len(run["species"]) > 1


def case_label(c) -> str:
    if mode == "Pressure sweep":
        return fmt_p(c["P"]) + (f" · {c['spec'].name}" if multi_species
                                else "")
    if mode == "IPD model sweep":
        return c["ipd"] + (f" · {c['spec'].name}" if multi_species else "")
    return c["spec"].name


def case_style(i: int, c) -> dict:
    if mode == "Single run":
        return dict(color=SPECIES_ACCENTS.get(c["spec"].key, "#2E5A87"),
                    dash="solid")
    if mode == "IPD model sweep":
        return dict(color=IPD_COLOURS.get(c["ipd"], "#2E5A87"),
                    dash=DASHES[run["species"].index(c["spec"].key)
                                % len(DASHES)])
    pi = run["pressures"].index(c["P"])
    return dict(color=FIGURE_QUALITATIVE[pi % len(FIGURE_QUALITATIVE)],
                dash=DASHES[run["species"].index(c["spec"].key)
                            % len(DASHES)])


chips = " ".join(
    f"<span class='pm-chip' style='background:{SPECIES_ACCENTS[k]}'>"
    f"{by_key(k).name}</span>" for k in run["species"])
st.markdown(
    f"{chips} &nbsp; <span class='pm-tag'>"
    f"{', '.join(fmt_p(p) for p in run['pressures'])} · "
    f"{run['tmin']:.0f}–{run['tmax']:.0f} K · {run['npts']} pts · "
    f"IPD: {', '.join(run['ipds'])}</span>",
    unsafe_allow_html=True)

transport_species = [k for k in run["species"] if by_key(k).transport]
tab_names = ["📊 Summary", "ρ Density", "h Enthalpy", "cₚ Heat capacity",
             "n Composition"]
if transport_species:
    tab_names += ["μ Viscosity", "κ Thermal cond.", "σ Electrical cond."]
tab_names += ["⬇ Data"]
tabs = st.tabs(tab_names)
tab = dict(zip(tab_names, tabs))

# ------------------------------------------------------------ summary
with tab["📊 Summary"]:
    for c in cases:
        nd, h, spec = c["nd"], c["h"], c["spec"]
        T = nd["T_K"].to_numpy()
        cp = h["Cp_J_kg_K"].to_numpy()
        ne = nd["n_e"].to_numpy() if "n_e" in nd else np.zeros_like(T)
        ions = [col for col in nd.columns
                if col.startswith("n_") and col.endswith("+")
                and nd[col].max() > 1e-6 * max(ne.max(), 1.0)]
        i_cp = int(np.nanargmax(cp))
        st.markdown(f"**{spec.name}** · {fmt_p(c['P'])} · {c['ipd']}  "
                    f"<span class='pm-tag'>({c['note']})</span>",
                    unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("ρ range [kg m⁻³]",
                  f"{nd['rho_kg_m3'].min():.2e} – {nd['rho_kg_m3'].max():.2e}")
        m2.metric(f"Peak cₚ [kJ kg⁻¹ K⁻¹] at {T[i_cp]:,.0f} K",
                  f"{cp[i_cp] / 1e3:.2f}")
        m3.metric("Max nₑ [m⁻³]", f"{ne.max():.2e}")
        m4.metric("Ion stages resolved",
                  f"{len(ions)}: " + ", ".join(ion_label(i)
                                               for i in ions[:6])
                  if ions else "0")
        st.divider()
    st.caption("Peaks in cₚ mark dissociation and successive ionisation "
               "steps; the IPD model shifts where they occur, especially "
               "at high pressure.")

# ------------------------------------------------------------ thermo tabs
def thermo_tab(prop: str, label: str) -> None:
    title, frame, col, scale, ylabel, log_y = THERMO[prop]
    groups: Dict[str, List[dict]]
    if mode == "Single run" or not multi_species:
        groups = {"": cases}
    else:
        groups = {}
        for c in cases:
            groups.setdefault(c["spec"].name, []).append(c)
    for gname, gcases in groups.items():
        fig = base_fig(title + (f" — {gname}" if gname else ""),
                       ylabel, log_y)
        for i, c in enumerate(gcases):
            df = c["nd"] if frame == "nd" else c["h"]
            sty = case_style(i, c)
            fig.add_trace(go.Scatter(
                x=df["T_K"], y=df[col] * scale, name=case_label(c),
                mode="lines", line=dict(width=2.6, **sty),
                hovertemplate="T=%{x:.0f} K<br>%{y:.4g}<extra>"
                              "%{fullData.name}</extra>"))
        if run["refs"]:
            seen = set()
            for c in gcases:
                k = (c["spec"].key, c["P"])
                if k in seen:
                    continue
                seen.add(k)
                sfx = ""
                if multi_species and not gname:
                    sfx = f" ({c['spec'].formula})"
                if mode == "Pressure sweep":
                    sfx += f" @ {fmt_p(c['P'])}"
                add_refs(fig, load_refs(c["spec"].key, prop, c["P"]),
                         run["tmin"], run["tmax"], sfx)
        show(fig)


for prop, label in (("density", "ρ Density"), ("enthalpy", "h Enthalpy"),
                    ("cp", "cₚ Heat capacity")):
    with tab[label]:
        thermo_tab(prop, label)
        if run["refs"]:
            st.caption("Dotted / dash-dot curves with hollow markers are "
                       "references. minplascalc and Murphy/Boulos tables "
                       "exist at ≈100 kPa; Vagnoni–Murphy–Ghedini (Ar) at "
                       "1–100 atm.")

# ------------------------------------------------------------ composition
with tab["n Composition"]:
    if mode == "Single run":
        for c in cases:
            nd, spec = c["nd"], c["spec"]
            fig = base_fig(f"Composition — {spec.name}, {fmt_p(c['P'])}",
                           "nᵢ [m⁻³]", log_y=True)
            cols = [x for x in nd.columns if x.startswith("n_")]
            peak = max(float(nd[x].max()) for x in cols)
            floor = peak * 1e-9
            k = 0
            for x in cols:
                y = nd[x].to_numpy(float)
                if y.max() < floor:
                    continue
                y = np.where(y >= floor, y, np.nan)
                is_e = x == "n_e"
                fig.add_trace(go.Scatter(
                    x=nd["T_K"], y=y, name=ion_label(x), mode="lines",
                    line=dict(width=2.4 if is_e else 2.0,
                              dash="dash" if is_e else "solid",
                              color="#1F2733" if is_e else
                              FIGURE_QUALITATIVE[k % len(FIGURE_QUALITATIVE)]),
                    hovertemplate="T=%{x:.0f} K<br>%{y:.3e} m⁻³<extra>"
                                  "%{fullData.name}</extra>"))
                if not is_e:
                    k += 1
            fig.update_yaxes(range=[np.log10(floor), np.log10(peak) + 0.3])
            if run["refs"]:
                add_refs(fig, load_refs(spec.key, "number_density", c["P"]),
                         run["tmin"], run["tmax"], " (nₑ)")
            show(fig)
    else:
        fig = base_fig("Electron number density nₑ(T)", "nₑ [m⁻³]",
                       log_y=True)
        for i, c in enumerate(cases):
            y = c["nd"]["n_e"].to_numpy(float)
            fig.add_trace(go.Scatter(
                x=c["nd"]["T_K"], y=np.where(y > 0, y, np.nan),
                name=case_label(c), mode="lines",
                line=dict(width=2.4, **case_style(i, c))))
        show(fig)
        st.caption("Sweep modes compare the electron density; switch to "
                   "*Single run* for the full species breakdown.")

# ------------------------------------------------------------ transport
BRANCH_NAMES = {
    "Ar": ("Analytical (screened-Coulomb DCS)", "Empirical (Devoto 1967)"),
    "O":  ("Stored DCS + empirical backup", "Empirical only"),
}
if transport_species:
    t_pressures = run["pressures"]
    for prop, label in (("viscosity", "μ Viscosity"),
                        ("thermal_conductivity", "κ Thermal cond."),
                        ("electrical_conductivity", "σ Electrical cond.")):
        with tab[label]:
            title, sym = TRANSPORT[prop]
            unit = TRANSPORT_UNITS[prop]
            for key in transport_species:
                spec = by_key(key)
                ps = t_pressures if key == "Ar" else [1e5]
                fig = base_fig(f"{title} — {spec.name}", f"{sym} [{unit}]",
                               log_y=(prop == "electrical_conductivity"))
                for pi, P in enumerate(ps):
                    tr = load_transport(key, prop, P, run["tmin"],
                                        run["tmax"], run["npts"])
                    if tr is None:
                        continue
                    sfx = f" @ {fmt_p(P)}" if len(ps) > 1 else ""
                    col = (SPECIES_ACCENTS[key] if len(ps) == 1
                           else FIGURE_QUALITATIVE[pi % 8])
                    ana_name, emp_name = BRANCH_NAMES[key]
                    fig.add_trace(go.Scatter(
                        x=tr["T"], y=tr["analytical"], name=ana_name + sfx,
                        mode="lines", line=dict(color=col, width=2.6)))
                    fig.add_trace(go.Scatter(
                        x=tr["T"], y=tr["empirical"], name=emp_name + sfx,
                        mode="lines",
                        line=dict(color=col if len(ps) > 1 else
                                  BRANCH_STYLES["empirical"]["color"],
                                  width=2.0, dash="dash")))
                    if run["refs"]:
                        add_refs(fig, load_refs(key, prop, P), run["tmin"],
                                 run["tmax"], sfx)
                show(fig)
                if key == "O":
                    st.caption("Oxygen collision-integral and composition "
                               "tables are tabulated at 100 kPa; that curve "
                               "is shown for any requested pressure.")
                if key == "Ar":
                    st.caption("Argon transport tables start at ≈1 170 K; "
                               "below that the curve is left blank.")
            skipped = [by_key(k).name for k in run["species"]
                       if k not in transport_species]
            if skipped:
                st.caption("Transport not yet integrated for: "
                           + ", ".join(skipped) + ".")

# ------------------------------------------------------------ data export
with tab["⬇ Data"]:
    st.markdown("Download the interpolated tables for each case.")
    for c in cases:
        merged = c["nd"].merge(c["h"], on="T_K")
        merged = merged[[x for x in merged.columns
                         if not x.startswith("dE_")]]
        buf = io.StringIO()
        merged.to_csv(buf, index=False)
        fname = (f"plasmix_{c['spec'].folder}_{int(round(c['P']))}Pa_"
                 f"{c['ipd']}.csv")
        st.download_button(f"⬇ {case_label(c)} — {fmt_p(c['P'])}, "
                           f"{c['ipd']}", buf.getvalue(), file_name=fname,
                           mime="text/csv", width="stretch")

# ------------------------------------------------------------ footer
st.divider()
st.caption(
    f"{APP.name} {APP.version} · {APP.author} · K1-MET GmbH.  "
    "Reference data: Ar/Kr/Xe thermophysical properties by A. Vagnoni, "
    "A. B. Murphy et al. (Zenodo 20260747, CC BY 4.0), computed with PPFM; "
    "minplascalc; Murphy (2000, 2001, 2016) and Boulos (2013) tables.")
