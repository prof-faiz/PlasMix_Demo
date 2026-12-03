"""PlasMix Web - the PlasMix plasma toolkit in a browser.

Phone- and desktop-ready, cache-first companion to the Tk desktop GUI
(``plasmix.py``). Every number comes from PlasMix's precomputed tables in
``cache/`` (thermodynamics: 5 gases x 6 IPD models x 26 pressures,
500 K - 100 kK; argon transport: 26 pressures) and the stored oxygen
transport tables, interpolated onto the requested grid exactly like the
desktop app's cache path. No solver runs on the server, so a whole
audience can use it at once.

Look & feel lives in ``ui/style.css`` (the "plasma lab" skin) and
``ui/splash.html`` (the animated title screen).

Run locally:   streamlit run app.py
URL switches:  ?view=mobile | ?view=desktop   (force a layout)
               ?skip=1                         (skip the title screen)

Author: Mohammad Faiz Khan  ·  K1-MET GmbH
"""
from __future__ import annotations

import io
import json
import os
import re
import zipfile
from html import escape
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

import references
import thermo_cache
import transport_runner
from plasmix_tokens import APP
from species import SPECIES, TRANSPORT_UNITS, by_key

HERE = Path(__file__).resolve().parent
UI = HERE / "ui"

st.set_page_config(
    page_title="PlasMix · what a gas becomes at 100 000 K",
    page_icon=str(HERE / "static" / "favicon.png"),
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ================================================================ constants
T_LO, T_HI = 500, 100_000              # thermo cache grid [K]
P_LO, P_HI = 10.0, 1.0e8               # thermo cache pressures [Pa]
IPD_MODELS = {
    "Stewart-Pyatt": "Stewart & Pyatt 1966",
    "Debye-Huckel":  "classical screening, 1923",
    "Ebeling":       "Debye–Hückel + Kelbg floor",
    "Ion-Sphere":    "Zimmermann–More 1980",
    "Ecker-Kroll":   "modified EK (Preston 2013)",
    "Zaghloul":      "Stewart–Pyatt + Kelbg floor",
}
P_UNITS = {"atm": 101_325.0, "bar": 1e5, "kPa": 1e3, "Pa": 1.0, "MPa": 1e6}
SWEEP_P = {"100 Pa": 100.0, "1 kPa": 1e3, "10 kPa": 1e4, "1 atm": 101_325.0,
           "1 MPa": 1e6, "10 MPa": 1e7, "100 MPa": 1e8}
MODES = ["Gases", "Pressures", "IPD models"]
NAMES = {s.name: s.key for s in SPECIES if s.available}

# Each gas glows in (a luminous take on) its own discharge colour.
GLOW = {"Ar": "#A391FF", "H": "#FF6B8E", "He": "#FFC15E", "N": "#6FA8FF",
        "O": "#4BE0A4"}
# Palette for sweeps / composition that reads well on the dark canvas.
PAL = ["#FF7A45", "#6EE7FF", "#FFC15E", "#A391FF", "#4BE0A4", "#FF6B8E",
       "#6FA8FF", "#E8E3D9"]
IPD_COL = dict(zip(IPD_MODELS, ["#FF7A45", "#6EE7FF", "#4BE0A4", "#A391FF",
                                "#FFC15E", "#FF6B8E"]))
REF_STYLE = {  # style -> (colour, dash, hollow marker)
    "minplascalc":       ("#AEB8C6", "dot", "triangle-up-open"),
    "author":            ("#F2C48D", "dashdot", "triangle-down-open"),
    "cross_fade":        ("#8FE3BD", "longdashdot", "square-open"),
    "cross_fade_phenom": ("#5FB89A", "dot", "pentagon-open"),
    "ppfm":              ("#E0A6FF", "dash", "diamond-open"),
}
DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]
BRANCH = {"Ar": ("analytical", "empirical"),
          "O": ("stored DCS", "empirical only")}

# Visible emission lines (nm, relative intensity): each gas's fingerprint.
EMISSION = {
    "H":  [(656.3, 1), (486.1, .45), (434.0, .25), (410.2, .15)],
    "He": [(587.6, 1), (667.8, .45), (706.5, .4), (501.6, .4), (492.2, .2),
           (471.3, .2), (447.1, .55), (402.6, .2)],
    "Ar": [(696.5, .7), (706.7, .6), (738.4, .6), (750.4, 1), (763.5, .9),
           (714.7, .3), (727.3, .4), (415.9, .35), (420.1, .4), (427.2, .25),
           (451.1, .2), (488.0, .3), (476.5, .25), (434.8, .25)],
    "N":  [(391.4, 1), (427.8, .6), (399.8, .5), (405.9, .45), (380.5, .4),
           (470.9, .3), (575.5, .2), (661.0, .3), (654.5, .25), (746.8, .45),
           (744.2, .3)],
    "O":  [(777.4, 1), (557.7, .6), (630.0, .55), (615.8, .3), (636.4, .2),
           (533.0, .25), (436.8, .25), (645.6, .2), (700.2, .2), (715.7, .2)],
}

THERMO = {
    # key: (title, frame, column, scale, symbol, unit, log_y, story)
    "density": ("Mass density", "nd", "rho_kg_m3", 1.0, "ρ", "kg m⁻³", True,
                "Hot gas thins out. Watch for the shoulders: each one is a "
                "molecule splitting or an atom losing an electron, which "
                "adds particles without adding mass."),
    "enthalpy": ("Specific enthalpy", "h", "H_J_kg", 1e-6, "h", "MJ kg⁻¹",
                 False,
                 "How much energy each kilogram is holding. The steep climbs "
                 "are where the gas spends energy breaking bonds and "
                 "stripping electrons instead of just getting hotter."),
    "cp": ("Heat capacity", "h", "Cp_J_kg_K", 1.0, "cₚ", "J kg⁻¹ K⁻¹", False,
           "The most revealing curve here. Every peak is a reaction soaking "
           "up heat: first dissociation (for H₂, N₂, O₂), then the 1st, 2nd "
           "… ionisation."),
}
TRANSPORT = {
    "viscosity": ("Viscosity", "μ",
                  "Rises like any hot gas, then collapses once ions appear: "
                  "long-range Coulomb collisions are very good at killing "
                  "momentum."),
    "thermal_conductivity": ("Thermal conductivity", "κ",
                             "Spikes wherever dissociation or ionisation "
                             "happens: particles carry reaction energy as "
                             "well as heat."),
    "electrical_conductivity": ("Electrical conductivity", "σ",
                                "Zero until thermal ionisation sets in, "
                                "then climbs by many orders of magnitude "
                                "as free electrons appear."),
}
PROPS = {"Heat capacity": "cp", "Density": "density", "Enthalpy": "enthalpy",
         "Composition": "comp", "Viscosity": "viscosity",
         "Thermal cond.": "thermal_conductivity",
         "Electrical cond.": "electrical_conductivity"}

SANS = "Alegreya Sans, system-ui, sans-serif"
MONO = "JetBrains Mono, Consolas, monospace"
HAND = "Caveat, cursive"


# ================================================================ device
def _detect_mobile() -> bool:
    forced = st.query_params.get("view")
    if forced in ("mobile", "desktop"):
        return forced == "mobile"
    try:
        ua = (st.context.headers.get("User-Agent") or "").lower()
    except Exception:  # noqa: BLE001 - bare mode / tests
        ua = ""
    return any(k in ua for k in ("mobi", "android", "iphone", "ipad", "ipod"))


MOBILE = _detect_mobile()


# ================================================================ styles
def css() -> str:
    base = (UI / "style.css").read_text(encoding="utf-8")
    # every gas pill wears its own emission colour (order = registry order)
    pills = "".join(
        f'[class*="species"] [data-testid="stButtonGroup"] button:nth-of-type'
        f'({i + 1}){{--gc:{GLOW[s.key]};}}'
        for i, s in enumerate(s for s in SPECIES if s.available))
    return f"<style>{base}{pills}</style>"


st.markdown(css(), unsafe_allow_html=True)


# ================================================================ helpers
_SUP = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")
_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def sci(x: float, digits: int = 2) -> str:
    if x is None or not np.isfinite(x):
        return "—"
    if x == 0:
        return "0"
    if 1e-2 <= abs(x) < 1e4:
        return f"{x:.3g}"
    e = int(np.floor(np.log10(abs(x))))
    return f"{x / 10 ** e:.{digits}f}×10{str(e).translate(_SUP)}"


def sci_html(x: float, digits: int = 2) -> str:
    """Like sci() but with a real <sup> so monospace fonts render it."""
    if x is None or not np.isfinite(x) or x == 0 or 1e-2 <= abs(x) < 1e4:
        return sci(x, digits)
    e = int(np.floor(np.log10(abs(x))))
    return f"{x / 10 ** e:.{digits}f}×10<sup>{e}</sup>"


def fmt_p(pa: float) -> str:
    if abs(pa - 101_325.0) / 101_325.0 < 1e-3:
        return "1 atm"
    if pa >= 1e6:
        return f"{pa / 1e6:.3g} MPa"
    if pa >= 1e3:
        return f"{pa / 1e3:.3g} kPa"
    return f"{pa:.3g} Pa"


def fmt_t(t: float) -> str:
    return f"{t:,.0f}".replace(",", " ") + " K"


def ion_label(col: str) -> str:
    """'n_Ar2+' -> 'Ar²⁺', 'n_N2' -> 'N₂', 'n_e' -> 'e⁻'."""
    name = col[2:] if col.startswith("n_") else col
    if name == "e":
        return "e⁻"
    if name.endswith("+"):
        core, digits = name.rstrip("+"), ""
        while core and core[-1].isdigit():
            digits, core = core[-1] + digits, core[:-1]
        return core + (digits + "+").translate(_SUP)
    return name.translate(_SUB)


def ordinal(n: int) -> str:
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(n, f"{n}th")


def wl_rgb(wl: float) -> str:
    """Wavelength (nm) -> CSS colour of that spectral line."""
    if wl < 440:
        r, g, b = -(wl - 440) / 60, 0.0, 1.0
    elif wl < 490:
        r, g, b = 0.0, (wl - 440) / 50, 1.0
    elif wl < 510:
        r, g, b = 0.0, 1.0, -(wl - 510) / 20
    elif wl < 580:
        r, g, b = (wl - 510) / 70, 1.0, 0.0
    elif wl < 645:
        r, g, b = 1.0, -(wl - 645) / 65, 0.0
    else:
        r, g, b = 1.0, 0.0, 0.0
    f = (0.35 + 0.65 * (wl - 380) / 40 if wl < 420 else
         0.35 + 0.65 * (780 - wl) / 80 if wl > 700 else 1.0)
    return "#%02x%02x%02x" % tuple(int(255 * max(c * f, 0) ** 0.8)
                                   for c in (r, g, b))


def spectrum_svg(key: str) -> str:
    bars = "".join(
        f'<rect x="{wl - 382:.1f}" y="0" width="5.8" height="16" '
        f'fill="{wl_rgb(wl)}" opacity="{0.14 * i:.2f}"/>'
        f'<rect x="{wl - 380:.1f}" y="0" width="1.8" height="16" '
        f'fill="{wl_rgb(wl)}" opacity="{0.35 + 0.65 * i:.2f}"/>'
        for wl, i in EMISSION.get(key, []))
    return (f'<svg class="spec" viewBox="0 0 400 16" '
            f'preserveAspectRatio="none">{bars}</svg>'
            f'<div class="spec-l"><span>380 nm</span>'
            f'<span>emission fingerprint</span><span>780 nm</span></div>')


@st.cache_data(show_spinner=False)
def qr_svg(url: str, dark: str = "#0F141B") -> str:
    import qrcode
    import qrcode.image.svg
    img = qrcode.make(url, image_factory=qrcode.image.svg.SvgPathImage,
                      border=1)
    svg = img.to_string(encoding="unicode")
    svg = re.sub(r'<\?xml[^>]*\?>', "", svg)
    svg = re.sub(r'\s(width|height)="[^"]*"', "", svg, count=2)
    return svg.replace('fill="#000000"', f'fill="{dark}"')


def public_url() -> str:
    url = os.environ.get("PLASMIX_PUBLIC_URL", "")
    if not url:
        try:
            url = st.context.url or ""
        except Exception:  # noqa: BLE001
            url = ""
    return url.split("?")[0]


# ================================================================ data layer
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
    note = (f"exact table at {fmt_p(p_lo)}" if p_lo == p_hi else
            f"blended from the {fmt_p(p_lo)} and {fmt_p(p_hi)} tables")
    return nd, h, note


@st.cache_data(show_spinner=False, max_entries=256)
def load_transport(key: str, prop: str, pressure: float, tmin: float,
                   tmax: float, npts: int) -> Optional[Dict[str, np.ndarray]]:
    """Two-branch transport curve served from stored tables only."""
    t_grid = np.linspace(tmin, tmax, int(npts))
    if key == "O":
        vals = transport_runner._compute_transport_oxygen(
            prop, t_grid, pressure, on_line=lambda _l: None).values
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


def ionised_fraction(nd: pd.DataFrame) -> np.ndarray:
    ne = nd["n_e"].to_numpy(float) if "n_e" in nd else np.zeros(len(nd))
    heavy = sum(nd[x].to_numpy(float) for x in nd.columns
                if x.startswith("n_") and x != "n_e")
    return ne / np.maximum(ne + heavy, 1e-300)


# ================================================================ title screen
DEFAULT_RUN = dict(mode="Gases", species=["Ar"], pressures=[101_325.0],
                   p_val=1.0, p_unit="atm",
                   p_sweep=["10 kPa", "1 atm", "1 MPa"],
                   tmin=500, tmax=25_000, npts=400,
                   ipds=["Stewart-Pyatt"], refs=True)


def splash_html() -> str:
    nd, _h, _n = load_thermo("Ar", 101_325.0, "Stewart-Pyatt", 500.0,
                             30_000.0, 160)
    x = ionised_fraction(nd)
    curve = [[round(float(t), 1), round(float(v), 5)]
             for t, v in zip(nd["T_K"], x)]
    lines = [[wl_rgb(wl), wl, i] for wl, i in EMISSION["Ar"]]
    return ((UI / "splash.html").read_text(encoding="utf-8")
            .replace("__CURVE__", json.dumps(curve))
            .replace("__LINES__", json.dumps(lines)))


def title_screen() -> None:
    with st.container(key="splash_bg"):
        components.html(splash_html(), height=10)
    with st.container(key="splash_fg"):
        hint = ("touch the screen to stir them" if MOBILE else
                "move your cursor through them")
        st.markdown(
            "<div class='sp-eyebrow'>K1-MET · Plasma Bulk</div>"
            "<div class='sp-title'>Plas<em>Mix</em></div>"
            "<div class='sp-tag'>What does a gas become at "
            "100&#8239;000 kelvin?</div>"
            "<div class='sp-lede'>Heat <b>argon, hydrogen, helium, nitrogen "
            "or oxygen</b> past the point where molecules fall apart and "
            "electrons break free. PlasMix follows every step: density, "
            "heat capacity, composition, viscosity and conductivity, from "
            "500 K all the way to 100 000 K.</div>",
            unsafe_allow_html=True)
        if st.button("Turn up the heat", key="enter",
                     icon=":material/local_fire_department:"):
            st.session_state["entered"] = True
            st.rerun()
        st.markdown(
            "<div class='sp-hint'>those glowing dots are argon at 1 atm, "
            f"ionising exactly as PlasMix computes it. <span>{hint}</span>"
            "</div>", unsafe_allow_html=True)
    qr = ""
    if not MOBILE and public_url():
        qr = (f"<div class='sp-qr'><div class='tile'>"
              f"{qr_svg(public_url())}</div>"
              f"<div class='cap'>follow along on your phone</div></div>")
    st.markdown(f"{qr}<div class='sp-foot'>{escape(APP.author)} · "
                f"K1-MET GmbH</div>", unsafe_allow_html=True)


if (not st.session_state.get("entered")
        and st.query_params.get("skip") != "1"):
    title_screen()
    st.stop()


# ================================================================ controls
def section(num: str, title: str) -> None:
    st.markdown(f"<div class='dk-s'><i>{num}</i>{title}</div>",
                unsafe_allow_html=True)


def controls(prefix: str, d: dict) -> dict:
    """The control deck. Returns a run description."""
    mode = st.segmented_control(
        "Compare", MODES, default=d["mode"], key=f"{prefix}mode",
        width="stretch",
        help="Gases: overlay the selected gases. Pressures / IPD models: "
             "overlay several pressures or ionisation-potential-depression "
             "models.") or MODES[0]

    section("01", "Gas")
    names = st.pills("Gases", list(NAMES), selection_mode="multi",
                     default=[by_key(k).name for k in d["species"]],
                     key=f"{prefix}species", label_visibility="collapsed")

    section("02", "Pressure")
    p_val, p_unit, p_sweep = d["p_val"], d["p_unit"], d["p_sweep"]
    if mode == "Pressures":
        p_sweep = st.pills("Pressures", list(SWEEP_P), selection_mode="multi",
                           default=d["p_sweep"], key=f"{prefix}psweep",
                           label_visibility="collapsed") or []
        pressures = [SWEEP_P[p] for p in p_sweep]
    else:
        c1, c2 = st.columns([3, 2], gap="small")
        p_val = c1.number_input("Pressure", min_value=0.0, value=d["p_val"],
                                step=0.5, format="%g", key=f"{prefix}p",
                                label_visibility="collapsed")
        p_unit = c2.selectbox("Unit", list(P_UNITS),
                              index=list(P_UNITS).index(d["p_unit"]),
                              key=f"{prefix}unit",
                              label_visibility="collapsed")
        pressures = [p_val * P_UNITS[p_unit]]

    section("03", "Temperature")
    t_rng = st.slider("Temperature range", T_LO, T_HI,
                      (int(d["tmin"]), int(d["tmax"])), step=500,
                      format="%d K", key=f"{prefix}t",
                      label_visibility="collapsed")

    section("04", "Physics")
    if mode == "IPD models":
        ipds = st.pills("IPD models", list(IPD_MODELS),
                        selection_mode="multi",
                        default=(d["ipds"] if len(d["ipds"]) > 1
                                 else list(IPD_MODELS)),
                        key=f"{prefix}ipds") or []
    else:
        ipds = [st.selectbox(
            "Ionisation-potential depression", list(IPD_MODELS),
            index=list(IPD_MODELS).index(d["ipds"][0]),
            key=f"{prefix}ipd",
            format_func=lambda m: f"{m}  ·  {IPD_MODELS[m]}")]
    npts = st.select_slider("Resolution", [100, 200, 400, 800],
                            value=d["npts"], key=f"{prefix}n",
                            format_func=lambda n: f"{n} points")
    refs = st.toggle("Overlay literature & benchmark data", value=d["refs"],
                     key=f"{prefix}refs")
    return dict(mode=mode, species=[NAMES[n] for n in (names or [])],
                pressures=pressures, p_val=p_val, p_unit=p_unit,
                p_sweep=list(p_sweep), tmin=int(t_rng[0]), tmax=int(t_rng[1]),
                npts=int(npts), ipds=list(ipds), refs=bool(refs))


@st.dialog("Tune the experiment", width="large")
def tune_dialog() -> None:
    new = controls("m_", st.session_state.get("run", DEFAULT_RUN))
    if st.button("Show me", type="primary", key="apply", width="stretch",
                 icon=":material/arrow_forward:"):
        st.session_state["run"] = new
        st.rerun()


# ================================================================ charts
def new_fig(ylabel: str, log_y: bool = False) -> go.Figure:
    axis = dict(showline=False, zeroline=False,
                gridcolor="rgba(255,255,255,.06)", ticks="",
                tickfont=dict(family=MONO, size=11, color="#7F8B9B"),
                title_font=dict(family=SANS, size=14, color="#B7C1CE"),
                fixedrange=MOBILE, automargin=True)
    fig = go.Figure()
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=SANS, color="#ECEFF3", size=13),
        hovermode="closest" if MOBILE else "x unified",
        hoverlabel=dict(bgcolor="#151C26", bordercolor="#2B3544",
                        font=dict(family=SANS, size=13, color="#ECEFF3")),
        xaxis=dict(title="temperature  T  [K]", **axis),
        yaxis=dict(title=ylabel, type="log" if log_y else "linear",
                   exponentformat="power", **axis),
        dragmode=False if MOBILE else "zoom",
        modebar=dict(bgcolor="rgba(0,0,0,0)", color="#566172",
                     activecolor="#FF7A45"),
        transition=dict(duration=450, easing="cubic-in-out"),
    )
    if not MOBILE:
        fig.update_xaxes(showspikes=True, spikemode="across",
                         spikecolor="rgba(255,255,255,.25)", spikethickness=1,
                         spikedash="dot")
    return fig


def add_line(fig, x, y, name, color, dash="solid", width=2.5, unit="",
             glow=True) -> None:
    if glow and dash == "solid":
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", hoverinfo="skip",
                                 showlegend=False,
                                 line=dict(color=color, width=width + 7),
                                 opacity=0.13))
    fig.add_trace(go.Scatter(
        x=x, y=y, name=name, mode="lines",
        line=dict(color=color, dash=dash, width=width),
        hovertemplate=(f"%{{y:.4g}} {unit}<extra>{escape(name)}</extra>"
                       if not MOBILE else
                       f"<b>{escape(name)}</b><br>%{{x:,.0f}} K · "
                       f"%{{y:.4g}} {unit}<extra></extra>")))


def add_refs(fig, curves, tmin, tmax, suffix="", unit="") -> List[str]:
    used = []
    for c in curves:
        m = (c.T >= tmin) & (c.T <= tmax) & np.isfinite(c.y)
        n = int(m.sum())
        if n < 2:
            continue
        col, dash, sym = REF_STYLE.get(c.style, ("#AEB8C6", "dot",
                                                 "circle-open"))
        name = f"{c.label}{suffix}"
        used.append(c.label)
        fig.add_trace(go.Scatter(
            x=c.T[m], y=c.y[m], name=name, mode="lines+markers",
            opacity=0.85, line=dict(color=col, dash=dash, width=1.3),
            marker=dict(symbol=sym, size=6, color=col,
                        line=dict(width=1.1, color=col),
                        maxdisplayed=min(n, 30)),
            hovertemplate=(f"%{{y:.4g}} {unit}<extra>{escape(name)}</extra>"
                           if not MOBILE else
                           f"<b>{escape(name)}</b><br>%{{x:,.0f}} K · "
                           f"%{{y:.4g}} {unit}<extra></extra>")))
    return used


def annotate_cp(fig, T: np.ndarray, cp: np.ndarray, key: str,
                color: str) -> None:
    """Hand-written notes on the cₚ peaks: dissociation / n-th ionisation."""
    y = np.asarray(cp, float)
    n = len(y)
    if n < 5:
        return
    peaks = []
    for i in range(1, n - 1):
        if not (y[i] >= y[i - 1] and y[i] > y[i + 1]):
            continue
        prom = y[i] - max(y[:i].min(), y[i + 1:].min())
        if prom > 0.18 * y[i] and y[i] > 0.06 * np.nanmax(y):
            peaks.append(i)
    molecular = key in ("H", "N", "O")
    stage = 0
    for j, i in enumerate(peaks[:4]):
        if molecular and j == 0 and T[i] < 9000:
            text = "dissociation"
        else:
            stage += 1
            text = f"{ordinal(stage)} ionisation"
        fig.add_annotation(
            x=T[i], y=y[i], text=text, showarrow=True, arrowhead=0,
            arrowwidth=1.2, arrowcolor=color, ax=34, ay=-34,
            font=dict(family=HAND, size=16 if MOBILE else 19, color=color),
            xanchor="left", yanchor="bottom")


def show(fig: go.Figure) -> None:
    n = sum(1 for t in fig.data if t.showlegend is not False)
    if fig.layout.yaxis.type != "log":
        ymax = max((np.nanmax(np.abs(np.asarray(t.y, float)))
                    for t in fig.data if t.y is not None
                    and np.isfinite(np.asarray(t.y, float)).any()),
                   default=1.0)
        if 1e-2 <= ymax < 1e6:
            fig.update_yaxes(exponentformat="none", separatethousands=True)
    if MOBILE:
        legend_px = 22 * n + 12
        fig.update_layout(
            height=340 + legend_px,
            margin=dict(l=4, r=8, t=26, b=legend_px + 6),
            legend=dict(orientation="h", yref="container", y=0.0,
                        yanchor="bottom", xanchor="left", x=0.0,
                        font=dict(size=12.5, color="#B7C1CE"), itemwidth=30))
    else:
        fig.update_layout(
            height=max(520, 150 + 24 * n),
            margin=dict(l=8, r=8, t=30, b=8),
            legend=dict(orientation="v", x=1.01, xanchor="left", y=1.0,
                        yanchor="top", font=dict(size=13, color="#B7C1CE"),
                        bgcolor="rgba(0,0,0,0)", itemclick="toggle",
                        itemdoubleclick="toggleothers"))
    st.plotly_chart(fig, width="stretch", key="main_chart",
                    config={"displaylogo": False, "scrollZoom": False,
                            "displayModeBar": "hover" if not MOBILE else False,
                            "modeBarButtonsToRemove": [
                                "lasso2d", "select2d", "autoScale2d"],
                            "toImageButtonOptions": {"format": "png",
                                                     "scale": 3,
                                                     "filename": "plasmix"}})


# ================================================================ page frame
if MOBILE:
    st.markdown("<div class='pm-top'><div class='pm-mark'>Plas<em>Mix</em>"
                "</div><div class='pm-by'>plasma properties<br>500 K → "
                "100 000 K</div></div>", unsafe_allow_html=True)
    st.write("")
    run = st.session_state.get("run", DEFAULT_RUN)
    results_area = st.container()
else:
    top_l, top_r = st.columns([6, 1.3], vertical_alignment="center")
    top_l.markdown(
        "<div class='pm-top'><div class='pm-mark'>Plas<em>Mix</em></div>"
        f"<div class='pm-by'>{escape(APP.tagline)}<br>"
        f"{escape(APP.author)} · K1-MET GmbH</div></div>",
        unsafe_allow_html=True)
    url = public_url()
    if url:
        with top_r.container(key="qr_pop"), st.popover(
                "Open on phone", icon=":material/smartphone:",
                width="stretch"):
            st.markdown(f"<div style='background:#F6F3EE;border-radius:14px;"
                        f"padding:12px'>{qr_svg(url)}</div>"
                        f"<div class='cc-n' style='text-align:center;"
                        f"margin-top:.5rem'>{escape(url)}</div>",
                        unsafe_allow_html=True)
    st.write("")
    left, results_area = st.columns([1, 2.75], gap="large")
    with left:
        with st.container(key="deck"):
            st.markdown("<div class='dk-h'><b>Control deck</b>"
                        "<span>changes apply instantly</span></div>",
                        unsafe_allow_html=True)
            st.session_state["run"] = controls("d_", DEFAULT_RUN)
    run = st.session_state["run"]


# ================================================================ results
def render_results() -> None:
    problems = []
    if not run["species"]:
        problems.append("Pick at least one gas to get started.")
    if not run["pressures"] or min(run["pressures"]) <= 0:
        problems.append("Pressure needs to be above zero.")
    if run["tmax"] <= run["tmin"]:
        problems.append("The temperature range is empty.")
    if not run["ipds"]:
        problems.append("Pick at least one IPD model.")
    if problems:
        for p in problems:
            st.info(p, icon=":material/info:")
        return
    outside = [p for p in run["pressures"] if p < P_LO or p > P_HI]
    if outside:
        st.warning(f"PlasMix's tables span {fmt_p(P_LO)} – {fmt_p(P_HI)}; "
                   f"using the nearest table for "
                   f"{', '.join(fmt_p(p) for p in outside)}.",
                   icon=":material/info:")

    cases = []
    for key in run["species"]:
        for P in run["pressures"]:
            for ipd in run["ipds"]:
                nd, h, note = load_thermo(key, P, ipd, float(run["tmin"]),
                                          float(run["tmax"]), run["npts"])
                if nd is not None:
                    cases.append(dict(spec=by_key(key), P=P, ipd=ipd, nd=nd,
                                      h=h, note=note))
    if not cases:
        st.info("Nothing to show for this combination.")
        return

    mode = run["mode"]
    multi = len(run["species"]) > 1

    def label(c) -> str:
        sp = f" · {c['spec'].formula}" if multi else ""
        if mode == "Pressures":
            return fmt_p(c["P"]) + sp
        if mode == "IPD models":
            return c["ipd"] + sp
        return c["spec"].name

    def style(c) -> dict:
        si = run["species"].index(c["spec"].key)
        if mode == "Gases":
            return dict(color=GLOW[c["spec"].key], dash="solid")
        if mode == "IPD models":
            return dict(color=IPD_COL[c["ipd"]],
                        dash=DASHES[si % len(DASHES)])
        pi = run["pressures"].index(c["P"])
        return dict(color=PAL[pi % len(PAL)], dash=DASHES[si % len(DASHES)])

    # ---------------------------------------------------- context strip
    chips = "".join(f"<span class='chip' style='--gc:{GLOW[k]}'><i></i>"
                    f"{escape(by_key(k).name)}</span>" for k in run["species"])
    ipd_txt = (run["ipds"][0] if len(run["ipds"]) == 1
               else f"{len(run['ipds'])} IPD models")
    meta = (f"{' · '.join(fmt_p(p) for p in run['pressures'])}  ·  "
            f"{fmt_t(run['tmin'])} → {fmt_t(run['tmax'])}  ·  {ipd_txt}")
    st.markdown(f"<div class='rs-head'>{chips}<span class='meta'>"
                f"{escape(meta)}</span></div>", unsafe_allow_html=True)

    # ---------------------------------------------------- readouts
    stats = []
    for c in cases:
        nd, h = c["nd"], c["h"]
        T = nd["T_K"].to_numpy(float)
        cp = h["Cp_J_kg_K"].to_numpy(float)
        ne = nd["n_e"].to_numpy(float) if "n_e" in nd else np.zeros_like(T)
        xe = ionised_fraction(nd)
        onset = T[np.argmax(xe >= 0.01)] if (xe >= 0.01).any() else None
        ions = [x for x in nd.columns if x.startswith("n_") and
                x.endswith("+") and nd[x].max() > 1e-6 * max(ne.max(), 1.0)]
        i_cp, i_ne = int(np.nanargmax(cp)), int(np.nanargmax(ne))
        stats.append(dict(c=c, cp=cp[i_cp], t_cp=T[i_cp], ne=ne[i_ne],
                          t_ne=T[i_ne], onset=onset, ions=ions))

    if mode == "Gases":
        cards = []
        for k, s in enumerate(stats):
            spec = s["c"]["spec"]
            kv = [
                ("peak cₚ", f"{s['cp'] / 1e3:.2f}",
                 f"kJ/kg·K at {fmt_t(s['t_cp'])}"),
                ("1 % ionised", fmt_t(s["onset"]) if s["onset"] else "—",
                 "electron mole fraction"),
                ("max nₑ", sci_html(s["ne"]), f"m⁻³ at {fmt_t(s['t_ne'])}"),
                ("ion stages", str(len(s["ions"])),
                 " ".join(ion_label(i) for i in s["ions"][:5]) or "none yet"),
            ]
            body = "".join(f"<div><small>{a}</small><strong>{b}</strong>"
                           f"<em>{c}</em></div>" for a, b, c in kv)
            cards.append(
                f"<div class='ro a-rise d{min(k + 1, 6)}' "
                f"style='--gc:{GLOW[spec.key]}'><div class='ro-h'>"
                f"<b>{escape(spec.name)}</b><span>{fmt_p(s['c']['P'])}<br>"
                f"{escape(s['c']['ipd'])}</span></div>{spectrum_svg(spec.key)}"
                f"<div class='ro-k'>{body}</div></div>")
        st.markdown(f"<div class='ro-grid'>{''.join(cards)}</div>",
                    unsafe_allow_html=True)
    else:
        def row(s) -> str:
            at = (fmt_t(s["t_cp"]) if not MOBILE
                  else f"{s['t_cp'] / 1e3:.1f} kK")
            onset = fmt_t(s["onset"]) if s["onset"] else "—"
            return (f"<tr><td style='--gc:{style(s['c'])['color']}'><i></i>"
                    f"{escape(label(s['c']))}</td><td>{s['cp'] / 1e3:.2f}</td>"
                    f"<td>{at}</td><td>{onset}</td><td>{sci_html(s['ne'], 1)}</td>"
                    "</tr>")
        st.markdown(
            "<table class='cmp'><tr><th>case</th><th>peak cₚ kJ/kg·K</th>"
            "<th>at</th><th>1 % ionised</th><th>max nₑ m⁻³</th></tr>"
            f"{''.join(row(s) for s in stats)}</table>",
            unsafe_allow_html=True)

    # ---------------------------------------------------- property switch
    tspecies = [k for k in run["species"] if by_key(k).transport]
    options = [p for p in PROPS
               if PROPS[p] in ("cp", "density", "enthalpy", "comp")
               or tspecies]
    choice = st.pills("Property", options, default="Heat capacity",
                      key="prop", label_visibility="collapsed")
    if choice not in options:
        choice = "Heat capacity"
    prop = PROPS[choice]

    with st.container(key="chartcard"):
        if prop in THERMO:
            render_thermo(prop, cases, label, style, multi)
        elif prop == "comp":
            render_comp(cases, label, style)
        else:
            render_transport(prop, tspecies)
        render_downloads(cases)


def render_thermo(prop, cases, label, style, multi) -> None:
    title, frame, col, scale, sym, unit, log_y, story = THERMO[prop]
    st.markdown(f"<div class='cc-t'>{title} {sym}(T)<sup>{unit}</sup></div>"
                f"<div class='cc-s'>{story}</div>", unsafe_allow_html=True)
    fig = new_fig(f"{sym}  [{unit}]", log_y)
    for c in cases:
        df = c["nd"] if frame == "nd" else c["h"]
        add_line(fig, df["T_K"], df[col] * scale, label(c), unit=unit,
                 glow=len(cases) <= 6, **style(c))
    if prop == "cp" and run["mode"] == "Gases" and len(cases) <= 2:
        for c in cases:
            annotate_cp(fig, c["h"]["T_K"].to_numpy(float),
                        c["h"]["Cp_J_kg_K"].to_numpy(float),
                        c["spec"].key, GLOW[c["spec"].key])
    used = []
    if run["refs"]:
        seen = set()
        for c in cases:
            k = (c["spec"].key, c["P"])
            if k in seen:
                continue
            seen.add(k)
            sfx = f" ({c['spec'].formula})" if multi else ""
            if run["mode"] == "Pressures":
                sfx += f" @ {fmt_p(c['P'])}"
            used += add_refs(fig, load_refs(c["spec"].key, prop, c["P"]),
                             run["tmin"], run["tmax"], sfx, unit)
    show(fig)
    ref_note(used)


def ref_note(used: List[str]) -> None:
    if used:
        st.markdown("<div class='cc-n'>Faint curves with hollow markers are "
                    f"published data: <b>{escape(', '.join(sorted(set(used))))}"
                    "</b>.</div>", unsafe_allow_html=True)
    elif run["refs"]:
        st.markdown("<div class='cc-n'>No published reference covers these "
                    "conditions. minplascalc and Murphy/Boulos tables exist "
                    "near 100 kPa; the Ar dataset spans 1–100 atm.</div>",
                    unsafe_allow_html=True)


def render_comp(cases, label, style) -> None:
    if run["mode"] == "Gases":
        names = [c["spec"].name for c in cases]
        pick = names[0]
        if len(cases) > 1:
            pick = st.segmented_control(
                "Gas", names, default=names[0], key="comp_gas",
                label_visibility="collapsed") or names[0]
            if pick not in names:
                pick = names[0]
        c = cases[names.index(pick)]
        nd, spec = c["nd"], c["spec"]
        st.markdown(f"<div class='cc-t'>What {escape(spec.name.lower())} is "
                    f"made of<sup>m⁻³</sup></div><div class='cc-s'>Number "
                    "density of every species. Molecules split, atoms lose "
                    "electrons one at a time; the dashed cyan line is the "
                    "free electrons.</div>", unsafe_allow_html=True)
        fig = new_fig("nᵢ  [m⁻³]", log_y=True)
        cols = [x for x in nd.columns if x.startswith("n_")]
        peak = max(float(nd[x].max()) for x in cols)
        floor = peak * 1e-9
        colours = [GLOW[spec.key]] + [p for p in PAL if p != GLOW[spec.key]]
        k = 0
        for x in cols:
            y = nd[x].to_numpy(float)
            if y.max() < floor:
                continue
            y = np.where(y >= floor, y, np.nan)
            if x == "n_e":
                add_line(fig, nd["T_K"], y, "e⁻", "#6EE7FF", dash="dash",
                         width=2.4, unit="m⁻³")
            else:
                add_line(fig, nd["T_K"], y, ion_label(x),
                         colours[k % len(colours)], width=2.2, unit="m⁻³")
                k += 1
        fig.update_yaxes(range=[np.log10(floor), np.log10(peak) + 0.3])
        used = (add_refs(fig, load_refs(spec.key, "number_density", c["P"]),
                         run["tmin"], run["tmax"], " (e⁻)", "m⁻³")
                if run["refs"] else [])
        show(fig)
        ref_note(used)
    else:
        st.markdown("<div class='cc-t'>Free electrons nₑ(T)<sup>m⁻³</sup>"
                    "</div><div class='cc-s'>How many electrons have broken "
                    "free in each case. Switch to <b>Gases</b> mode for the "
                    "full species breakdown.</div>", unsafe_allow_html=True)
        fig = new_fig("nₑ  [m⁻³]", log_y=True)
        for c in cases:
            y = c["nd"]["n_e"].to_numpy(float)
            add_line(fig, c["nd"]["T_K"], np.where(y > 0, y, np.nan),
                     label(c), unit="m⁻³", glow=len(cases) <= 6, **style(c))
        show(fig)


def render_transport(prop, tspecies) -> None:
    title, sym, story = TRANSPORT[prop]
    unit = TRANSPORT_UNITS[prop]
    st.markdown(f"<div class='cc-t'>{title} {sym}(T)<sup>{unit}</sup></div>"
                f"<div class='cc-s'>{story}</div>", unsafe_allow_html=True)
    fig = new_fig(f"{sym}  [{unit}]",
                  log_y=(prop == "electrical_conductivity"))
    used, notes = [], []
    for key in tspecies:
        spec = by_key(key)
        ps = run["pressures"] if key == "Ar" else [1e5]
        for pi, P in enumerate(ps):
            tr = load_transport(key, prop, P, float(run["tmin"]),
                                float(run["tmax"]), run["npts"])
            if tr is None:
                continue
            tag = ((f"{spec.formula} " if len(tspecies) > 1 else "")
                   + (f"@ {fmt_p(P)} " if len(ps) > 1 else ""))
            colr = GLOW[key] if len(ps) == 1 else PAL[pi % len(PAL)]
            a, e = BRANCH[key]
            add_line(fig, tr["T"], tr["analytical"], f"{tag}{a}".strip(),
                     colr, unit=unit)
            add_line(fig, tr["T"], tr["empirical"], f"{tag}{e}".strip(),
                     colr, dash="dash", width=1.8, unit=unit)
            if run["refs"]:
                sfx = ((f" ({spec.formula})" if len(tspecies) > 1 else "")
                       + (f" @ {fmt_p(P)}" if len(ps) > 1 else ""))
                used += add_refs(fig, load_refs(key, prop, P), run["tmin"],
                                 run["tmax"], sfx, unit)
        notes.append("argon tables start near 1 170 K" if key == "Ar" else
                     "oxygen is tabulated at 100 kPa only")
    show(fig)
    ref_note(used)
    skipped = [by_key(k).name for k in run["species"] if k not in tspecies]
    extra = (f" Transport isn't wired up yet for {', '.join(skipped)}."
             if skipped else "")
    st.markdown("<div class='cc-n'>Solid = analytical / stored-DCS collision "
                "integrals, dashed = empirical. "
                f"{'; '.join(notes).capitalize()}.{extra}</div>",
                unsafe_allow_html=True)


def render_downloads(cases) -> None:
    def tidy(c) -> pd.DataFrame:
        df = c["nd"].merge(c["h"], on="T_K")
        return df[[x for x in df.columns if not x.startswith("dE_")]]

    def fname(c) -> str:
        return (f"plasmix_{c['spec'].folder}_{int(round(c['P']))}Pa_"
                f"{c['ipd']}.csv")

    row = st.container(horizontal=True, gap="small",
                       vertical_alignment="center")
    if len(cases) == 1:
        row.download_button("Data (CSV)", tidy(cases[0]).to_csv(index=False),
                            file_name=fname(cases[0]), mime="text/csv",
                            icon=":material/download:", key="dl")
    else:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for c in cases:
                zf.writestr(fname(c), tidy(c).to_csv(index=False))
        row.download_button(f"All {len(cases)} tables (ZIP)", buf.getvalue(),
                            file_name="plasmix_results.zip",
                            mime="application/zip",
                            icon=":material/download:", key="dl")
    with row.popover("Peek at the numbers", icon=":material/table_rows:"):
        st.dataframe(tidy(cases[0]), height=300, hide_index=True,
                     width="stretch")


with results_area:
    render_results()

# ================================================================ phone bar
if MOBILE:
    with st.container(key="mbar", horizontal=True, vertical_alignment="center",
                      gap="small"):
        gases = " · ".join(by_key(k).formula for k in run["species"]) or "no gas"
        temps = f"{run['tmin']:,}–{run['tmax']:,} K".replace(",", " ")
        st.markdown(
            f"<div class='mb-sum'>{escape(gases)}<small>"
            f"{escape(', '.join(fmt_p(p) for p in run['pressures']))} · "
            f"{temps}</small></div>", unsafe_allow_html=True)
        if st.button("Tune", key="adjust", icon=":material/tune:"):
            tune_dialog()

# ================================================================ about
st.markdown(
    "<div class='hw'>"
    "<div class='a-rise d1'><small>01 · COMPOSITION</small>"
    "<b>Let the gas find its balance</b><p>At every temperature PlasMix "
    "minimises the Gibbs free energy over molecules, atoms, ions and "
    "electrons, using NIST energy levels and molecular partition "
    "functions.</p></div>"
    "<div class='a-rise d2'><small>02 · DENSE-PLASMA EFFECTS</small>"
    "<b>Neighbours make ionising easier</b><p>Crowded charges lower the "
    "ionisation energy. Six IPD models, from Debye–Hückel to "
    "Stewart–Pyatt, show how much that shifts the answer.</p></div>"
    "<div class='a-rise d3'><small>03 · TRANSPORT</small>"
    "<b>Collide everything with everything</b><p>Chapman–Enskog theory "
    "turns collision integrals into viscosity and conductivities. Argon "
    "carries two branches so analytical and empirical integrals can be "
    "compared.</p></div></div>"
    "<div class='foot'><div><b>PlasMix</b> " + escape(APP.version) +
    " · results interpolated from precomputed PlasMix tables (linear in T, "
    "log-linear in P).<br>Reference data: Vagnoni, Murphy et al., Ar/Kr/Xe "
    "properties via PPFM (Zenodo 20260747, CC BY 4.0) · minplascalc · "
    "Murphy 2000/2001/2016 · Boulos 2013.</div>"
    "<div class='sig'>— M. Faiz Khan, K1-MET</div></div>",
    unsafe_allow_html=True)
