"""PlasMix Web - Streamlit front-end for the PlasMix plasma toolkit.

Responsive (phone + desktop), cache-first companion to the Tk desktop GUI
(``plasmix.py``). Every result is served from the precomputed tables in
``cache/`` (thermodynamics: 5 species x 6 IPD models x 26 pressures,
500 K - 100 kK; argon transport: 26 pressures) and the stored oxygen
transport tables, interpolated onto the requested grid exactly like the
desktop app's cache path. No solver runs on the server, so many people
can use it at once.

Visual language follows the desktop design system "Corona v2.1 - Slate &
Paper" (design/DESIGN.md): ink-slate chrome, paper-white workspace, one
journal-navy accent, species in muted gas-discharge tones.

Run locally:   streamlit run app.py
Force a layout for testing:  ?view=mobile  or  ?view=desktop

Author: Mohammad Faiz Khan  ·  K1-MET GmbH
"""
from __future__ import annotations

import io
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

import references
import thermo_cache
import transport_runner
from plasmix_tokens import (
    APP, BRANCH_STYLES, FIGURE_QUALITATIVE, REFERENCE_STYLES, SPECIES_ACCENTS,
)
from species import SPECIES, TRANSPORT_UNITS, by_key

HERE = Path(__file__).resolve().parent

st.set_page_config(
    page_title="PlasMix · Plasma properties",
    page_icon=str(HERE / "static" / "favicon.png"),
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ================================================================ constants
T_LO, T_HI = 500, 100_000              # thermo cache grid [K]
P_LO, P_HI = 10.0, 1.0e8               # thermo cache pressures [Pa]
IPD_MODELS = {
    "Stewart-Pyatt": "Stewart & Pyatt 1966",
    "Debye-Huckel":  "Classical screening, 1923",
    "Ebeling":       "DH + Kelbg quantum floor",
    "Ion-Sphere":    "Zimmermann–More 1980",
    "Ecker-Kroll":   "mEK, C=1 (Preston 2013)",
    "Zaghloul":      "SP + Kelbg quantum floor",
}
Q = FIGURE_QUALITATIVE
IPD_COLOURS = {"Stewart-Pyatt": Q[0], "Debye-Huckel": Q[1], "Ebeling": Q[2],
               "Ion-Sphere": Q[4], "Ecker-Kroll": Q[3], "Zaghloul": Q[6]}
P_UNITS = {"atm": 101_325.0, "bar": 1e5, "kPa": 1e3, "Pa": 1.0, "MPa": 1e6}
SWEEP_P = {"100 Pa": 100.0, "1 kPa": 1e3, "10 kPa": 1e4, "1 atm": 101_325.0,
           "1 MPa": 1e6, "10 MPa": 1e7, "100 MPa": 1e8}
MODES = ["Gases", "Pressures", "IPD models"]
NAMES = {s.name: s.key for s in SPECIES if s.available}

THERMO = {
    # key: (title, frame, column, scale, y label, unit, log_y, blurb)
    "density": ("Mass density", "nd", "rho_kg_m3", 1.0, "ρ", "kg m⁻³", True,
                "Falls with T as the gas expands and molecules dissociate; "
                "ionisation adds light electrons but little mass."),
    "enthalpy": ("Specific enthalpy", "h", "H_J_kg", 1e-6, "h", "MJ kg⁻¹",
                 False,
                 "Energy stored per kilogram. Steep sections are where "
                 "dissociation and ionisation soak up energy."),
    "cp": ("Specific heat capacity", "h", "Cp_J_kg_K", 1.0, "cₚ",
           "J kg⁻¹ K⁻¹", False,
           "Each peak marks a reaction: dissociation (H₂, N₂, O₂), then "
           "first, second … ionisation. The IPD model shifts the peaks."),
}
TRANSPORT = {
    "viscosity": ("Viscosity", "μ",
                  "Rises like a hot gas, then collapses once ions appear: "
                  "long-range Coulomb collisions dominate momentum transfer."),
    "thermal_conductivity": ("Thermal conductivity", "κ",
                             "Includes the reactive contribution, which "
                             "spikes wherever dissociation / ionisation "
                             "happens."),
    "electrical_conductivity": ("Electrical conductivity", "σ",
                                "Tracks the free-electron density; "
                                "essentially zero until thermal "
                                "ionisation starts."),
}
REF_PLOTLY = {  # reference style -> (dash, marker symbol)
    "minplascalc":       ("dot", "triangle-up-open"),
    "author":            ("dashdot", "triangle-down-open"),
    "cross_fade":        ("longdashdot", "square-open"),
    "cross_fade_phenom": ("dot", "pentagon-open"),
    "ppfm":              ("dash", "diamond-open"),
}
DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "longdashdot"]
BRANCH_NAMES = {
    "Ar": ("Analytical (screened-Coulomb DCS)", "Empirical (Devoto 1967)"),
    "O":  ("Stored DCS + empirical backup", "Empirical only"),
}
FONT = "Alegreya Sans, Segoe UI, Helvetica, Arial, sans-serif"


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
st.markdown(
    """
<style>
:root{--ink:#1F2733;--ink2:#3C4654;--muted:#66707F;--navy:#2E5A87;
--navy-soft:#E5ECF4;--line:#DFE3EA;--paper:#FFFFFF;--bg:#F5F6F8;}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stMainBlockContainer"]{padding-top:1.1rem;padding-bottom:3rem;
 max-width:1360px;}
footer{visibility:hidden;}
h1,h2,h3,h4{letter-spacing:.01em;}
/* hero */
.pm-hero{position:relative;overflow:hidden;border-radius:20px;color:#EAEEF3;
 padding:28px 32px;margin-bottom:18px;display:flex;gap:28px;
 align-items:center;justify-content:space-between;
 background:
  radial-gradient(circle at 88% 10%,rgba(125,111,179,.42),transparent 42%),
  radial-gradient(circle at 0% 115%,rgba(46,90,135,.70),transparent 55%),
  linear-gradient(135deg,#1A222D 0%,#222D3A 55%,#2C3948 100%);
 box-shadow:0 10px 30px rgba(26,34,45,.18);}
.pm-hero:after{content:"";position:absolute;inset:0;pointer-events:none;
 background:repeating-linear-gradient(90deg,rgba(255,255,255,.025) 0 1px,
 transparent 1px 64px);}
.pm-brand{display:flex;align-items:center;gap:14px;}
.pm-title{font-family:Marcellus,serif;font-size:2.6rem;line-height:1;
 color:#FFFFFF;letter-spacing:.02em;}
.pm-sub{color:#94A2B4;font-size:.98rem;margin-top:4px;letter-spacing:.06em;
 text-transform:uppercase;}
.pm-lede{color:#D3DAE4;font-size:1.12rem;max-width:640px;margin:14px 0 14px;
 line-height:1.45;}
.pm-stats{display:flex;flex-wrap:wrap;gap:8px;}
.pm-stat{background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.12);
 border-radius:999px;padding:4px 12px;font-size:.9rem;color:#C9D3DF;}
.pm-stat b{color:#FFFFFF;font-weight:700;}
.pm-qr{flex:0 0 auto;text-align:center;z-index:1;}
.pm-qr-tile{background:#FFFFFF;border-radius:14px;padding:10px;width:148px;
 height:148px;box-shadow:0 6px 18px rgba(0,0,0,.25);}
.pm-qr-tile svg{width:100%;height:100%;display:block;}
.pm-qr-cap{font-size:.85rem;color:#C9D3DF;margin-top:8px;}
.pm-qr-cap b{color:#FFFFFF;}
/* panels */
.pm-panel-h{font-family:Marcellus,serif;font-size:1.3rem;color:var(--ink);
 margin:2px 0 2px;}
.pm-panel-sub{color:var(--muted);font-size:.92rem;margin-bottom:6px;}
[data-testid="stForm"]{padding:0;border:none;}
[data-testid="stBaseButton-pillsActive"],
[data-testid="stBaseButton-segmented_controlActive"]{background:var(--navy)!important;
 border-color:var(--navy)!important;}
[data-testid="stBaseButton-pillsActive"] p,
[data-testid="stBaseButton-segmented_controlActive"] p{color:#FFFFFF!important;
 font-weight:600;}
[data-testid="stBaseButton-pills"]{background:var(--paper);}
[data-testid="stExpander"] details{background:var(--paper);border-radius:14px;}
[data-testid="stFormSubmitButton"] button{min-height:3rem;font-size:1.08rem;
 font-weight:700;letter-spacing:.02em;
 box-shadow:0 6px 16px rgba(46,90,135,.28);}
/* context strip */
.pm-context{display:flex;flex-wrap:wrap;align-items:center;gap:6px;
 margin:2px 0 10px;}
.pm-chip{display:inline-flex;align-items:center;gap:6px;padding:3px 11px;
 border-radius:999px;font-size:.88rem;font-weight:500;background:var(--paper);
 border:1px solid var(--line);color:var(--ink);}
.pm-chip i{width:9px;height:9px;border-radius:50%;display:inline-block;
 background:var(--acc);box-shadow:0 0 0 3px color-mix(in srgb,var(--acc) 22%,
 transparent);}
.pm-meta{color:var(--muted);font-size:.9rem;margin-left:4px;}
/* tabs as pills */
.stTabs [data-baseweb="tab-list"]{gap:6px;overflow-x:auto;
 scrollbar-width:none;padding:2px 0 6px;}
.stTabs [data-baseweb="tab-list"]::-webkit-scrollbar{display:none;}
.stTabs [data-baseweb="tab"]{background:var(--paper);border:1px solid var(--line);
 border-radius:999px;padding:6px 15px;height:auto;white-space:nowrap;}
.stTabs [data-baseweb="tab"] p{font-size:.97rem;font-weight:500;}
.stTabs [aria-selected="true"]{background:var(--navy);border-color:var(--navy);}
.stTabs [aria-selected="true"] p{color:#FFFFFF;}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]
 {display:none;}
/* chart cards */
.pm-ch{font-family:Marcellus,serif;font-size:1.18rem;color:var(--ink);
 margin:0;}
.pm-ch small{font-family:"Alegreya Sans",sans-serif;color:var(--muted);
 font-size:.9rem;margin-left:6px;}
.pm-blurb{color:var(--muted);font-size:.95rem;margin:2px 0 0;line-height:1.4;}
/* KPI cards */
.pm-grid{display:grid;gap:14px;
 grid-template-columns:repeat(auto-fit,minmax(330px,1fr));margin-bottom:14px;}
.pm-card{background:var(--paper);border:1px solid var(--line);border-radius:16px;
 padding:14px 16px 12px;position:relative;overflow:hidden;
 box-shadow:0 1px 2px rgba(31,39,51,.04);}
.pm-card:before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;
 background:var(--acc);}
.pm-card-h{display:flex;align-items:baseline;gap:8px;flex-wrap:wrap;}
.pm-card-h b{font-family:Marcellus,serif;font-size:1.2rem;font-weight:400;
 color:var(--ink);}
.pm-card-h span{color:var(--muted);font-size:.9rem;}
.pm-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));
 gap:10px 18px;
 margin-top:10px;}
.pm-k{color:var(--muted);font-size:.8rem;text-transform:uppercase;
 letter-spacing:.05em;}
.pm-v{font-size:1.28rem;font-weight:700;color:var(--ink);line-height:1.2;}
.pm-u{color:var(--muted);font-size:.85rem;}
.pm-note{color:#9AA3B2;font-size:.8rem;margin-top:10px;}
/* footer */
.pm-foot{margin-top:28px;padding-top:16px;border-top:1px solid var(--line);
 color:var(--muted);font-size:.86rem;text-align:center;line-height:1.55;}
.pm-foot b{color:var(--ink2);}
@media (max-width:760px){
 [data-testid="stMainBlockContainer"]{padding-left:.8rem;padding-right:.8rem;
  padding-top:.6rem;}
 .pm-hero{padding:20px 18px;border-radius:16px;margin-bottom:12px;}
 .pm-title{font-size:2.05rem;}
 .pm-lede{font-size:1rem;margin:10px 0 12px;}
 .pm-qr{display:none;}
 .pm-grid{grid-template-columns:1fr;}
 .pm-stat{font-size:.82rem;padding:3px 10px;}
}
</style>
""",
    unsafe_allow_html=True,
)

LOGO = (
    '<svg width="52" height="52" viewBox="0 0 48 48" aria-hidden="true">'
    '<defs><radialGradient id="pmg" cx="50%" cy="50%" r="50%">'
    '<stop offset="0%" stop-color="#FFFFFF"/>'
    '<stop offset="32%" stop-color="#C9D8EA"/>'
    '<stop offset="66%" stop-color="#7D6FB3" stop-opacity=".95"/>'
    '<stop offset="100%" stop-color="#7D6FB3" stop-opacity="0"/>'
    '</radialGradient></defs>'
    '<circle cx="24" cy="24" r="23.5" fill="url(#pmg)"/>'
    '<circle cx="24" cy="24" r="8.5" fill="#222D3A"/>'
    '<circle cx="24" cy="24" r="15.5" fill="none" stroke="#8FB3D6" '
    'stroke-width="1.1" stroke-dasharray="1.6 3"/></svg>'
)


# ================================================================ helpers
_SUP = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")
_SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def sci(x: float, digits: int = 2) -> str:
    """Pretty number: 3 sig. figs. near unity, else m×10ⁿ."""
    if x is None or not np.isfinite(x):
        return "—"
    if x == 0:
        return "0"
    if 1e-2 <= abs(x) < 1e4:
        return f"{x:.3g}"
    e = int(np.floor(np.log10(abs(x))))
    return f"{x / 10 ** e:.{digits}f}×10{str(e).translate(_SUP)}"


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


def chip(key: str, text: Optional[str] = None) -> str:
    return (f"<span class='pm-chip' style='--acc:{SPECIES_ACCENTS[key]}'>"
            f"<i></i>{escape(text or by_key(key).name)}</span>")


@st.cache_data(show_spinner=False)
def qr_svg(url: str) -> str:
    import qrcode
    import qrcode.image.svg
    img = qrcode.make(url, image_factory=qrcode.image.svg.SvgPathImage,
                      border=1)
    svg = img.to_string(encoding="unicode")
    svg = re.sub(r'<\?xml[^>]*\?>', "", svg)
    svg = re.sub(r'\s(width|height)="[^"]*"', "", svg, count=2)
    return svg.replace('fill="#000000"', 'fill="#1F2733"')


def public_url() -> str:
    url = os.environ.get("PLASMIX_PUBLIC_URL", "")
    if not url:
        try:
            url = st.context.url or ""
        except Exception:  # noqa: BLE001
            url = ""
    return url.split("?")[0]


# ================================================================ charts
_chart_no = 0


def new_fig(ylabel: str, log_y: bool = False) -> go.Figure:
    fig = go.Figure()
    axis = dict(showline=True, mirror=True, linecolor="#CBD1DC",
                linewidth=1, gridcolor="#EDF0F4", zeroline=False,
                ticks="outside", tickcolor="#CBD1DC", ticklen=4,
                tickfont=dict(size=12, color="#3C4654"),
                title_font=dict(size=14, color="#1F2733"),
                fixedrange=MOBILE)          # phones: let the page scroll
    fig.update_layout(
        template="plotly_white", paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family=FONT, color="#1F2733", size=13),
        hovermode="closest" if MOBILE else "x unified",
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#DFE3EA",
                        font=dict(family=FONT, size=13, color="#1F2733")),
        xaxis=dict(title="Temperature  T  [K]", **axis),
        yaxis=dict(title=ylabel, type="log" if log_y else "linear",
                   exponentformat="power", **axis),
        dragmode=False if MOBILE else "zoom",
    )
    return fig


def show(fig: go.Figure) -> None:
    """Device-aware legend / height, then render."""
    global _chart_no
    _chart_no += 1
    n = sum(1 for t in fig.data if t.showlegend is not False)
    if fig.layout.yaxis.type != "log":
        # Plain numbers for O(1)-O(1e5) data; ×10ⁿ only for tiny/huge values.
        ymax = max((np.nanmax(np.abs(np.asarray(t.y, float)))
                    for t in fig.data if t.y is not None
                    and np.isfinite(np.asarray(t.y, float)).any()),
                   default=1.0)
        if 1e-2 <= ymax < 1e6:
            fig.update_yaxes(exponentformat="none", separatethousands=True)
    if MOBILE:
        legend_px = 21 * n + 14
        fig.update_layout(
            height=330 + legend_px,
            margin=dict(l=6, r=10, t=10, b=legend_px + 8),
            legend=dict(orientation="h", yref="container", y=0.0,
                        yanchor="bottom", xanchor="left", x=0.0,
                        font=dict(size=12), itemwidth=30))
    else:
        fig.update_layout(
            height=max(480, 140 + 22 * n),
            margin=dict(l=10, r=10, t=40, b=10),
            legend=dict(orientation="v", x=1.02, xanchor="left", y=1.0,
                        yanchor="top", font=dict(size=12.5),
                        bgcolor="rgba(255,255,255,0)"))
    st.plotly_chart(fig, width="stretch", key=f"chart{_chart_no}",
                    config={"displaylogo": False, "scrollZoom": False,
                            "displayModeBar": not MOBILE,
                            "modeBarButtonsToRemove": [
                                "lasso2d", "select2d", "autoScale2d"],
                            "toImageButtonOptions": {"format": "png",
                                                     "scale": 3}})


def chart_card(title: str, sub: str = "", blurb: str = ""):
    box = st.container(border=True)
    box.markdown(f"<div class='pm-ch'>{escape(title)}"
                 f"{f'<small>{escape(sub)}</small>' if sub else ''}</div>"
                 + (f"<div class='pm-blurb'>{escape(blurb)}</div>"
                    if blurb else ""), unsafe_allow_html=True)
    return box


def add_line(fig, x, y, name, color, dash="solid", width=2.6, unit=""):
    fig.add_trace(go.Scatter(
        x=x, y=y, name=name, mode="lines",
        line=dict(color=color, dash=dash, width=width),
        hovertemplate=f"%{{y:.4g}} {unit}<extra>{escape(name)}</extra>"
        if not MOBILE else
        f"<b>{escape(name)}</b><br>T = %{{x:,.0f}} K<br>%{{y:.4g}} {unit}"
        "<extra></extra>"))


def add_refs(fig: go.Figure, curves, tmin: float, tmax: float,
             suffix: str = "", unit: str = "") -> None:
    for c in curves:
        m = (c.T >= tmin) & (c.T <= tmax) & np.isfinite(c.y)
        n = int(m.sum())
        if n < 2:
            continue
        dash, symbol = REF_PLOTLY.get(c.style, ("dot", "circle-open"))
        color = REFERENCE_STYLES.get(c.style, {}).get("color", "#3A4356")
        name = f"{c.label}{suffix}"
        fig.add_trace(go.Scatter(
            x=c.T[m], y=c.y[m], name=name, mode="lines+markers",
            line=dict(color=color, dash=dash, width=1.4),
            marker=dict(symbol=symbol, size=6, color=color,
                        line=dict(width=1.1, color=color),
                        maxdisplayed=min(n, 36)),
            hovertemplate=f"%{{y:.4g}} {unit}<extra>{escape(name)}</extra>"
            if not MOBILE else
            f"<b>{escape(name)}</b><br>T = %{{x:,.0f}} K<br>%{{y:.4g}} "
            f"{unit}<extra></extra>"))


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
            f"log-P blend of {fmt_p(p_lo)} & {fmt_p(p_hi)} tables")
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


# ================================================================ hero
qr_html = ""
if not MOBILE:
    url = public_url()
    if url:
        qr_html = (f"<div class='pm-qr'><div class='pm-qr-tile'>{qr_svg(url)}"
                   f"</div><div class='pm-qr-cap'><b>Scan</b> to open on "
                   f"your phone</div></div>")
gas_chips = "".join(
    f"<span class='pm-stat' style='color:#fff'>"
    f"<span style='display:inline-block;width:8px;height:8px;"
    f"border-radius:50%;background:{SPECIES_ACCENTS[s.key]};"
    f"margin-right:6px;box-shadow:0 0 8px {SPECIES_ACCENTS[s.key]}'></span>"
    f"{escape(s.formula)}</span>" for s in SPECIES)
st.markdown(
    "<div class='pm-hero'><div style='z-index:1'>"
    f"<div class='pm-brand'>{LOGO}<div><div class='pm-title'>PlasMix</div>"
    f"<div class='pm-sub'>{escape(APP.tagline)}</div></div></div>"
    "<p class='pm-lede'>Thermodynamic and transport properties of thermal "
    "plasmas, from a cold gas at 500 K to a fully ionised plasma at "
    "100 000 K.</p>"
    f"<div class='pm-stats'>{gas_chips}"
    "<span class='pm-stat'><b>6</b> IPD models</span>"
    "<span class='pm-stat'><b>10 Pa – 100 MPa</b></span>"
    "<span class='pm-stat'><b>Chapman–Enskog</b> transport</span></div>"
    f"</div>{qr_html}</div>",
    unsafe_allow_html=True)


# ================================================================ setup
DEFAULT_RUN = dict(mode="Gases", species=["Ar"], pressures=[101_325.0],
                   tmin=500.0, tmax=25_000.0, npts=400,
                   ipds=["Stewart-Pyatt"], refs=True)


def setup_panel() -> None:
    if not MOBILE:
        st.markdown("<div class='pm-panel-h'>Calculation setup</div>"
                    "<div class='pm-panel-sub'>Pick a gas and conditions, "
                    "then run.</div>", unsafe_allow_html=True)
    mode = st.segmented_control(
        "Compare", MODES, default=MODES[0], key="mode", width="stretch",
        help="Gases: overlay the selected gases at one pressure. "
             "Pressures / IPD models: overlay several pressures or "
             "ionisation-potential-depression models per gas.")
    mode = mode or MODES[0]
    with st.form("setup", border=False):
        species = st.pills("Gases", list(NAMES), selection_mode="multi",
                           default=["Argon"], key="f_species")
        if mode == "Pressures":
            p_pick = st.pills("Pressures", list(SWEEP_P),
                              selection_mode="multi",
                              default=["10 kPa", "1 atm", "1 MPa"],
                              key="f_psweep")
            pressures = [SWEEP_P[p] for p in (p_pick or [])]
        else:
            c1, c2 = st.columns([3, 2], gap="small")
            p_val = c1.number_input("Pressure", min_value=0.0, value=1.0,
                                    step=0.5, format="%g", key="f_p")
            p_unit = c2.selectbox("Unit", list(P_UNITS), index=0,
                                  key="f_unit")
            pressures = [p_val * P_UNITS[p_unit]]
        t_rng = st.slider("Temperature range", T_LO, T_HI, (500, 25_000),
                          step=500, format="%d K", key="f_t")
        npts = st.select_slider("Resolution", [100, 200, 400, 800],
                                value=400, key="f_n",
                                format_func=lambda n: f"{n} points")
        if mode == "IPD models":
            ipds = st.pills("IPD models", list(IPD_MODELS),
                            selection_mode="multi",
                            default=list(IPD_MODELS), key="f_ipds")
        else:
            ipds = [st.selectbox(
                "IPD model (ionisation-potential depression)",
                list(IPD_MODELS), key="f_ipd",
                format_func=lambda m: f"{m} — {IPD_MODELS[m]}")]
        refs = st.toggle("Overlay literature & benchmark data", value=True,
                         key="f_refs")
        submitted = st.form_submit_button(
            "Run calculation", type="primary", icon=":material/play_arrow:",
            width="stretch")
    if submitted:
        st.session_state["run"] = dict(
            mode=mode, species=[NAMES[n] for n in (species or [])],
            pressures=pressures, tmin=float(t_rng[0]),
            tmax=float(t_rng[1]), npts=int(npts), ipds=list(ipds or []),
            refs=bool(refs))
        if MOBILE:
            # Refresh the drawer label and fold it away so results show.
            st.rerun()


run_now = st.session_state.get("run", DEFAULT_RUN)

if MOBILE:
    summary = (", ".join(by_key(k).formula for k in run_now["species"])
               or "—")
    with st.expander(f"⚙️  Setup · {summary} · "
                     f"{', '.join(fmt_p(p) for p in run_now['pressures'])}"
                     "  — tap to change", expanded=False):
        setup_panel()
    results_area = st.container()
else:
    left, right = st.columns([1, 2.35], gap="large")
    with left:
        with st.container(border=True):
            setup_panel()
    results_area = right

run = st.session_state.get("run", DEFAULT_RUN)


# ================================================================ results
def render_results() -> None:
    errors = []
    if not run["species"]:
        errors.append("Pick at least one gas.")
    if not run["pressures"] or min(run["pressures"]) <= 0:
        errors.append("Pressure must be positive.")
    if run["tmax"] <= run["tmin"]:
        errors.append("T max must be greater than T min.")
    if not run["ipds"]:
        errors.append("Pick at least one IPD model.")
    if errors:
        for e in errors:
            st.error(e, icon=":material/error:")
        return
    out_of_range = [p for p in run["pressures"] if p < P_LO or p > P_HI]
    if out_of_range:
        st.warning(f"Outside the tabulated range ({fmt_p(P_LO)} – "
                   f"{fmt_p(P_HI)}); using the nearest table for "
                   f"{', '.join(fmt_p(p) for p in out_of_range)}.",
                   icon=":material/info:")

    cases = []
    for key in run["species"]:
        for P in run["pressures"]:
            for ipd in run["ipds"]:
                nd, h, note = load_thermo(key, P, ipd, run["tmin"],
                                          run["tmax"], run["npts"])
                if nd is None:
                    st.warning(f"{by_key(key).name}: {note}")
                    continue
                cases.append(dict(spec=by_key(key), P=P, ipd=ipd, nd=nd,
                                  h=h, note=note))
    if not cases:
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
            return dict(color=SPECIES_ACCENTS[c["spec"].key], dash="solid")
        if mode == "IPD models":
            return dict(color=IPD_COLOURS.get(c["ipd"], Q[0]),
                        dash=DASHES[si % len(DASHES)])
        pi = run["pressures"].index(c["P"])
        return dict(color=Q[pi % len(Q)], dash=DASHES[si % len(DASHES)])

    # ---- context strip
    meta = (f"{', '.join(fmt_p(p) for p in run['pressures'])} · "
            f"{fmt_t(run['tmin'])} – {fmt_t(run['tmax'])} · "
            f"{', '.join(run['ipds']) if len(run['ipds']) < 3 else str(len(run['ipds'])) + ' IPD models'}")
    st.markdown("<div class='pm-context'>"
                + "".join(chip(k) for k in run["species"])
                + f"<span class='pm-meta'>{escape(meta)}</span></div>",
                unsafe_allow_html=True)

    tspecies = [k for k in run["species"] if by_key(k).transport]
    names = ["Overview", "Density", "Enthalpy", "Heat capacity",
             "Composition"]
    if tspecies:
        names += ["Viscosity", "Thermal cond.", "Electrical cond."]
    names += ["Data"]
    tab = dict(zip(names, st.tabs(names)))

    # ---------------------------------------------------------- thermo
    def thermo_chart(prop: str, with_blurb: bool = True) -> None:
        title, frame, col, scale, sym, unit, log_y, blurb = THERMO[prop]
        if mode == "Gases" or not multi:
            groups = {"": cases}
        else:
            groups = {}
            for c in cases:
                groups.setdefault(c["spec"].name, []).append(c)
        for gname, gcases in groups.items():
            box = chart_card(f"{title}  {sym}(T)", gname,
                             blurb if with_blurb else "")
            with box:
                fig = new_fig(f"{sym}  [{unit}]", log_y)
                for c in gcases:
                    df = c["nd"] if frame == "nd" else c["h"]
                    add_line(fig, df["T_K"], df[col] * scale, label(c),
                             unit=unit, **style(c))
                if run["refs"]:
                    seen = set()
                    for c in gcases:
                        k = (c["spec"].key, c["P"])
                        if k in seen:
                            continue
                        seen.add(k)
                        sfx = (f" ({c['spec'].formula})"
                               if multi and not gname else "")
                        if mode == "Pressures":
                            sfx += f" @ {fmt_p(c['P'])}"
                        add_refs(fig, load_refs(c["spec"].key, prop, c["P"]),
                                 run["tmin"], run["tmax"], sfx, unit)
                show(fig)

    ref_note = ("Hollow markers = reference data. minplascalc and "
                "Murphy / Boulos tables exist near 100 kPa; the "
                "Vagnoni–Murphy–Ghedini argon set covers 1–100 atm.")

    # ---------------------------------------------------------- overview
    with tab["Overview"]:
        cards = []
        for c in cases:
            nd, h, spec = c["nd"], c["h"], c["spec"]
            T = nd["T_K"].to_numpy(float)
            cp = h["Cp_J_kg_K"].to_numpy(float)
            ne = (nd["n_e"].to_numpy(float) if "n_e" in nd
                  else np.zeros_like(T))
            heavy = sum(nd[x].to_numpy(float) for x in nd.columns
                        if x.startswith("n_") and x != "n_e")
            xe = ne / np.maximum(ne + heavy, 1e-300)
            onset = T[np.argmax(xe >= 0.01)] if (xe >= 0.01).any() else None
            ions = [x for x in nd.columns
                    if x.startswith("n_") and x.endswith("+")
                    and nd[x].max() > 1e-6 * max(ne.max(), 1.0)]
            i_cp, i_ne = int(np.nanargmax(cp)), int(np.nanargmax(ne))
            kp = [
                ("Peak cₚ", f"{cp[i_cp] / 1e3:.2f}",
                 f"kJ kg⁻¹ K⁻¹ · at {fmt_t(T[i_cp])}"),
                ("Max electron density", sci(ne[i_ne]),
                 f"m⁻³ · at {fmt_t(T[i_ne])}"),
                ("1 % ionised at", fmt_t(onset) if onset is not None
                 else "—", "electron mole fraction"),
                ("Ion stages", str(len(ions)),
                 ", ".join(ion_label(i) for i in ions[:5]) or "none"),
            ]
            kpi_html = "".join(
                f"<div><div class='pm-k'>{k}</div><div class='pm-v'>{v}</div>"
                f"<div class='pm-u'>{u}</div></div>" for k, v, u in kp)
            cards.append(
                f"<div class='pm-card' style='--acc:"
                f"{SPECIES_ACCENTS[spec.key]}'>"
                f"<div class='pm-card-h'><b>{escape(spec.name)}</b>"
                f"<span>{fmt_p(c['P'])} · {escape(c['ipd'])}</span></div>"
                f"<div class='pm-kpis'>{kpi_html}</div>"
                f"<div class='pm-note'>{escape(c['note'])}</div></div>")
        st.markdown(f"<div class='pm-grid'>{''.join(cards)}</div>",
                    unsafe_allow_html=True)
        thermo_chart("cp")
        with st.expander("About PlasMix and the physics", icon=":material/"
                         "science:"):
            st.markdown(
                """
**PlasMix** computes equilibrium properties of thermal plasmas (Ar, H₂, He,
N₂, O₂) from 500 K to 100 000 K and 10 Pa to 100 MPa.

* **Thermodynamics:** Gibbs free-energy minimisation with
  ionisation-potential depression (six IPD models), NIST atomic levels and
  molecular partition functions, closed-form cₚ.
* **Transport, argon:** 3rd-order Chapman–Enskog (Devoto 1966) with
  *analytical* screened-Coulomb collision integrals vs. the *empirical*
  Devoto (1967) closed form.
* **Transport, oxygen:** Chapman–Enskog / Devoto with first-principles
  DCS-derived charged-particle collision integrals and an empirical backup.
* **Validation:** minplascalc, Murphy and Boulos tables, the
  Vagnoni–Murphy–Ghedini argon dataset and the PPFM engine.

This web edition serves PlasMix's precomputed tables (interpolated
linearly in T and logarithmically in P), so results appear instantly.
                """)

    for prop, tname in (("density", "Density"), ("enthalpy", "Enthalpy"),
                        ("cp", "Heat capacity")):
        with tab[tname]:
            thermo_chart(prop)
            if run["refs"]:
                st.caption(ref_note)

    # ---------------------------------------------------------- composition
    with tab["Composition"]:
        if mode == "Gases":
            for c in cases:
                nd, spec = c["nd"], c["spec"]
                with chart_card("Species composition  nᵢ(T)",
                                f"{spec.name} · {fmt_p(c['P'])}",
                                "Molecules dissociate, atoms ionise step "
                                "by step; the dashed curve is the "
                                "free-electron density."):
                    fig = new_fig("nᵢ  [m⁻³]", log_y=True)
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
                        add_line(fig, nd["T_K"], y, ion_label(x),
                                 "#1F2733" if is_e else Q[k % len(Q)],
                                 dash="dash" if is_e else "solid",
                                 width=2.6 if is_e else 2.2, unit="m⁻³")
                        k += 0 if is_e else 1
                    fig.update_yaxes(range=[np.log10(floor),
                                            np.log10(peak) + 0.3])
                    if run["refs"]:
                        add_refs(fig, load_refs(spec.key, "number_density",
                                                c["P"]),
                                 run["tmin"], run["tmax"], " (nₑ)", "m⁻³")
                    show(fig)
        else:
            with chart_card("Electron number density  nₑ(T)", "",
                            "Sweep modes compare the electron density; use "
                            "Gases mode for the full species breakdown."):
                fig = new_fig("nₑ  [m⁻³]", log_y=True)
                for c in cases:
                    y = c["nd"]["n_e"].to_numpy(float)
                    add_line(fig, c["nd"]["T_K"], np.where(y > 0, y, np.nan),
                             label(c), unit="m⁻³", **style(c))
                show(fig)

    # ---------------------------------------------------------- transport
    for prop, tname in (("viscosity", "Viscosity"),
                        ("thermal_conductivity", "Thermal cond."),
                        ("electrical_conductivity", "Electrical cond.")):
        if not tspecies:
            break
        with tab[tname]:
            title, sym, blurb = TRANSPORT[prop]
            unit = TRANSPORT_UNITS[prop]
            for key in tspecies:
                spec = by_key(key)
                ps = run["pressures"] if key == "Ar" else [1e5]
                with chart_card(f"{title}  {sym}(T)", spec.name, blurb):
                    fig = new_fig(f"{sym}  [{unit}]",
                                  log_y=(prop == "electrical_conductivity"))
                    for pi, P in enumerate(ps):
                        tr = load_transport(key, prop, P, run["tmin"],
                                            run["tmax"], run["npts"])
                        if tr is None:
                            continue
                        sfx = f" @ {fmt_p(P)}" if len(ps) > 1 else ""
                        colr = (SPECIES_ACCENTS[key] if len(ps) == 1
                                else Q[pi % len(Q)])
                        a_name, e_name = BRANCH_NAMES[key]
                        add_line(fig, tr["T"], tr["analytical"],
                                 a_name + sfx, colr, unit=unit)
                        add_line(fig, tr["T"], tr["empirical"], e_name + sfx,
                                 colr if len(ps) > 1 else
                                 BRANCH_STYLES["empirical"]["color"],
                                 dash="dash", width=2.0, unit=unit)
                        if run["refs"]:
                            add_refs(fig, load_refs(key, prop, P),
                                     run["tmin"], run["tmax"], sfx, unit)
                    show(fig)
                if key == "O":
                    st.caption("Oxygen collision-integral and composition "
                               "tables are tabulated at 100 kPa; that curve "
                               "is shown for any requested pressure.")
                else:
                    st.caption("Argon transport tables start at ≈1 170 K; "
                               "below that the curve is left blank.")
            skipped = [by_key(k).name for k in run["species"]
                       if k not in tspecies]
            if skipped:
                st.caption("Transport is not yet integrated for "
                           + ", ".join(skipped) + ".")

    # ---------------------------------------------------------- data
    with tab["Data"]:
        def tidy(c) -> pd.DataFrame:
            df = c["nd"].merge(c["h"], on="T_K")
            return df[[x for x in df.columns if not x.startswith("dE_")]]

        def fname(c) -> str:
            return (f"plasmix_{c['spec'].folder}_{int(round(c['P']))}Pa_"
                    f"{c['ipd']}.csv")

        opts = list(range(len(cases)))
        pick = st.selectbox(
            "Table", opts,
            format_func=lambda i: f"{cases[i]['spec'].name} · "
                                  f"{fmt_p(cases[i]['P'])} · "
                                  f"{cases[i]['ipd']}")
        df = tidy(cases[pick])
        st.dataframe(df, height=320, hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        c1.download_button("Download this table (CSV)",
                           df.to_csv(index=False), file_name=fname(
                               cases[pick]), mime="text/csv",
                           icon=":material/download:", width="stretch")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for c in cases:
                zf.writestr(fname(c), tidy(c).to_csv(index=False))
        c2.download_button(f"Download all {len(cases)} tables (ZIP)",
                           buf.getvalue(), file_name="plasmix_results.zip",
                           mime="application/zip",
                           icon=":material/folder_zip:", width="stretch")


with results_area:
    with st.spinner("Interpolating precomputed tables …"):
        render_results()

# ================================================================ footer
st.markdown(
    "<div class='pm-foot'>"
    f"<b>{escape(APP.name)}</b> {escape(APP.version)} · "
    f"{escape(APP.author)} · K1-MET GmbH<br>"
    "Reference data: Ar/Kr/Xe thermophysical properties by A. Vagnoni, "
    "A. B. Murphy et al. (PPFM; Zenodo 20260747, CC BY 4.0) · minplascalc · "
    "Murphy (2000, 2001, 2016) · Boulos (2013)</div>",
    unsafe_allow_html=True)
