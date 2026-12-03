"""Design tokens for PlasMix (Corona, v2.1 \u00b7 Slate & Paper).

All colours, font stacks, spacing steps and radii live here. Nothing
else in the codebase should hard-code a hex value or a font family.

*Corona v2.1* is a professional research aesthetic: the chrome (nav
rail, status strip) is a deep ink-slate; the workspace is crisp
paper-white; the single accent is a journal navy. Species wear muted
scholarly tones still derived from their gas-discharge emission.
Figures stay print-white publication grade \u2014 see ``FIGURE``.

See ``design/DESIGN.md`` for the rationale.
"""
from __future__ import annotations

from types import SimpleNamespace


# --------------------------------------------------------------- palette
#  Two worlds: dark ink-slate chrome frames a paper-white workspace.
COLORS = SimpleNamespace(
    # chrome \u2014 rail, status strip, console framing
    void        = "#222D3A",   # deep ink-slate (not black)
    void_hover  = "#2C3948",   # hover on chrome
    void_active = "#33455A",   # active nav wash
    void_ink    = "#EAEEF3",   # text on chrome
    void_muted  = "#94A2B4",   # secondary text on chrome

    # workspace \u2014 paper
    surface     = "#F5F6F8",   # application background (cool paper grey)
    panel       = "#FFFFFF",   # cards, primary content
    panel_alt   = "#F1F3F6",   # nested cards, inputs, zebra rows
    overlay     = "#E8EBF0",   # hover / pressed surfaces

    border      = "#DFE3EA",   # hairlines (1 px)
    border_soft = "#ECEFF3",   # very soft dividers

    ink         = "#1F2733",   # primary text
    ink_soft    = "#3C4654",   # secondary headings
    muted       = "#66707F",   # captions, metadata
    muted_soft  = "#9AA3B2",   # placeholder, disabled

    accent      = "#2E5A87",   # journal navy \u2014 primary action / identity
    accent_soft = "#E5ECF4",   # navy-tinted wash (hover, highlight)
    accent_ink  = "#FFFFFF",   # text on navy surfaces
    accent_hot  = "#3D6EA3",   # navy hover
    accent_bright = "#8FB3D6", # accent legible on dark chrome

    violet      = "#7D6FB3",   # secondary (logo, decoration)

    ok          = "#4C8A62",   # success
    ok_bright   = "#7FC79A",   # success dot on dark chrome
    warn        = "#B0564C",   # warnings / errors
    warn_bright = "#E39A8F",   # error dot on dark chrome
    warn_soft   = "#F6E7E4",   # error wash
    focus       = "#2E5A87",   # focus outline
)


# --------------------------------------------------- species (discharge)
#  Muted scholarly tones, still derived from each species' own
#  gas-discharge emission. ``SPECIES_ACCENTS`` colour figure curves;
#  ``SPECIES_GLOW`` colour UI dots, stripes and badges.
SPECIES_ACCENTS = {
    "Ar": "#6A5A9E",   # argon tube: muted violet
    "H":  "#A8506F",   # hydrogen Balmer: muted crimson
    "He": "#A97E2F",   # helium: ochre
    "N":  "#3F6E96",   # ionised nitrogen: steel blue
    "O":  "#3B7D5E",   # oxygen airglow: viridian
}
SPECIES_GLOW = {
    "Ar": "#6A5A9E",
    "H":  "#A8506F",
    "He": "#A97E2F",
    "N":  "#3F6E96",
    "O":  "#3B7D5E",
}


# --------------------------------------------------------- figure palette
#  Figures are publication artefacts: white paper, dark ink, quiet
#  chrome. They are styled from this namespace only \u2014 never from the
#  dark UI palette above.
FIGURE = SimpleNamespace(
    paper       = "#FFFFFF",
    panel       = "#FFFFFF",
    panel_alt   = "#FFFFFF",
    ink         = "#161B26",
    ink_soft    = "#333D4E",
    muted       = "#69707F",
    border      = "#CBD1DC",   # primary axis box
    border_soft = "#E7EAF0",   # gridlines
    accent      = "#22496F",   # masthead rule / brand mark on paper
    accent_soft = "#DCE6F0",   # tinted fill under primary curves
    zero_line   = "#A7AEBB",   # zero/reference axhline in error plots
)


# Curated categorical palette for multi-curve scientific figures
# (composition breakdown, N-species comparisons). Chosen for print
# contrast and colour-vision-deficiency separability -- not the
# matplotlib defaults, which read as "generic software chart".
FIGURE_QUALITATIVE = [
    "#2E5A87",   # journal navy
    "#B0564C",   # brick red
    "#3B7D5E",   # viridian
    "#A97E2F",   # ochre
    "#6A5A9E",   # muted violet
    "#3F6E96",   # steel blue
    "#8C564B",   # umber
    "#5E7186",   # slate
]


# Reference overlay styles (thermo + transport share these).
#  minplascalc        -> fine dotted, hollow up-triangle
#  author             -> dash-dot, hollow down-triangle
#  cross_fade         -> long dash-dot, hollow square (traditional branch)
#  cross_fade_phenom  -> dotted, hollow pentagon (phenomenological branch)
#  ppfm               -> short dash, hollow diamond (local PPFM C++ engine)
REFERENCE_STYLES = {
    "minplascalc":        {"color": "#3A4356", "ls": (0, (1, 1.6)), "marker": "^"},
    "author":             {"color": "#A85B3E", "ls": (0, (5, 2, 1, 2)),
                           "marker": "v"},
    "cross_fade":         {"color": "#2F6B4F", "ls": (0, (6, 2, 1, 2)),
                           "marker": "s"},
    "cross_fade_phenom":  {"color": "#5F9A7E", "ls": (0, (2, 2)),
                           "marker": "p"},
    "ppfm":               {"color": "#8C4F8A", "ls": (0, (3, 2)),
                           "marker": "D"},
}

# Transport branch line styles: (color, linestyle, marker).
#  The primary curve is recoloured with the species accent at plot time.
BRANCH_STYLES = {
    "model":      {"color": "#2E5A87",       "ls": "-",  "marker": ""},
    "analytical": {"color": "#2E5A87",       "ls": "-",  "marker": ""},
    "empirical":  {"color": "#5E7186",       "ls": "--", "marker": ""},
    "reference":  {"color": FIGURE.ink_soft, "ls": ":",  "marker": "^"},
}



# ----------------------------------------------------------------- fonts
#  UI: modern technical sans (Segoe UI Variable on Windows 11, Segoe UI
#  everywhere else). Numerics: Cascadia Mono so columns line up.
#  Figures keep a classic publication serif.
_HEAD = ("Segoe UI Variable Display", "Segoe UI", "Inter", "Helvetica")
_BODY = ("Segoe UI Variable Text", "Segoe UI", "Inter", "Helvetica")
_MONO = ("Cascadia Mono", "Consolas", "Menlo", "Courier New")


FONTS = SimpleNamespace(
    display_family = _HEAD[0],
    heading_family = _HEAD[0],
    ui_family      = _BODY[0],
    mono_family    = _MONO[0],
    serif_family   = "Georgia",

    display = (_HEAD[0],  20, "bold"),
    h1      = (_HEAD[0],  15, "bold"),
    h2      = (_HEAD[0],  12, "bold"),
    h3      = (_BODY[0],   9, "bold"),
    body    = (_BODY[0],  10),
    body_b  = (_BODY[0],  10, "bold"),
    caption = (_BODY[0],   9),
    tiny    = (_BODY[0],   8),
    mono    = (_MONO[0],  10),
    mono_s  = (_MONO[0],   9),
    quote   = (_BODY[0],  11, "italic"),

    # matplotlib \u2014 publication serif on white paper.
    figure_serif    = ["Georgia", "Cambria", "Constantia",
                       "DejaVu Serif", "serif"],
    figure_sans     = ["Segoe UI", "Corbel", "DejaVu Sans"],
    figure_mono     = list(_MONO),
)


# --------------------------------------------------------------- spacing
SPACING = SimpleNamespace(
    xxs = 2,
    xs  = 4,
    sm  = 8,
    md  = 12,
    lg  = 16,
    xl  = 22,
    xxl = 32,
)


# ---------------------------------------------------------------- radii
RADII = SimpleNamespace(
    card  = 6,
    pill  = 12,
    input = 4,
)


APP = SimpleNamespace(
    name      = "PlasMix",
    tagline   = "Unified Plasma Toolkit",
    version   = "v2.8  \u00b7  Corona (2026)",
    author    = "Mohammad Faiz Khan",
    affiliation = "K1-MET GmbH  \u00b7  Plasma Bulk Transport Properties",
)


__all__ = [
    "COLORS", "FIGURE", "FIGURE_QUALITATIVE", "FONTS", "SPACING", "RADII",
    "SPECIES_ACCENTS", "SPECIES_GLOW", "BRANCH_STYLES",
    "REFERENCE_STYLES", "APP",
]
