# PlasMix Web

Mobile-friendly Streamlit edition of **PlasMix**, the unified plasma
toolkit (thermodynamic and transport properties of Ar, H₂, He, N₂ and O₂
thermal plasmas, 500 K – 100 000 K).

The desktop application (`plasmix.py`, Tk) lives in the main PlasMix
project. This repository holds the web front-end plus the shared modules
and precomputed tables it needs. **No solver runs on the server.** Every
result is interpolated (linear in T, log-linear in P) from the
precomputed tables in `cache/`, the same cache path the desktop app uses.
That keeps responses instant when many people use it at once.

## Features

* Compare modes: several gases, several pressures, or all six IPD models
* ρ(T), h(T), cₚ(T) and species composition nᵢ(T) for all five gases
* Six ionisation-potential-depression models (Stewart–Pyatt, Debye–Hückel,
  Ebeling, Ion-Sphere, Ecker–Kroll, Zaghloul)
* Transport μ, κ, σ for argon (analytical vs. empirical collision
  integrals, 10 Pa – 100 MPa) and oxygen (stored DCS, 100 kPa)
* Reference overlays: minplascalc, Murphy / Boulos tables,
  Vagnoni–Murphy–Ghedini Ar dataset, PPFM engine
* CSV / ZIP download of every computed case
* Animated title screen: a live argon plasma (particles ionise and
  recombine following PlasMix's own electron fraction as the gas heats to
  30 000 K; touch or move the pointer to stir them). Skip it with `?skip=1`.
* Responsive design: phones get a floating **Experiment** bar that opens the
  setup sheet and touch-friendly charts; desktops get a sticky control deck
  next to the results and an **"Open on phone"** QR code built from the
  page's own URL (override with the `PLASMIX_PUBLIC_URL` environment
  variable). Force a layout with `?view=mobile` or `?view=desktop`.
* Look: warm graphite and copper theme, bundled Alegreya Sans and Marcellus
  fonts in `static/fonts/`, plus Fraunces, JetBrains Mono and Caveat
  loaded from Google Fonts in the visitor's browser. Styles live in
  `ui/style.css`, the title-screen animation in `ui/splash.html`.

## Run locally

```powershell
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)

1. Push this repository to GitHub (private is fine), here
   `prof-faiz/PlasMix_Demo`.
2. Go to <https://share.streamlit.io>, sign in with GitHub, choose
   **Create app → Deploy a public app from GitHub**.
3. Repository: this repo · Branch: `main` · Main file: `app.py`.
   Under *Advanced settings* choose Python 3.12.
4. In the app's *Settings → General*, set the custom subdomain to
   `plasmix-demo` so the URL is `https://plasmix-demo.streamlit.app`; the
   ready-made QR codes in `qr/` point there. If you choose another URL,
   regenerate them:

   ```powershell
   python tools/make_qr.py https://your-name.streamlit.app
   ```

## Layout

| Path | What it is |
| --- | --- |
| `app.py` | Streamlit front-end |
| `ui/style.css`, `ui/splash.html` | Theme and title-screen animation |
| `qr/`, `tools/make_qr.py` | Presentation QR codes and their generator |
| `species.py`, `thermo_cache.py`, `transport_runner.py`, `references.py` | Copied unchanged from the desktop PlasMix |
| `plasmix_tokens.py` | Copy of `design/tokens.py` (colours, app metadata) |
| `cache/thermo/` | Precomputed thermodynamics: 5 species × 6 IPD models × 26 pressures |
| `cache/transport/` | Precomputed argon transport, 26 pressures |
| `backend/*/benchmark`, `backend/*/misc` | minplascalc and literature reference tables |
| `backend/Oxygen/transport_prop/*/outputs` | Stored oxygen transport tables |
| `backend/databases/` | Ar/Kr/Xe reference dataset and one PPFM output table |

To update the web app after changing the desktop code or regenerating the
cache, copy the changed modules / CSVs over and push. Streamlit Cloud
redeploys automatically.

## Data credits

Ar/Kr/Xe thermophysical properties: A. Vagnoni, A. B. Murphy et al.,
computed with PPFM, Zenodo record 20260747, licensed CC BY 4.0 (see
`backend/databases/Ar_Kr_Xe_Data/LICENSE.md`).

Author: **Mohammad Faiz Khan** · K1-MET GmbH
