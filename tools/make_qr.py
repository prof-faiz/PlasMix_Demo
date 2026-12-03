"""Render the branded PlasMix QR code for the presentation.

    python tools/make_qr.py https://plasmix-demo.streamlit.app

Writes qr/plasmix_qr.png (poster card, 1600 x 2000) and
qr/plasmix_qr_plain.png (just the code on white, for slides).
Dark modules on a light card scan reliably on every phone camera;
error correction H leaves room for the argon mark in the middle.
"""
from __future__ import annotations

import sys
from pathlib import Path

import qrcode
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "static" / "fonts"
OUT = ROOT / "qr"

BG = (10, 13, 18)
PAPER = (246, 243, 238)
INK = (14, 18, 26)
EMBER = (255, 122, 69)
ION = (110, 231, 255)
ARGON = (163, 145, 255)
EYE = (214, 72, 30)      # deep ember: still reads as 'dark' to scanners
MUTED = (141, 152, 168)


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    for path in (FONTS / name, Path("C:/Windows/Fonts") / name):
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size)


def matrix(url: str) -> list[list[bool]]:
    qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_H,
                       border=0)
    qr.add_data(url)
    qr.make(fit=True)
    return qr.get_matrix()


def draw_code(url: str, size: int, quiet: int = 4) -> Image.Image:
    """Rounded QR with ember finder eyes and an argon mark."""
    m = matrix(url)
    n = len(m)
    cell = size // (n + 2 * quiet)
    side = cell * (n + 2 * quiet)
    img = Image.new("RGB", (side, side), PAPER)
    d = ImageDraw.Draw(img)
    off = quiet * cell

    def in_finder(r: int, c: int) -> bool:
        return any(r0 <= r < r0 + 7 and c0 <= c < c0 + 7
                   for r0, c0 in ((0, 0), (0, n - 7), (n - 7, 0)))

    # centre logo keep-out (about 22 % of the width, H correction covers it)
    hole = max(5, int(n * 0.22)) | 1
    h0 = (n - hole) // 2

    def in_hole(r: int, c: int) -> bool:
        return h0 <= r < h0 + hole and h0 <= c < h0 + hole

    # argon glow sits under the modules so it never tints them
    cx = cy = side // 2
    R = int(hole * cell * 0.36)
    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse((cx - R * 1.4, cy - R * 1.4, cx + R * 1.4, cy + R * 1.4),
                                 fill=ARGON + (120,))
    glow = glow.filter(ImageFilter.GaussianBlur(R * 0.35))
    img.paste(glow, (0, 0), glow)
    d = ImageDraw.Draw(img)

    # "liquid" modules: rounded cells that melt into their neighbours.
    # Separate dots look nice but trip weaker scanners; merged runs don't.
    def dark(r: int, c: int) -> bool:
        return (0 <= r < n and 0 <= c < n and m[r][c]
                and not in_finder(r, c) and not in_hole(r, c))

    h = cell // 2
    for r in range(n):
        for c in range(n):
            if not dark(r, c):
                continue
            x, y = off + c * cell, off + r * cell
            d.rounded_rectangle((x, y, x + cell - 1, y + cell - 1),
                                radius=cell * 0.5, fill=INK)
            if dark(r, c + 1):
                d.rectangle((x + h, y, x + cell + h, y + cell - 1), fill=INK)
            if dark(r + 1, c):
                d.rectangle((x, y + h, x + cell - 1, y + cell + h), fill=INK)

    for r0, c0 in ((0, 0), (0, n - 7), (n - 7, 0)):
        x, y = off + c0 * cell, off + r0 * cell
        d.rounded_rectangle((x, y, x + 7 * cell, y + 7 * cell),
                            radius=int(cell * 0.5), fill=INK)
        d.rounded_rectangle((x + cell, y + cell, x + 6 * cell, y + 6 * cell),
                            radius=int(cell * 0.3), fill=PAPER)
        d.rounded_rectangle((x + 2 * cell, y + 2 * cell, x + 5 * cell, y + 5 * cell),
                            radius=int(cell * 0.25), fill=EYE)

    # argon mark: an ion with an orbiting electron
    d.ellipse((cx - R, cy - R, cx + R, cy + R), fill=BG)
    d.ellipse((cx - R * .55, cy - R * .55, cx + R * .55, cy + R * .55), fill=ARGON)
    d.arc((cx - R * .82, cy - R * .82, cx + R * .82, cy + R * .82),
          start=200, end=330, fill=ION, width=max(2, R // 14))
    e = R * .1
    ex, ey = cx + R * .82 * 0.866, cy - R * .82 * 0.5
    d.ellipse((ex - e, ey - e, ex + e, ey + e), fill=ION)
    return img


def poster(url: str) -> Image.Image:
    W, H = 1600, 2000
    img = Image.new("RGB", (W, H), BG)

    # warm furnace glow behind the card
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((180, 420, 1420, 1720), fill=EMBER + (70,))
    gd.ellipse((700, 300, 1500, 1100), fill=ARGON + (55,))
    glow = glow.filter(ImageFilter.GaussianBlur(190))
    img.paste(glow, (0, 0), glow)
    d = ImageDraw.Draw(img)

    mono = font("consola.ttf", 34)
    d.text((W // 2, 150), "S C A N   T O   O P E N", font=mono, fill=EMBER,
           anchor="mm")
    title = font("Marcellus-Regular.ttf", 190)
    tw_plas = d.textlength("Plas", font=title)
    tw_mix = d.textlength("Mix", font=title)
    x0 = (W - tw_plas - tw_mix) / 2
    d.text((x0, 300), "Plas", font=title, fill=PAPER, anchor="lm")
    d.text((x0 + tw_plas, 300), "Mix", font=title, fill=EMBER, anchor="lm")
    sub = font("AlegreyaSans-Regular.ttf", 50)
    d.text((W // 2, 440), "what a gas becomes at 100 000 kelvin",
           font=sub, fill=MUTED, anchor="mm")

    code = draw_code(url, 1040)
    cw = code.width
    card = (W - cw) // 2 - 44, 540, (W + cw) // 2 + 44, 540 + cw + 88
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle(
        (card[0], card[1] + 30, card[2], card[3] + 30), 64, fill=(0, 0, 0, 170))
    shadow = shadow.filter(ImageFilter.GaussianBlur(40))
    img.paste(shadow, (0, 0), shadow)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle(card, 64, fill=PAPER)
    img.paste(code, ((W - cw) // 2, 584))

    short = url.replace("https://", "").replace("http://", "").rstrip("/")
    d.text((W // 2, card[3] + 110), short, font=font("consola.ttf", 46),
           fill=ION, anchor="mm")
    d.text((W // 2, card[3] + 190),
           "Ar · H₂ · He · N₂ · O₂   ·   500 K → 100 000 K",
           font=font("AlegreyaSans-Medium.ttf", 44), fill=PAPER, anchor="mm")

    # emission-line strip along the bottom, like the title screen
    lines = [(415, ARGON), (420, ARGON), (427, ARGON), (434, (120, 110, 255)),
             (480, ION), (488, ION), (696, (255, 60, 60)), (706, (255, 60, 60)),
             (727, (230, 40, 40)), (738, (230, 40, 40)), (750, (210, 30, 30)),
             (763, (200, 25, 25))]
    for wl, col in lines:
        x = int((wl - 380) / 400 * W)
        d.rectangle((x, H - 46, x + 5, H), fill=col)
    d.text((W // 2, H - 100), "Mohammad Faiz Khan  ·  K1-MET GmbH",
           font=font("AlegreyaSans-Regular.ttf", 36), fill=MUTED, anchor="mm")
    return img


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    url = sys.argv[1].strip()
    OUT.mkdir(exist_ok=True)
    poster(url).save(OUT / "plasmix_qr.png", optimize=True)
    draw_code(url, 1200).save(OUT / "plasmix_qr_plain.png", optimize=True)
    print(f"wrote {OUT / 'plasmix_qr.png'} and plasmix_qr_plain.png for {url}")


if __name__ == "__main__":
    main()
