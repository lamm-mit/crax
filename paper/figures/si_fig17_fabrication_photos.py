#!/usr/bin/env python3
"""SI Fig. S17, fabrication and broken solids: (a) a printed build plate, (b) fan drying, (c) UV post-cure, (d) finished
specimens, (e) broken flat solids, (f) a broken vertical solid beside five lattices.

Data: data/printed/photos/ (1600-px previews; the full-resolution TIFFs used for the published figure are in the Zenodo
record, fabrication_photos). Output: out/si_fig17_fabrication_photos.jpg / .png / .pdf at 300 dpi, 17.8 cm wide.
"""
from PIL import Image, ImageDraw, ImageFont, ImageOps

import style as st

NAME = "si_fig17_fabrication_photos"
PH = st.DATA / "printed" / "photos"
DPI = 300
W_CM, GAP = 17.8, 18                     # page width; gap between panels (px)
W = round(W_CM / 2.54 * DPI)
ROWS = [  # (file, crop box as fractions l, t, r, b)
    [("fabrication_2366.jpg", (0.05, 0.02, 0.95, 0.98)),
     ("fabrication_2384.jpg", (0.0, 0.08, 1.0, 0.92)),
     ("fabrication_2378.jpg", (0.0, 0.04, 1.0, 0.96))],
    [("fabrication_2459.jpg", (0.08, 0.05, 0.92, 0.95)),
     ("solids_fracture_2510.jpg", (0.03, 0.02, 0.97, 0.98)),
     ("solids_fracture_2508.jpg", (0.0, 0.0, 1.0, 1.0))],
]


def load(f, box):
    im = ImageOps.exif_transpose(Image.open(PH / f)).convert("RGB")
    w, h = im.size
    return im.crop((round(box[0] * w), round(box[1] * h), round(box[2] * w), round(box[3] * h)))


def main():
    bold = st.font_file(bold=True)
    font = ImageFont.truetype(str(bold), round(8 / 72 * DPI)) if bold else ImageFont.load_default()
    rows, letters = [], iter("abcdef")
    for row in ROWS:
        ims = [load(f, b) for f, b in row]
        asp = [im.width / im.height for im in ims]                 # common height: the row fills the page width
        h = round((W - GAP * (len(ims) - 1)) / sum(asp))
        ims = [im.resize((round(a * h), h), Image.LANCZOS) for im, a in zip(ims, asp)]
        r = Image.new("RGB", (W, h), "white")
        x = 0
        for im in ims:
            r.paste(im, (x, 0))
            d = ImageDraw.Draw(r)
            lt = next(letters)
            bb = d.textbbox((0, 0), lt, font=font)
            d.rectangle((x, 0, x + bb[2] + 18, bb[3] + 14), fill="white")
            d.text((x + 8, 4), lt, font=font, fill="black")
            x += im.width + GAP
        rows.append(r)
    H = sum(r.height for r in rows) + GAP * (len(rows) - 1)
    fig = Image.new("RGB", (W, H), "white")
    y = 0
    for r in rows:
        fig.paste(r, (0, y))
        y += r.height + GAP
    st.OUT.mkdir(parents=True, exist_ok=True)
    fig.save(st.OUT / f"{NAME}.jpg", quality=90, dpi=(DPI, DPI))
    fig.save(st.OUT / f"{NAME}.png", dpi=(DPI, DPI))
    fig.save(st.OUT / f"{NAME}.pdf", resolution=DPI)
    print("wrote", (st.OUT / NAME).relative_to(st.REPO), fig.size, f"{fig.height / DPI * 2.54:.1f} cm tall")


if __name__ == "__main__":
    main()
