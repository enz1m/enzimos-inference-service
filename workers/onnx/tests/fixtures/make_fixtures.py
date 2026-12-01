#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Renders the synthetic test fixtures (run with python3 -I; needs Pillow).

Text is drawn with Liberation Sans (SIL OFL 1.1) from the build host; the
committed PNGs are the outputs, so tests never need the font.
"""
import sys
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/liberation/LiberationSans-Regular.ttf"
BOLD = "/usr/share/fonts/liberation/LiberationSans-Bold.ttf"
out = sys.argv[1] if len(sys.argv) > 1 else "."


def page():
    img = Image.new("RGB", (900, 520), "white")
    d = ImageDraw.Draw(img)
    head = ImageFont.truetype(BOLD, 34)
    body = ImageFont.truetype(FONT, 22)
    small = ImageFont.truetype(FONT, 15)
    d.text((40, 30), "Quarterly Garden Report", font=head, fill="black")
    left = ["Tomatoes ripened early", "this summer and the", "harvest doubled."]
    right = ["Carrots need deeper", "soil and more water", "before next spring."]
    for i, t in enumerate(left):
        d.text((40, 110 + i * 32), t, font=body, fill=(20, 20, 20))
    for i, t in enumerate(right):
        d.text((480, 110 + i * 32), t, font=body, fill=(20, 20, 20))
    d.text((40, 300), "Total cost: $42.50 on 2026-11-30", font=body, fill="black")
    d.text((40, 470), "Printed by the allotment committee, page 7", font=small, fill=(60, 60, 60))
    img.save(f"{out}/ocr-page.png", optimize=True)
    with open(f"{out}/ocr-page.txt", "w") as f:
        f.write("Quarterly Garden Report\n\n" + "\n".join(left) + "\n\n" + "\n".join(right)
                + "\n\nTotal cost: $42.50 on 2026-11-30\n\nPrinted by the allotment committee, page 7\n")


def rotated():
    img = Image.new("RGB", (640, 360), (235, 240, 250))
    layer = Image.new("RGBA", (520, 60), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.text((10, 10), "Rotated label reads fine", font=ImageFont.truetype(FONT, 30), fill="black")
    layer = layer.rotate(12, expand=True, resample=Image.BICUBIC)
    img.paste(layer, (50, 120), layer)
    img.save(f"{out}/ocr-rotated.png", optimize=True)


def disc():
    # A saturated disc on a soft gradient: the obvious salient subject.
    w, h = 480, 320
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            px[x, y] = (200 + x * 40 // w, 205 + y * 30 // h, 210)
    d = ImageDraw.Draw(img)
    d.ellipse((170, 90, 310, 230), fill=(210, 40, 30))
    img.save(f"{out}/matte-disc.png", optimize=True)


page()
rotated()
disc()
