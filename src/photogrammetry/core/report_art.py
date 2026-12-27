"""The painted parts of the report: the cover banner and the heading bands.

They are pictures because Qt's rich text has no gradients or rounded corners.
Each carries its words in the alt text.
"""

from __future__ import annotations

import base64
import io
from functools import lru_cache
from html import escape
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

WIDTH = 660
SCALE = 3  # drawn this much larger than shown, so print stays sharp
DEEP, LEAF, FRESH = (31, 74, 50), (47, 107, 67), (86, 152, 104)
PALE, TINT, CORAL = (195, 226, 200), (226, 241, 228), (242, 105, 92)
TILE = (31, 90, 62)  # the logo's background
LOGO = Path(__file__).resolve().parent.parent / "resources" / "logo.png"


def _font(names: tuple[str, ...], size: float):
    for name in names:
        try:
            return ImageFont.truetype(name, round(size * SCALE))
        except OSError:
            continue
    return ImageFont.load_default(round(size * SCALE))


def _serif(size):
    return _font(("georgiab.ttf", "DejaVuSerif-Bold.ttf"), size)


def _sans(size, bold=False):
    return _font(("seguisb.ttf", "DejaVuSans-Bold.ttf") if bold
                 else ("segoeui.ttf", "DejaVuSans.ttf"), size)


def _gradient(width: int, height: int, left, right) -> Image.Image:
    ramp = Image.linear_gradient("L").rotate(90).resize((width, height))
    return Image.composite(Image.new("RGB", (width, height), right),
                           Image.new("RGB", (width, height), left), ramp)


def _rounded(picture: Image.Image, radius: float) -> Image.Image:
    """Corners cut to the white of the paper."""
    mask = Image.new("L", picture.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, picture.width - 1, picture.height - 1),
                                           radius * SCALE, fill=255)
    return Image.composite(picture, Image.new("RGB", picture.size, "white"), mask)


def _flower(picture: Image.Image, x: float, y: float, size: float, colour, opacity: float = 1.0,
            turn: float = 0) -> None:
    """The logo's squares in one colour, centred at (x, y)."""
    side = round(size * SCALE)
    with Image.open(LOGO) as logo:
        shape = logo.convert("RGBA").resize((side, side), Image.LANCZOS).rotate(turn, Image.BICUBIC)
    # Laid on the tile's colour first, so its soft edges don't count as squares.
    colours = Image.alpha_composite(Image.new("RGBA", shape.size, (*TILE, 255)), shape).convert("RGB")
    squares = ImageChops.difference(colours, Image.new("RGB", shape.size, TILE)).convert("L")
    mask = ImageChops.multiply(shape.getchannel("A"), squares.point(lambda d: min(max(d - 24, 0) * 8, 255)))
    mask = mask.point(lambda a: round(a * opacity))
    picture.paste(Image.new("RGB", shape.size, colour),
                  (round(x * SCALE - side / 2), round(y * SCALE - side / 2)), mask)


def _text(draw, x: float, y: float, text: str, font, colour, anchor="lm", room: float = 0) -> None:
    if room:
        while len(text) > 1 and draw.textlength(text, font=font) > room * SCALE:
            text = text[:-2].rstrip() + "…"
    draw.text((x * SCALE, y * SCALE), text, font=font, fill=colour, anchor=anchor)


def _img(picture: Image.Image, alt: str) -> str:
    data = io.BytesIO()
    picture.save(data, "PNG", optimize=True)
    return (f"<img alt='{escape(alt, quote=True)}' width='{picture.width // SCALE}' "
            f"height='{picture.height // SCALE}' "
            f"src='data:image/png;base64,{base64.b64encode(data.getvalue()).decode()}'>")


def banner(title: str, subtitle: str, detail: str) -> str:
    """The top of the report: the project's name over deep green, with blooms."""
    w, h = WIDTH, 132
    picture = _gradient(w * SCALE, h * SCALE, DEEP, FRESH)
    _flower(picture, 600, 34, 190, (255, 255, 255), 0.10, 18)
    _flower(picture, 505, 126, 110, (255, 255, 255), 0.08, -12)
    _flower(picture, 654, 128, 90, CORAL, 0.55, 40)
    _flower(picture, 52, 58, 64, CORAL)
    draw = ImageDraw.Draw(picture)
    _text(draw, 100, 46, title, _serif(29), (255, 255, 255), room=430)
    _text(draw, 101, 80, subtitle, _sans(13, True), PALE, room=450)
    _text(draw, 101, 101, detail, _sans(11), PALE, room=450)
    draw.rectangle((0, (h - 6) * SCALE, w * SCALE, h * SCALE), fill=CORAL)
    return _img(_rounded(picture, 14), f"{title}. {subtitle}. {detail}")


@lru_cache(maxsize=64)
def band(title: str) -> str:
    """A main heading."""
    w, h = WIDTH, 38
    picture = _gradient(w * SCALE, h * SCALE, LEAF, FRESH)
    _flower(picture, 640, 8, 62, (255, 255, 255), 0.14, 24)
    _flower(picture, 22, 19, 22, CORAL)
    draw = ImageDraw.Draw(picture)
    _text(draw, 42, 19, title, _sans(15, True), (255, 255, 255), room=570)
    return _img(_rounded(picture, 9), title)


@lru_cache(maxsize=64)
def subband(title: str) -> str:
    """A smaller heading."""
    w, h = WIDTH, 27
    picture = Image.new("RGB", (w * SCALE, h * SCALE), TINT)
    draw = ImageDraw.Draw(picture)
    draw.rectangle((0, 0, 5 * SCALE, h * SCALE), fill=CORAL)
    _text(draw, 16, 13.5, title, _sans(11.5, True), DEEP, room=630)
    return _img(_rounded(picture, 6), title)
