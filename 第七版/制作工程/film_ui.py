"""Shared drawing helpers; importing these does not load the full-film asset library."""
from datetime import date
from functools import lru_cache
from pathlib import Path
import os
import re

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
FONT = HERE / 'fonts/fusion-pixel-12px-proportional-zh_hans.otf'
SANS = '/System/Library/Fonts/Hiragino Sans GB.ttc'
MONO = '/System/Library/Fonts/Menlo.ttc'
if os.name == 'nt':
    winfonts = Path(os.environ['WINDIR']) / 'Fonts'
    SANS, MONO = winfonts / 'msyh.ttc', winfonts / 'consola.ttf'
    if not FONT.is_file():
        FONT = SANS

MAP_XY = (16, 77)
BG = (8, 16, 20)
PANEL = (11, 25, 29)
EDGE = (63, 113, 115)
FAINT = (30, 62, 65)
INK = (185, 238, 221)
MUTED = (148, 190, 181)


@lru_cache(maxsize=14)
def font(file: Path | str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(file), size)


def plaque(draw: ImageDraw.ImageDraw, rectangle: tuple[int, int, int, int], fill=None, edge=EDGE):
    x, y, right, bottom = rectangle
    corners = (
        (x + 6, y), (right - 6, y), (right, y + 6), (right, bottom - 6),
        (right - 6, bottom), (x + 6, bottom), (x, bottom - 6), (x, y + 6),
    )
    draw.polygon(corners, fill=fill)
    draw.line(corners + (corners[0],), fill=edge, width=1)


def wrap(body: str, face: ImageFont.FreeTypeFont, extent: int) -> list[str]:
    # Model and faction names travel together, alongside normal Chinese line breaks.
    words = re.findall(r'[A-Za-z0-9А-Яа-яЁё]+(?:[.\-][A-Za-z0-9А-Яа-яЁё]+)*|.', body)
    lines = ['']
    for word in words:
        trial = lines[-1] + word
        trailing = word in '，。！？、；：）》」”' and face.getlength(trial) <= extent + 16
        if not lines[-1] or face.getlength(trial) <= extent or trailing:
            lines[-1] = trial
        else:
            if lines[-1][-1:] in '「《（“':
                lines[-1], word = lines[-1][:-1], lines[-1][-1:] + word
            lines.append(word.lstrip())
    return [line.rstrip() for line in lines if line.strip()]


@lru_cache(maxsize=64)
def date_strip(story_date: date) -> Image.Image:
    strip = Image.new('RGB', (164, 33), (12, 27, 32))
    draw = ImageDraw.Draw(strip)
    draw.text((0, 16), story_date.strftime('%Y.%m.%d'), font=font(MONO, 27), fill=INK, anchor='lm')
    return strip
