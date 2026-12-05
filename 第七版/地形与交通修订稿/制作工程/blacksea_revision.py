"""黑海港口局部镜头与捷列克河谷。各镜头沿用影片原帧的控制色。"""
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

import battle_screen as screen
import eastmap as geo
import film6 as film


REOPEN = ('1977.06.27', 1)
LANDING = ('1977.07.13', 1)
PORT = ('1977.07.19', 1)
LINK = ('1977.08.12', 2)
VALLEY = ('1977.08.30', 0)
COAST_CUES = (REOPEN, LANDING, PORT, LINK)
TOP = 215
SEA_INK = (120, 182, 194)
PALE = (218, 228, 215)
DARK = (12, 27, 31)
WARM = (246, 188, 151)

# 港口镜头与旧库班镜头同投影、同海岸和控制图。点位单独编排以避开海岸和城市文字。
screen.BOUNDS.update({
    'sevastopol_port': (32.58, 44.15, 34.66, 45.22),
    'kuban_ports': screen.BOUNDS['kuban'],
    'blacksea_locator': (32.66, 44.10, 39.52, 45.60),
    'terek_valley': (43.50, 42.50, 45.94, 43.79),
})
for sector in ('sevastopol_port', 'kuban_ports', 'blacksea_locator', 'terek_valley'):
    screen.VIEW_CITIES[sector] = ()

# Natural Earth 1:10m Europe rivers, Terek. 全球版河网省略了这条河。
# https://github.com/nvkelso/natural-earth-vector/blob/master/geojson/ne_10m_rivers_europe.geojson
# 按 0.006 度容差概化，保留窗口以外相邻的点，使河道自然穿出画面。
TEREK = (
    (44.2552, 42.632), (44.2844, 42.668), (44.3963, 42.6038), (44.4976, 42.5804),
    (44.617, 42.6361), (44.6326, 42.6547), (44.6375, 42.6811), (44.6288, 42.7532),
    (44.6438, 42.8434), (44.6348, 42.8917), (44.683, 42.9977), (44.6687, 43.0534),
    (44.6507, 43.0822), (44.5568, 43.1662), (44.447, 43.2216), (44.2827, 43.2717),
    (44.2562, 43.2858), (44.1795, 43.3623), (44.1444, 43.5473), (44.0978, 43.6029),
    (44.1009, 43.6305), (44.1218, 43.6562), (44.2175, 43.7339), (44.2564, 43.7402),
    (44.2759, 43.734), (44.3103, 43.6877), (44.3324, 43.6806), (44.3919, 43.694),
    (44.4922, 43.6979), (44.5718, 43.7195), (44.626, 43.7207), (44.6924, 43.7418),
    (44.7144, 43.7636), (44.7329, 43.7639), (44.8395, 43.7142), (44.8389, 43.6826),
    (44.8611, 43.6687), (44.8972, 43.6643), (44.9326, 43.6703), (45.0081, 43.7142),
    (45.0594, 43.7178), (45.0867, 43.6962), (45.1201, 43.7025), (45.193, 43.6843),
    (45.2454, 43.6369), (45.2707, 43.6273), (45.3811, 43.6327), (45.5221, 43.5758),
    (45.7515, 43.5346), (45.9954, 43.4291), (46.1115, 43.462), (46.1746, 43.4477),
    (46.2341, 43.4174), (46.3164, 43.443), (46.3968, 43.4953), (46.4357, 43.551),
    (46.4491, 43.6216), (46.4943, 43.686), (46.5559, 43.7294), (46.7323, 43.7494),
    (46.7759, 43.7672), (46.8548, 43.7661), (46.9241, 43.7524), (47.0226, 43.7954),
    (47.167, 43.8129), (47.2437, 43.8052), (47.3501, 43.7529), (47.3701, 43.7495),
    (47.4187, 43.7653), (47.4694, 43.76),
)


def screen_xy(sector, lon, lat):
    x, y, w, h = screen.window(sector)
    a, b = film.atlas().project(lon, lat)
    return (a - x + .5) * screen.WIDTH / w - .5, (b - y + .5) * screen.HEIGHT / h - .5


@lru_cache(maxsize=24)
def point(sector, lon, lat):
    return tuple(round(v) for v in screen_xy(sector, lon, lat))


def city(sector, key):
    return point(sector, *geo.CITIES[key][1:3])


def word(draw, pos, text, size, ink=PALE, anchor='lm'):
    draw.text(pos, text, anchor=anchor, font=film.font(film.FONT, size), fill=ink,
              stroke_width=1, stroke_fill=DARK)


def port_mark(draw, x, y, color, active=False):
    # 空心菱形在两种缩尺中一致。中心留空，岸边的控制色仍可见。
    if active:
        draw.ellipse((x-8, y-8, x+8, y+8), outline=(121, 168, 160), width=1)
    outline = [(x, y-4), (x+4, y), (x, y+4), (x-4, y), (x, y-4)]
    draw.line(outline, fill=DARK, width=4)
    draw.line(outline, fill=color, width=2)


@lru_cache(maxsize=2)
def locator(west_active):
    sector = 'blacksea_locator'
    _, shade, water, *_ = screen.geography(sector)
    area = np.zeros((*water.shape, 3), np.float32)
    area[:] = (45, 62, 61)
    area += shade[..., None] * .48
    area[water] = (15, 36, 44)
    edge = cv2.morphologyEx(water.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3,3), np.uint8))
    area[edge > 0] = (77, 106, 107)
    small = cv2.resize(np.uint8(np.clip(area, 0, 255)), film.VIEW_SIZE, interpolation=cv2.INTER_AREA)
    y0 = 127
    strip = Image.fromarray(small[y0:y0+screen.HEIGHT-TOP])
    draw = ImageDraw.Draw(strip)
    draw.line((0, 0, screen.WIDTH, 0), fill=(108, 144, 138), width=1)
    for key, active in [('sevastopol', west_active), ('novorossiysk', not west_active)]:
        x, y = city(sector, key)
        y -= y0
        ink = (208, 233, 221) if active else (145, 168, 162)
        port_mark(draw, x, y, ink, active)
        word(draw, (x+12, y), geo.CITIES[key][0], 14, ink)
    word(draw, (195, 67), '黑  海', 14, (110, 155, 164), 'mm')
    return strip


@lru_cache(maxsize=1)
def valley_overlay():
    sector = 'terek_valley'
    pts = np.array([screen_xy(sector, lon, lat) for lon, lat in TEREK])
    mask = np.zeros((screen.HEIGHT, screen.WIDTH), np.uint8)
    cv2.polylines(mask, [np.rint(pts*16).astype(np.int32)], False, 215, 2, cv2.LINE_AA, 4)
    layer = Image.new('RGBA', film.VIEW_SIZE, (77, 148, 184))
    layer.putalpha(Image.fromarray(mask))
    draw = ImageDraw.Draw(layer)
    x, y = city(sector, 'vladikavkaz')
    draw.ellipse((x-3, y-3, x+3, y+3), fill=WARM, outline=DARK)
    word(draw, (x+7, y+6), geo.CITIES['vladikavkaz'][0], 16)
    x, y = point(sector, 44.22, 43.322)
    word(draw, (x-6, y-9), '捷列克河', 15, SEA_INK, 'rm')
    x, y = point(sector, 44.55, 42.47)
    word(draw, (x, y), '大高加索山脉', 17, (189, 183, 164), 'mm')
    return layer


def inset(cue_key, frame):
    if cue_key == VALLEY:
        panel = screen.inset('terek_valley', frame).copy()
        layer = valley_overlay()
        panel.paste(layer, (0, 0), layer)
        return panel
    if cue_key not in COAST_CUES:
        return None
    west = cue_key == REOPEN
    sector = 'sevastopol_port' if west else 'kuban_ports'
    port = 'sevastopol' if west else 'novorossiysk'
    crop_y = 47 if west else 14
    panel = Image.new('RGB', film.VIEW_SIZE)
    panel.paste(screen.inset(sector, frame).crop((0, crop_y, screen.WIDTH, crop_y+TOP)), (0, 0))
    panel.paste(locator(west), (0, TOP))
    draw = ImageDraw.Draw(panel)
    x, y = city(sector, port)
    y -= crop_y
    color = PALE if cue_key == LANDING else WARM
    port_mark(draw, x, y, color, active=True)
    word(draw, (x+12, y+9), geo.CITIES[port][0], 17)
    if west:
        word(draw, (x+12, y+30), '已复航', 14, SEA_INK)
    else:
        x, y = city(sector, 'krasnodar')
        y -= crop_y
        draw.ellipse((x-3, y-3, x+3, y+3), fill=WARM if cue_key == LINK else PALE, outline=DARK)
        word(draw, (x-7, y-6), geo.CITIES['krasnodar'][0], 15, PALE, 'rm')
        if cue_key in (LANDING, PORT):
            x, y = point(sector, 37.46, 44.82)
            y -= crop_y
            draw.ellipse((x-2, y-2, x+2, y+2), fill=WARM, outline=DARK)
            word(draw, (x-5, y-10), '登陆地', 14, WARM, 'rm')
    return panel
