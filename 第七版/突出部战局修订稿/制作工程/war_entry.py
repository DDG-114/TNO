"""按宣战电讯显色。片头的归属和战线时钟仍由母版提供。"""

from bisect import bisect_right
from functools import lru_cache

from PIL import Image

import eastmap as geo
import film6 as film


DECLARATION = ("1975.07.14", 0)
CAUCASUS_DECLARATION = ("1975.07.14", 1)
SOVIET_IDS = (geo.FREE, geo.KAZSSR)
GROUPS = (
    SOVIET_IDS, (geo.REICH,), (geo.MOS,), (geo.OST,), (geo.UKR,),
    (geo.GOT,), (geo.POL0,), (geo.CAU,),
)

# 陆地内部的中位采样，来自《Operation Deep Freeze》发布政治图。
# 哥特兰用图中克里米亚地区的色调，辖区范围仍以本片的开战设定为准。
# https://www.reddit.com/r/TNOmod/comments/1hebsli/operation_deep_freeze_launches_december_22/
TNO_GERMAN = {
    geo.REICH: (7, 13, 18), geo.MOS: (29, 34, 42), geo.OST: (34, 40, 45),
    geo.UKR: (32, 40, 49), geo.GOT: (19, 26, 31), geo.POL0: (21, 28, 34),
    geo.CAU: (39, 42, 44),
}
TNO_NEIGHBORS = {
    geo.ROM: (132, 118, 98), geo.HUN: (83, 65, 64), geo.BUL: (46, 44, 49),
    geo.SLO: (33, 37, 46), geo.DNK: (43, 27, 33), geo.NOR: (55, 54, 59),
    geo.NLD: (35, 39, 42),
}


def projected_color(rgb):
    # 统一抬高暗部，适配本片地形阴影和海水的亮度。
    return tuple(round(10 + .9 * channel) for channel in rgb)


WAR_COLOR_OVERRIDES = {
    **{owner: projected_color(rgb) for owner, rgb in TNO_NEIGHBORS.items()},
    # 高加索参战后转为接近莫斯科、东方专员辖区的深蓝灰。
    geo.CAU: (56, 62, 66),
}

WARTIME_PALETTE = tuple(
    WAR_COLOR_OVERRIDES.get(owner, tuple(int(c) for c in rgb))
    for owner, rgb in enumerate(geo.PALETTE)
)


def schedule(declaration, caucasus_declaration):
    """德国本土与各辖区共用第一条电讯，高加索使用同日第二条电讯。"""
    interval = caucasus_declaration - declaration
    count = len(GROUPS) - 1
    return tuple(declaration + round(index * interval / count) for index in range(count + 1))


def state_at(starts, frame):
    count = bisect_right(starts, frame)
    if count == 0:
        return 0, 1.0
    fade_frames = min(round(.52 * film.FPS), (starts[1] - starts[0]) // 2)
    elapsed = frame - starts[count - 1] + 1
    return count, film.progress_ease(elapsed / fade_frames)


@lru_cache(maxsize=len(GROUPS) + 1)
def _paint_options(count):
    active = tuple(owner for group in GROUPS[:count] for owner in group)
    palette = list(WARTIME_PALETTE)
    for owner, rgb in TNO_GERMAN.items():
        if owner not in active:
            palette[owner] = projected_color(rgb)
    if not count:
        palette[geo.FREE] = (115, 78, 82)
        palette[geo.KAZSSR] = (124, 91, 85)
    return {"palette": tuple(palette), "opposing_ids": tuple(owner for owner in active if owner not in SOVIET_IDS)}


@lru_cache(maxsize=12)
def _main_plate(beat, count):
    source = film.atlas()
    scene = film.BEATS[beat]
    owner = film.screen_control(beat, scene.start)
    plate = source._paint(owner, scene.date, **_paint_options(count))
    return source._map_markers(plate, owner, scene.date, cities_only=True)


@lru_cache(maxsize=3)
def _caucasus_plate(beat, count):
    return film.draw_caucasus_view(beat, CAUCASUS_DECLARATION[1], **_paint_options(count))


def render(plate, beat, state):
    count, progress = state
    current = plate(beat, count)
    if progress == 1:
        return current
    return Image.blend(plate(beat, count - 1), current, progress)


def main(beat, state):
    return render(_main_plate, beat, state)


def caucasus(beat, state):
    return render(_caucasus_plate, beat, state)
