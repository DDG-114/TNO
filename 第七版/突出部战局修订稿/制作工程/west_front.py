"""勒热夫—维亚济马，1976 年秋。给经纬网中的各地安排连续的换色时间。

10 月南北两片地区先后转红，中间的德控弧保留西侧出口。11 月弧顶先
撤，维亚济马至斯摩棱斯克仍然连通。12 月 4 日的接收与原年表重合。
大陆图和放大图都使用 apply 返回的同一张控制区栅格。
"""
from bisect import bisect_right
from functools import lru_cache

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

import eastmap
from film6 import REPORT_TIMES

BOUNDS = (31.65, 54.58, 36.75, 56.62)
DATES = ('1976.09.19', '1976.10.07', '1976.10.24',
         '1976.11.03', '1976.11.20', '1976.12.04')
FRAMES = tuple(REPORT_TIMES[day][0] for day in DATES)
NEXT_MAP = '1976.12.22'

# 剪辑参考点。在 12 月 4 日以前，两城之间的德控陆地属于同一连通区域。
REAR_CITY = (32.0453, 54.7826)   # 斯摩棱斯克
WITHDRAWAL_CITY = (34.297, 55.214)   # 维亚济马
TIP_SAMPLE = (35.18, 55.53)   # 10 月尚由德方控制，11 月撤离
SHOULDER_SAMPLES = ((34.55, 55.88), (35.40, 55.15))

# 行是母版中的战报时刻；列是从南到北的纬带。值是该纬带红色推进的
# 西界。两肩的最大位移错开，10 月下旬才出现清楚的东向弧。取景范围
# 以外，两端折回原苏方腹地，接入母版同一时刻的战线。
_LATITUDES = (54.76, 54.93, 55.04, 55.14, 55.25, 55.36, 55.50,
              55.61, 55.73, 55.87, 56.00, 56.13, 56.27, 56.39)
_LIMITS = (
    (39.3, 39.1, 38.7, 38.1, 37.3, 36.9, 36.7, 36.4, 36.0, 35.9, 35.5, 35.2, 35.3, 36.9),
    (39.3, 38.0, 35.85,35.34,35.42,35.62,35.90,35.59,35.03,34.38,34.14,34.10,34.60,36.9),
    (39.3, 37.6, 35.31,34.66,34.83,35.28,35.76,35.48,34.58,33.85,33.75,33.84,34.45,36.9),
    (39.3, 37.1, 35.10,34.53,34.60,34.75,34.77,34.61,34.10,33.56,33.45,33.65,34.15,36.9),
    (39.3, 37.0, 34.91,34.48,34.49,34.50,34.51,34.49,34.06,33.43,33.32,33.52,34.07,36.9),
    (39.3, 36.8, 34.80,34.40,34.39,34.39,34.39,34.36,33.95,33.38,33.26,33.48,34.00,36.9),
)


def active(source_frame):
    return FRAMES[0] < source_frame < REPORT_TIMES[NEXT_MAP][0]


@lru_cache(maxsize=2)
def _plate(atlas):
    region = ((atlas.lat >= _LATITUDES[0] - .04) & (atlas.lat <= _LATITUDES[-1] + .04)
              & (atlas.lon >= 32.8) & (atlas.lon <= 39.35))
    rows, cols = np.where(region)
    tile = np.s_[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    # Intersect the original two dated states. An earlier change can only use
    # an area included in the final reception and formerly in German hands.
    before = atlas.control(DATES[0], peripheries=False)[tile]
    after = atlas.control(DATES[-1], peripheries=False)[tile]
    changed = after == eastmap.MIL
    # The old outline leaves two pixels disconnected east of Vyazma. They
    # are already surrounded by the revised land front. Carry them forward
    # to the next registered map so they never reappear as a phantom pocket.
    _, labels, stats, _ = cv2.connectedComponentsWithStats((~changed).astype('uint8'), connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] <= 4
    small[0] = False
    small[labels[0, :]] = small[labels[-1, :]] = False
    small[labels[:, 0]] = small[labels[:, -1]] = False
    specks = small[labels] & (atlas.control(NEXT_MAP, peripheries=False)[tile] == eastmap.MIL)
    eligible = (region[tile] & (atlas.land[tile] > 115) & (changed | specks)
                & np.isin(before, eastmap.GERMAN_IDS))
    lat = atlas.lat_warp[tile]
    lon = atlas.lon_warp[tile]
    eligible &= (lat >= _LATITUDES[0]) & (lat <= _LATITUDES[-1])
    outlines = np.stack([PchipInterpolator(_LATITUDES, limits)(lat).astype('float32')
                         for limits in _LIMITS])
    # City transfers carry their own exact native cue. Neither an adjacent
    # shoulder nor the moving arc may advance the city-center announcement.
    for city in ('rzhev', 'vyazma', 'zubtsov'):
        eligible &= ~atlas._city_area(city, 9)[tile]
    return tile, eligible, lon, outlines, specks


def apply(atlas, owner, source_frame):
    if not active(source_frame):
        return owner
    tile, eligible, lon, outlines, specks = _plate(atlas)
    if source_frame >= FRAMES[-1]:
        reached = specks & (lon >= outlines[-1])
    else:
        stage = bisect_right(FRAMES, source_frame) - 1
        progress = (source_frame - FRAMES[stage]) / (FRAMES[stage + 1] - FRAMES[stage])
        eased = progress * progress * (3 - 2 * progress)
        limit = outlines[stage] + (outlines[stage + 1] - outlines[stage]) * eased
        reached = lon >= limit
    transfer = eligible & reached & np.isin(owner[tile], eastmap.GERMAN_IDS)
    if not transfer.any():
        return owner
    revised = owner.copy()
    revised[tile][transfer] = eastmap.MIL
    return revised
