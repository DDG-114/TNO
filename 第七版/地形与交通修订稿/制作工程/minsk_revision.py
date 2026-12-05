"""给明斯克镜头的北缘、东缘和南缘分别安排动画节奏。"""

from bisect import bisect_right
from functools import lru_cache, wraps

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

import eastmap as geo
import film6 as film


OPEN = film.REPORT_TIMES['1977.07.03'][1]
CLOSE = film.REPORT_TIMES['1977.08.12'][2]
BEAT_STARTS = tuple(beat.start for beat in film.BEATS)


def smooth(value):
    value = np.clip(value, 0, 1)
    return value * value * (3 - 2 * value)


def signed_distance(held):
    field = held.astype(np.uint8)
    return (cv2.distanceTransform(field, cv2.DIST_L2, 5)
            - cv2.distanceTransform(1 - field, cv2.DIST_L2, 5))


@lru_cache(maxsize=1)
def timeline(base_control):
    atlas = film.atlas()
    # 裁切框周围留出底图，使距离计算同时看得到原战线的两侧。
    bounds = (atlas.lon > 22.4) & (atlas.lon < 33.9) & (atlas.lat > 50.7) & (atlas.lat < 57.7)
    ys, xs = np.nonzero(bounds)
    region = np.s_[ys.min():ys.max()+1, xs.min():xs.max()+1]
    first = base_control(bisect_right(BEAT_STARTS, OPEN)-1, OPEN)[region]
    last = base_control(bisect_right(BEAT_STARTS, CLOSE)-1, CLOSE)[region]
    lat, lon = atlas.lat[region], atlas.lon[region]
    eligible = (np.isin(first, geo.GERMAN_IDS) & (last == geo.MIL) & (atlas.land[region] > 115))

    # 城市、邻国和停火安排仍由获批的原始地图控制；靠近镜头和行政范围
    # 的边缘逐渐交回原画面，避免在投影上截出方框或另一条行政线。
    jurisdiction = (atlas.domains['blr'][region] & ~atlas.domains['pol'][region]
                    & (lat > 51.38) & (lat < 55.78) & (lon > 24.38) & (lon < 32.35))
    inside = cv2.distanceTransform(jurisdiction.astype(np.uint8), cv2.DIST_L2, 5)
    margin = smooth((inside-1) / 13)
    eligible &= margin > 0

    # 同一个地点以它到起、止两幅轮廓的距离决定先后。相对于终幅轮廓
    # 的进度连续变化，挑选明斯克的北肩、东面和南缘不会切出水平接缝。
    # 湖面另由底图绘制。计算轮廓距离时延伸岸线颜色穿过水面，防止
    # 湖泊本身被当成德控区，留下湖边最后才变色的小环。
    dry = atlas.land[region] > 115
    shores = tuple(distance_transform_edt(~dry, return_distances=False, return_indices=True))
    initial_line = signed_distance(np.isin(first[shores], tuple(geo.WAR_IDS)))
    final_line = signed_distance(np.isin(last[shores], tuple(geo.WAR_IDS)))
    travel = np.maximum(.5, -initial_line)
    remaining = np.maximum(.5, final_line)
    phase = travel / (travel + remaining)
    inclined_lat = lat + .14 * np.tanh((28.3-lon) / 1.6)
    north = smooth((inclined_lat-53.65) / 1.12)
    south = smooth((53.70-inclined_lat) / 1.12)
    onset = .25 - .25*north + .22*south
    finish = .76 - .33*north + .22*south
    arrival = onset + (finish-onset) * phase
    return region, first, eligible, margin, arrival, dry, shores


def install():
    base_control = film.screen_control
    if getattr(base_control, '_minsk_revision', False):
        return

    @wraps(base_control)
    def control(beat, frame):
        owner = base_control(beat, frame)
        if not OPEN < frame < CLOSE:
            return owner
        region, first, eligible, margin, arrival, dry, shores = timeline(base_control)
        original = owner[region]
        held = np.isin(original, tuple(geo.WAR_IDS))
        revised = held.copy()
        revised[eligible] = arrival[eligible] <= (frame-OPEN)/(CLOSE-OPEN)

        if np.array_equal(held, revised):
            return owner
        # 用轮廓距离交融两段画面。所有权始终是一条线的两侧，没有两条
        # 半透明描边；同一张图同时送往主图和固定的白俄罗斯局部窗口。
        original_edge = signed_distance(held[shores])
        revised_edge = signed_distance(revised[shores])
        visible = ((1-margin)*original_edge + margin*revised_edge) >= 0
        # 岸边的一个像素有时隔水先变色；已与原控制区相连时才显示。
        count, labels = cv2.connectedComponents(np.uint8(visible & dry), connectivity=8)
        linked = np.zeros(count, bool)
        linked[np.unique(labels[held & visible & dry])] = True
        linked[0] = False
        visible &= held | linked[labels]
        changed = eligible & (held != visible)
        if not np.any(changed):
            return owner
        output = owner.copy()
        tile = output[region]
        tile[changed] = np.where(visible[changed], geo.MIL, first[changed])
        return output

    control._minsk_revision = True
    film.screen_control = control
