"""中顿河片段。两股颜色从既有战线长入，弗罗洛沃的德占地最后单独消失。"""

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

import eastmap as e
import film6 as film

# 局部图一直保持这个取景。这里的城镇点也是主图投影的点。
BOUNDS = (40.6, 48.65, 46.1, 51.05)
FROLOVO = (43.66, 49.77)
REAR = (43.75, 48.86)
SITES = (('弗罗洛沃', *FROLOVO), ('米哈伊洛夫卡', 43.24, 50.07),
         ('卡梅申', 45.41, 50.08))
OPEN, PRESS, CLOSE, SHRINK, CLEAR = (
    film.REPORT_TIMES[day][report] for day, report in (
        ('1977.01.22', 1), ('1977.02.03', 0), ('1977.02.16', 0),
        ('1977.02.23', 0), ('1977.02.27', 0)))
BEAT_STARTS = tuple(beat.start for beat in film.BEATS)
BASE_CONTROL = film.screen_control


def active(source_frame):
    return OPEN <= source_frame < CLEAR


@dataclass
class DonWindow:
    crop: tuple
    eligible: np.ndarray
    arrival: np.ndarray
    closure: float
    pocket: np.ndarray
    survival: np.ndarray
    holding_owner: np.ndarray


def local_pixel(atlas, crop, lonlat):
    x, y = map(round, atlas.project(*lonlat))
    return y - crop[0].start, x - crop[1].start


@lru_cache(maxsize=2)
def _window(atlas):
    def baseline(frame):
        return BASE_CONTROL(bisect_right(BEAT_STARTS, frame) - 1, frame)

    # 画面上一小块曲面投影。宽出的西、南缘用来核对着色是否连接原有德占区。
    in_window = ((atlas.lon >= 37.8) & (atlas.lon <= 47.0) &
                 (atlas.lat >= 48.0) & (atlas.lat <= 51.5))
    yy, xx = np.nonzero(in_window)
    crop = (slice(yy.min(), yy.max() + 1), slice(xx.min(), xx.max() + 1))
    lon, lat = atlas.lon[crop], atlas.lat[crop]
    dry = atlas.land[crop] > 115
    first, meeting, last = (baseline(t)[crop] for t in (OPEN, CLOSE, CLEAR))
    eligible = (np.isin(first, (e.MOS, e.UKR)) & np.isin(last, tuple(e.WAR_IDS)) &
                dry & in_window[crop])

    # 两条弧的根部各在原有红区。弯度及不规则缘线仍以同一幅底图的坐标计算。
    lon = lon + .022*np.sin(12.1*lat + 1.3*lon)
    meeting_y = 49.53 + .018*np.sin(9*lon - 4*lat)
    west_y = meeting_y + .085*np.sin((lon-43.68)*1.48)
    east_y = meeting_y + .052*np.sin((lon-43.68)*2.15)
    west = np.hypot((lon-38.25)/5.43, (lat-west_y)/.32)
    east = np.hypot((46.60-lon)/2.92, (lat-east_y)/.28)
    # 画到达时刻，逐帧比较，局部形状自然从原有的两侧逐渐显现。
    arrival = np.minimum(west, east)
    arrival[~eligible] = np.inf
    town = local_pixel(atlas, crop, FROLOVO)
    rear = local_pixel(atlas, crop, REAR)
    german = np.isin(meeting, e.GERMAN_IDS) & dry

    def components(level):
        return cv2.connectedComponents(np.uint8(german & (arrival > level)),
                                       connectivity=8)[1]

    # 按实际像素求两侧相接的一帧。不同地图投影之间也不依赖写死的距离阈值。
    lo, hi = .78, 1.17
    if components(lo)[town] != components(lo)[rear]:
        raise ValueError('中顿河初始南口已闭合')
    labels = components(hi)
    if not labels[town] or labels[town] == labels[rear]:
        raise ValueError('中顿河合围轮廓未闭合')
    for _ in range(30):
        middle = (hi+lo) / 2
        labels = components(middle)
        if labels[town] == labels[rear]:
            lo = middle
        else:
            hi = middle
    # 直接保存第一批令南口不通的格点的阈值，避免临界浮点取整抖动。
    closure = float(np.min(arrival[eligible & (arrival >= np.float32(hi))]))
    labels = components(closure)
    pocket = labels == labels[town]
    if not labels[town] or labels[town] == labels[rear] or np.any(pocket & ~eligible):
        raise ValueError('弗罗洛沃守区超出片段首尾的争夺范围')

    # 从袋口、外缘向城镇点缩小。最后一小块留到投降电讯出现的那一帧。
    distance = cv2.distanceTransform(np.uint8(pocket), cv2.DIST_L2, 5)
    y, x = np.indices(distance.shape)
    to_town = np.maximum(0, np.hypot(y-town[0], x-town[1])-1.25)
    survival = np.divide(distance, distance + .4*to_town,
                         out=np.zeros_like(distance), where=pocket)
    return DonWindow(crop, eligible, arrival, closure, pocket, survival, meeting.copy())


def apply(atlas, owner, source_frame):
    if not active(source_frame):
        return owner
    window = _window(atlas)
    if source_frame <= CLOSE:
        # 2月3日已能看出两侧蚀入。到2月16日电讯前最后一帧仍留南口。
        phase = np.interp(source_frame, (OPEN, PRESS, CLOSE),
                          (0., .81*window.closure, window.closure))
    else:
        phase = np.interp(source_frame, (CLOSE, SHRINK, CLEAR),
                          (window.closure, 1.12*window.closure, 1.18*window.closure))
    patch = owner[window.crop]
    advances = (window.arrival <= phase) & np.isin(patch, (e.MOS, e.UKR))
    if source_frame < CLOSE and not advances.any():
        return owner
    result = owner.copy()
    revised = result[window.crop]
    revised[advances] = e.MIL
    if source_frame >= CLOSE:
        worn = np.interp(source_frame, (CLOSE, SHRINK, CLEAR), (0., .47, 1.))
        holding = window.pocket & (window.survival > worn)
        revised[window.pocket & ~holding] = e.MIL
        revised[holding] = window.holding_owner[holding]
    return result
