"""Fixed-theater, changing-control cartography for Volga Echo II."""

from __future__ import annotations

import bisect
import json
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
LEGACY = HERE / 'base'
if str(LEGACY) not in sys.path:
    sys.path.insert(0, str(LEGACY))
import cartography as geo

W, H = 1376, 824
DURATION = 204
CAMERA = (*geo.project(36.0, 56.6), 1.28)
RED = (238, 134, 117)
BLUE = (149, 181, 187)
OCHRE = (222, 184, 115)
GREY = (174, 182, 150)
PAPER = (227, 227, 205)
INK = (20, 28, 29)
PREVIOUS = (189, 177, 146)
GAIN_RED = (172, 79, 73)
GAIN_BLUE = (64, 107, 126)
DISPUTE = (183, 143, 81)
COLOR_SOVIET = 'soviet'
COLOR_GERMAN = 'german'
COLOR_NEUTRAL = 'neutral'
COLOR_DISPUTED = 'disputed'


def locate(lon: float, lat: float) -> tuple[int, int]:
    """Return fixed map-panel pixels for a geographic point."""
    return tuple(int(round(v)) for v in geo._screen(geo.project(lon, lat), CAMERA))


CITIES = {
    'moscow': ('莫斯科', 37.6173, 55.7558),
    'vladimir': ('弗拉基米尔', 40.400, 56.130),
    'tver': ('加里宁', 35.910, 56.860),
    'zubtsov': ('祖布佐夫', 34.589349, 56.175335),
    'rzhev': ('勒热夫', 34.331, 56.262),
    'vyazma': ('维亚济马', 34.297, 55.213),
    'smolensk': ('斯摩棱斯克', 32.0453, 54.7826),
    'vitebsk': ('维捷布斯克', 30.2049, 55.1904),
    'gorky': ('高尔基', 44.002, 56.3269),
    'staritsa': ('斯塔里察', 34.93396, 56.50542),
    'ryazan': ('梁赞', 39.740, 54.630),
    'kaluga': ('卡卢加', 36.260, 54.510),
    'yaroslavl': ('雅罗斯拉夫尔', 39.880, 57.630),
    'vologda': ('沃洛格达', 39.8915, 59.2205),
    'leningrad': ('列宁格勒', 30.335, 59.934),
    'pskov': ('普斯科夫', 28.330, 57.810),
    'minsk': ('明斯克', 27.5615, 53.9022),
    'novgorod': ('诺夫哥罗德', 31.270, 58.520),
    'bryansk': ('布良斯克', 34.360, 53.250),
    'tula': ('图拉', 37.620, 54.190),
    'orel': ('奥廖尔', 36.070, 52.970),
    'tambov': ('坦波夫', 41.450, 52.730),
    'riga': ('里加', 24.1052, 56.9496),
    'tallinn': ('塔林', 24.7536, 59.4370),
    'helsinki': ('赫尔辛基', 24.9384, 60.1699),
    'petrozavodsk': ('彼得罗扎沃茨克', 34.3469, 61.7849),
    'velikiye': ('大卢基', 30.540, 56.340),
    'cherepovets': ('切列波韦茨', 37.900, 59.130),
    'kostroma': ('科斯特罗马', 40.930, 57.770),
    'ivano': ('伊万诺沃', 40.970, 57.000),
    'mur': ('穆罗姆', 42.050, 55.570),
    'penza': ('奔萨', 45.000, 53.190),
    'kazan': ('喀山', 49.100, 55.780),
    'vilnius': ('维尔纽斯', 25.2797, 54.6872),
    'kursk': ('库尔斯克', 36.190, 51.730),
    'mozhaysk': ('莫扎伊斯克', 36.028, 55.503),
}
CITY_POS = {city: locate(lon, lat) for city, (_, lon, lat) in CITIES.items()}
# A story marker in the fictional contact zone, not an actual settlement.
SPECIAL = {'july_strip': locate(35.45, 56.1), 'bolshaya': locate(35.45, 56.1)}


def locate_city(city: str) -> tuple[int, int]:
    """Coordinate of a geographic city or narrative map marker."""
    return CITY_POS[city] if city in CITY_POS else SPECIAL[city]


Z_X, Z_Y = CITY_POS['zubtsov']
ROWS = np.arange(H)
Y, X = np.indices((H, W), dtype=np.int16)
HATCH = (((X - Y) % 10) <= 2).astype(np.uint8) * 255
NEUTRAL = {'helsinki', 'petrozavodsk'}

# Main administrative-facing boundary opens onto a subordinate salient and isolated territory.
# Temporal keys are for the original story, using smoothly sampled geographic reference edges.
BOUNDARY_SCHEDULE = {
    0: (0, {}),
    16: (0, {}),
    25: (25, {'vladimir': -1e-8}),
    33: (31, {'vladimir': -20, 'tver': 38}),
    40: (40, {'tver': -1e-8, 'moscow': 67}),
    49: (48, {'tver': -26, 'moscow': 29}),
    58: (56, {'moscow': -1e-8, 'tver': -35}),
    65: (65, {'moscow': -51, 'tver': -44}),
    78: (65, {'moscow': -54, 'tver': -47, 'zubtsov': 54, 'rzhev': 53}),
    91: (65, {'moscow': -54, 'tver': -47, 'zubtsov': 54, 'rzhev': 53}),
    106: (78, {'moscow': -24, 'tver': -21, 'zubtsov': 95, 'rzhev': 94}),
    120: (78, {'moscow': -24, 'tver': -21, 'zubtsov': 95, 'rzhev': 94}),
    134: (78, {'moscow': -24, 'tver': -21, 'zubtsov': 95, 'rzhev': 94}),
    145: (65, {'moscow': -51, 'tver': -44, 'zubtsov': 59, 'rzhev': 60}),
    149: (89, {'moscow': -65, 'tver': -47, 'zubtsov': 43, 'rzhev': 48, 'vyazma': 67}),
    157: (92, {'rzhev': -1e-8, 'vyazma': 32}),
    164: (96, {'rzhev': -30, 'vyazma': -1e-8, 'smolensk': 67}),
    173: (104, {'smolensk': -1e-8, 'vitebsk': 96}),
    179: (114, {'smolensk': -33, 'vitebsk': 42}),
    192: (123, {'smolensk': -49, 'vitebsk': 15}),
    204: (123, {'smolensk': -49, 'vitebsk': 15}),
}
STORY = json.loads(Path(__file__).with_name('story.json').read_text())
EVENTS = {entry['t']: tuple(entry['markers']) for entry in STORY}
EVENT_SECONDS = list(EVENTS)
HANDOVERS = {'vladimir': 25, 'tver': 40, 'moscow': 58, 'zubtsov': 76,
             'rzhev': 157, 'vyazma': 164, 'smolensk': 173}


def editorial_spots(t: float) -> tuple[str, ...]:
    index = max(0, bisect.bisect_right(EVENT_SECONDS, t) - 1)
    return EVENTS[EVENT_SECONDS[index]]


def _fix_front(front, checkpoints):
    if not checkpoints:
        return front
    centers = np.asarray([CITY_POS[city][1] for city in checkpoints])
    adjusted = np.asarray([CITY_POS[city][0] + offset for city, offset in checkpoints.items()])
    # Interpolating Gaussian adjustments preserve each city handover while easing into neighboring rows.
    covariance = np.exp(-((centers[:, None] - centers[None, :]) / 26) ** 2)
    basis = np.exp(-((ROWS[:, None] - centers[None, :]) / 26) ** 2)
    delta = np.linalg.solve(covariance, adjusted - front[centers])
    return front + basis @ delta


@lru_cache(maxsize=1)
def _fronts():
    fronts = {
        t: _fix_front(geo._front_cut(geo._front_points(reference_t, CAMERA))[0][2:H + 2, 0],
                      checkpoint)
        for t, (reference_t, checkpoint) in BOUNDARY_SCHEDULE.items()
    }
    def ramp(start, end):
        x = np.clip((ROWS - start) / (end - start), 0., 1.)
        return x * x * (3 - 2 * x)

    # The July retreat only affects the central-northern shape in the radio reports.
    local_recession = ramp(Z_Y - 154, Z_Y - 66) * (1 - ramp(Z_Y + 48, Z_Y + 150))
    for t in (106, 120, 134, 145):
        fronts[t] = fronts[78] + (fronts[t] - fronts[78]) * local_recession
    return fronts


def _mix(t, low, high):
    frac = min(1, max(0, (t - low) / (high - low)))
    return frac * frac * (3 - 2 * frac)


def _front_x(t):
    times = list(BOUNDARY_SCHEDULE)
    index = min(len(times) - 2, max(0, bisect.bisect_right(times, t) - 1))
    a, b = times[index:index + 2]
    f = _mix(t, a, b)
    fronts = _fronts()
    front = fronts[a] * (1 - f) + fronts[b] * f
    # The German reserve temporarily recovers ground on the Kalinin sector in mid-June.
    # The effect eases out before municipal control changes on June 24.
    if 31 < t < 39:
        strength = (_mix(t,31,33.5) if t < 33.5 else 1-_mix(t,33.5,39))
        band = np.exp(-((ROWS - (CITY_POS['tver'][1]+12)) / 24) ** 2)
        front = front + band * strength * 38
    return front


def _blob(points, frequency=.72):
    points = np.array(points + [points[0]], dtype=float)
    distance = np.r_[0, np.cumsum(np.hypot(*(np.diff(points, axis=0).T)))]
    steps = np.arange(0, distance[-1], frequency)
    contour = np.column_stack([PchipInterpolator(distance, points[:, axis])(steps) for axis in range(2)])
    arr = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(arr, [np.rint(contour).astype(np.int32)], 255)
    return arr


POCKET_OFFSETS = [
    (-9, -9), (-3, -16), (6, -19), (12, -14), (19, -15), (29, -6),
    (34, 3), (27, 12), (21, 11), (13, 20), (3, 24), (-9, 24), (-14, 17),
    (-15, 11), (-9, 6), (-12, 1),
]
BRIDGE_OFFSETS = [
    (6, -5), (16, -12), (26, -11), (35, -17), (48, -17), (63, -24),
    (76, -25), (91, -30), (117, -38), (151, -26), (147, 24), (114, 28),
    (95, 19), (81, 24), (66, 19), (54, 26), (42, 21), (26, 24), (20, 16),
    (12, 15), (4, 10),
]
DISPUTE_OFFSETS = [
    (22, -10), (30, -15), (38, -19), (46, -17), (49, -12), (58, -9),
    (59, -3), (54, 6), (50, 13), (44, 16), (37, 15), (32, 18),
    (25, 14), (21, 6),
]


def _relative_shape(offsets):
    return _blob([(Z_X + dx, Z_Y + dy) for dx, dy in offsets])


POCKET_SHAPE = _relative_shape(POCKET_OFFSETS)
BRIDGE_SHAPE = _relative_shape(BRIDGE_OFFSETS)
DISPUTED_SHAPE = _relative_shape(DISPUTE_OFFSETS)
LOCAL_LEFT, LOCAL_RIGHT = Z_X - 23, Z_X + 163
LOCAL_TOP, LOCAL_BOTTOM = Z_Y - 50, Z_Y + 37
LOCAL = np.s_[LOCAL_TOP:LOCAL_BOTTOM, LOCAL_LEFT:LOCAL_RIGHT]
LOCAL_X, LOCAL_Y = X[LOCAL], Y[LOCAL]
KERNEL1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
KERNEL2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
MOAT = cv2.bitwise_and(cv2.dilate(POCKET_SHAPE, KERNEL2), cv2.bitwise_not(POCKET_SHAPE))[LOCAL]


@lru_cache(maxsize=1)
def _geometry():
    with np.load(HERE/'map-data'/'v3-theater.npz') as pack:
        return {k:pack[k] for k in ('grey','soviet','clip','map1','map2')}


def _control_mask_raw(t):
    src = _scenario_envelope(t)
    g = _geometry()
    new = cv2.remap(src,g['map1'],g['map2'],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return cv2.threshold(new, 127, 255, cv2.THRESH_BINARY)[1]


def _scenario_envelope(t):
    frontier = _front_x(t)
    mask = (X >= np.ceil(frontier[:, None])).astype(np.uint8) * 255
    if t < 67 or t >= 173:
        return mask
    proto = cv2.bitwise_or(POCKET_SHAPE[LOCAL], BRIDGE_SHAPE[LOCAL])
    if t < 78:
        # Clip the animated leading edge until the patch is fully visible.
        if t < 76:
            leading = Z_X + 87 * (1 - _mix(t, 67, 76))
        else:
            leading = Z_X - 18 * _mix(t, 76, 78)
        west_bound = leading + (LOCAL_Y - Z_Y) ** 2 / 210 * (1 - _mix(t, 76, 78))
        proto = cv2.bitwise_and(proto, (LOCAL_X >= west_bound).astype(np.uint8) * 255)
    elif t >= 91 and t < 145:
        # July's changed area separates the red pocket and the main controlled area.
        # During August the same naturally shaped gap closes from its east side.
        half_gap = (37 * _mix(t, 91, 105) if t < 134 else 37 * (1 - _mix(t, 135, 145)))
        center = (Z_X + 50) + (LOCAL_Y - Z_Y) * .18
        gap = (np.abs(LOCAL_X - center) < half_gap).astype(np.uint8) * 255
        proto = cv2.bitwise_and(proto, cv2.bitwise_not(gap))
        proto = cv2.bitwise_or(proto, POCKET_SHAPE[LOCAL])
    combined = cv2.bitwise_or(mask[LOCAL], proto)
    if 91 <= t < 106:
        # A thin last connection remains until the report records its closure.
        radius = 1 + 7 * (1 - _mix(t, 91, 106))
        neck_center = Z_Y + 7 + .05 * (LOCAL_X - Z_X)
        neck = ((LOCAL_X >= Z_X + 11) & (LOCAL_X < Z_X + 111) &
                (abs(LOCAL_Y - neck_center) < radius)).astype(np.uint8) * 255
        combined = cv2.bitwise_or(combined, neck)
    if 106 <= t < 145:
        combined = cv2.bitwise_and(combined, cv2.bitwise_not(MOAT))
    mask[LOCAL] = combined
    return mask


@lru_cache(maxsize=24)
def _key_mask(t: int):
    mask = _control_mask_raw(float(t))
    mask.flags.writeable = False
    return mask


def control_mask(t: float) -> np.ndarray:
    """Fresh binary geographic control mask. 255 denotes Soviet control."""
    t = max(0.0, min(float(t), DURATION))
    return _control_mask_raw(t)


def _disputed(t: float, red: np.ndarray):
    if t < 99 or t >= 145:
        return None
    local = cv2.bitwise_and(DISPUTED_SHAPE[LOCAL], cv2.bitwise_not(red[LOCAL]))
    local = cv2.bitwise_and(local, _key_mask(90)[LOCAL])
    if t < 106:
        w = _mix(t, 99, 106)
        width = 21 + w * 70
        local = cv2.bitwise_and(local, (LOCAL_X < Z_X + 19 + width).astype(np.uint8) * 255)
    return local


def ownership_at(city: str, t: float) -> str:
    """Classify the holder of a named point on the original scenario map."""
    if city in NEUTRAL:
        return COLOR_NEUTRAL
    t = max(0.0, min(float(t), DURATION))
    x, y = locate_city(city)
    if not (0 <= x < W and 0 <= y < H):
        raise ValueError(f'{city} is beyond the fixed theater frame')
    red = control_mask(t)
    if red[y, x]:
        return COLOR_SOVIET
    dispute = _disputed(t, red)
    if dispute is not None and LOCAL_LEFT <= x < LOCAL_RIGHT and LOCAL_TOP <= y < LOCAL_BOTTOM:
        if dispute[y - LOCAL_TOP, x - LOCAL_LEFT]:
            return COLOR_DISPUTED
    return COLOR_GERMAN


def pocket_component_separate(t: float) -> bool:
    """Check whether the Soviet patch at Zubtsov is detached from the Soviet area at Gorky."""
    mask = control_mask(t)
    gx, gy = CITY_POS['gorky']
    if not mask[Z_Y, Z_X] or not mask[gy, gx]:
        return False
    _, components = cv2.connectedComponents(mask)
    return components[Z_Y, Z_X] != components[gy, gx]


def _constant(color):
    return np.full((H, W, 3), color, dtype=np.uint8)


def _tint(base, color, amount):
    return cv2.addWeighted(base, 1 - amount, _constant(color), amount, 0)


@lru_cache(maxsize=1)
def _base_layers():
    geo_data = _geometry()
    grey, red, clip = geo_data['grey'], geo_data['soviet'], geo_data['clip']
    change_red = _tint(red, GAIN_RED, .52)
    change_blue = _tint(grey, GAIN_BLUE, .50)
    dispute = _tint(grey, DISPUTE, .53)
    dark_front = _constant((37, 38, 38))
    front_color = _constant((234, 128, 107))
    gold_color = _constant(OCHRE)
    previous = _constant(PREVIOUS)
    dis_color = _constant((241, 199, 123))
    return grey, red, clip, change_red, change_blue, dispute, dark_front, front_color, gold_color, previous, dis_color


def _delta_reference(t):
    if 16 <= t < 78:
        return max(k for k in (16, 33, 49, 65) if k <= t)
    if 91 <= t < 134:
        return 78
    if 134 <= t < 149:
        return 133
    if 149 <= t < 179:
        return 149 if t < 164 else 164
    if 179 <= t < 192:
        return 179
    return None


@lru_cache(maxsize=12)
def _previous_edge(t):
    reference = _key_mask(t)
    edge = cv2.morphologyEx(reference, cv2.MORPH_GRADIENT, KERNEL1)
    dash = np.where((Y + X // 4) % 14 < 8, 255, 0).astype(np.uint8)
    return cv2.bitwise_and(edge, dash)


@lru_cache(maxsize=1)
def _paint_mosaic(t):
    grey, red, clip, gain_red, gain_blue, dispute, dark_front, front, gold, previous, dis_color = _base_layers()
    for_soviet = _control_mask_raw(t)
    soviet = cv2.bitwise_and(for_soviet, clip)
    scene = grey.copy()
    cv2.copyTo(red, soviet, scene)
    ref_t = _delta_reference(t)
    if ref_t is not None:
        prior = _key_mask(ref_t)
        changed = cv2.bitwise_and(cv2.bitwise_xor(for_soviet, prior), clip)
        gained = cv2.bitwise_and(changed, for_soviet)
        ceded = cv2.bitwise_and(changed, cv2.bitwise_not(for_soviet))
        cv2.copyTo(gain_red, gained, scene)
        cv2.copyTo(gain_blue, ceded, scene)
    if 78 <= t < 164:
        older = cv2.bitwise_and(_previous_edge(78), clip)
        cv2.copyTo(previous, older, scene)

    is_disputed = _disputed(t, for_soviet)
    if is_disputed is not None:
        area = cv2.bitwise_and(is_disputed, clip[LOCAL])
        hatch = cv2.bitwise_and(area, HATCH[LOCAL])
        cv2.copyTo(dispute[LOCAL], area, scene[LOCAL])
        cv2.copyTo(dis_color[LOCAL], hatch, scene[LOCAL])

    halo = cv2.bitwise_and(cv2.morphologyEx(for_soviet, cv2.MORPH_GRADIENT, KERNEL2), clip)
    edge = cv2.bitwise_and(cv2.morphologyEx(for_soviet, cv2.MORPH_GRADIENT, KERNEL1), clip)
    cv2.copyTo(dark_front, halo, scene)
    if t >= 192:
        dashes = np.where((Y + X // 5) % 17 < 11, 255, 0).astype(np.uint8)
        cv2.copyTo(gold, cv2.bitwise_and(edge, dashes), scene)
    else:
        cv2.copyTo(front, edge, scene)
        if t >= 105 and t < 145:
            local_edge = edge[LOCAL]
            spot = (LOCAL_X < Z_X + 34).astype(np.uint8) * 255
            cv2.copyTo(gold[LOCAL], cv2.bitwise_and(local_edge, spot), scene[LOCAL])

    return scene, for_soviet, is_disputed


# Position offsets and sizes are fixed across every scene.
MAIN_LABELS = {
    'leningrad': (11, -1, 21), 'gorky': (14, -11, 22), 'moscow': (14, 9, 30),
    'smolensk': (-111, 17, 23), 'vitebsk': (-110, -30, 21), 'vladimir': (12, 6, 20),
    'tver': (13, -27, 23), 'rzhev': (-70, -28, 23), 'zubtsov': (11, 41, 24),
    'vyazma': (-32, 13, 20), 'staritsa': (-67, -30, 16),
    'vologda': (12, 2, 16), 'riga': (8, 8, 16), 'minsk': (-23, 13, 19),
    'yaroslavl': (-94, -28, 17), 'ryazan': (9, 4, 17), 'kaluga': (-61, 12, 17),
    'helsinki': (-24, 10, 15), 'pskov': (-78, -14, 16),
}
LATIN = {
    'tver': 'KALININ / TVER', 'moscow': 'MOSKVA', 'gorky': 'GORKY',
    'leningrad': 'LENINGRAD', 'smolensk': 'SMOLENSK', 'zubtsov': 'ZUBTSOV',
    'rzhev': 'RZHEV', 'vitebsk': 'VITEBSK',
}
COUNTRY_LABELS = [
    ('东方辖区', 'OSTLAND', 25.20, 57.57, (157, 182, 175)),
    ('乌克兰辖区', 'UKRAINE', 27.55, 52.15, (147, 167, 169)),
    ('德占西俄', 'GERMAN-HELD WEST RUSSIA', 33.10, 58.26, (155, 178, 174)),
    ('苏联', 'SOVIET UNION', 44.95, 58.54, (198, 153, 138)),
    ('芬兰', 'FINLAND', 28.10, 60.57, (173, 179, 146)),
]
WATER_LABELS = [
    ('BALTIC SEA', 19.90, 57.72),
    ('L. LADOGA', 31.51, 60.95),
    ('VOLGA', 42.62, 57.31),
    ('OKA', 41.44, 55.27),
    
    ('W. DVINA', 28.68, 55.74),
]
MINOR_CITY_OFFSET = {
    'kostroma': (11, -5), 'bryansk': (10, 7), 'orel': (10, 8), 'penza': (8, -9),
    'kursk': (-43, 10), 'kazan': (9, 4), 'novgorod': (12, 9), 'tallinn': (-32, 8),
    'tambov': (11, -9), 'vilnius': (-34, 10), 'petrozavodsk': (-42, 9),
    'velikiye': (-21, 10), 'ivano': (9, -3), 'mur': (10, 8), 'cherepovets': (-75, 11),
    'tula': (-37, 7), 'mozhaysk': (7, 25),
}


# Permanent orientation anchors and cities named in the on-screen campaign, without district subdivisions.
DISPLAY_CITIES = {'moscow','tver','zubtsov','rzhev','vyazma','smolensk','vitebsk',
                  'vladimir','gorky','leningrad','minsk','riga'}

def _on_map(x, y, margin=22):
    return margin <= x <= W - margin and margin <= y <= H - margin


def _text(frame, point, text, path, size, color=PAPER, anchor='lt', stroke=1):
    geo._place(frame, point, text, path, size, color, anchor=anchor, stroke_width=stroke)


@lru_cache(maxsize=2)
def _fixed_label_overlay(west_label: bool):
    overlay = Image.new('RGBA', (W, H))
    draw = ImageDraw.Draw(overlay)
    for cn, en, lon, lat, color in COUNTRY_LABELS:
        if not west_label and en == 'GERMAN-HELD WEST RUSSIA':
            continue
        x, y = locate(lon, lat)
        if not (138 < x < 1175 and 21 < y < 789):
            continue
        _text(overlay, (x, y), cn, geo.FONT_CJK, 23, color, anchor='mm', stroke=1)
        _text(overlay, (x, y + 22), en, geo.FONT_TALL, 12, color, anchor='mm')
    for text, lon, lat in WATER_LABELS:
        point = locate(lon, lat)
        if 136 < point[0] < 1160 and 46 < point[1] < 774:
            _text(overlay, point, text, geo.FONT_LATIN, 13, (145, 182, 191), anchor='mm')
    for city, (name, _, _) in CITIES.items():
        x, y = CITY_POS[city]
        if not _on_map(x, y):
            continue
        if city not in DISPLAY_CITIES:
            continue
        dx, dy, size = MAIN_LABELS.get(city, (*MINOR_CITY_OFFSET.get(city, (9, 8)), 14))
        if x+dx < 76 or x+dx+len(name)*size > 1232 or y+dy < 12 or y+dy+size > 809:
            continue
        if city == 'zubtsov':
            draw.line((x + 2, y + 9, x + 6, y + 34, x + 12, y + 39), fill=(190, 158, 109, 255), width=1)
        _text(overlay, (x + dx, y + dy), name, geo.FONT_CJK, size, PAPER if city in MAIN_LABELS else (203, 211, 196),
              stroke=2 if city in MAIN_LABELS else 1)

    return overlay, overlay.getchannel('A')


def _ring(draw, x, y, radius, color, width):
    draw.ellipse((x-radius, y-radius, x+radius, y+radius), outline=color, width=width)


def _write_nodes(frame, t, soviet, active=None, pulse_time=None):
    draw = ImageDraw.Draw(frame)
    active = editorial_spots(t) if active is None else active
    clock = t if pulse_time is None else pulse_time
    for city, point in CITY_POS.items():
        if city not in DISPLAY_CITIES:
            continue
        x, y = point
        if not _on_map(x, y):
            continue
        is_main = city in MAIN_LABELS
        is_active = city in active
        color = GREY if city in NEUTRAL else RED if soviet[y, x] else BLUE
        radius = 6 if city in LATIN else 4 if is_main else 2
        if is_active:
            phase = clock * .55 % 1
            _ring(draw, x, y, radius + 7 + int(phase * 6), OCHRE, 1)
            for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                draw.line((x + dx * 17, y + dy * 17, x + dx * 21, y + dy * 21), fill=OCHRE, width=1)
        draw.ellipse((x-radius-2, y-radius-2, x+radius+2, y+radius+2), fill=INK)
        if city in LATIN:
            _ring(draw, x, y, radius, color, 2)
            draw.ellipse((x-1, y-1, x+1, y+1), fill=PAPER)
        else:
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)
        if city in {'moscow','zubtsov','smolensk'}:
            dx, dy, size = MAIN_LABELS[city]
            _text(frame, (x + dx, y + dy + size + 2), LATIN[city], geo.FONT_TALL, 12, color)


def render_map(t: float, active=None, pulse_time=None) -> Image.Image:
    """Return a 1376×824 RGB frame at a fixed scale and geographic origin."""
    t = min(float(DURATION), max(0., float(t)))
    frame, territory, _ = _paint_mosaic(t)
    image = Image.fromarray(frame)
    labels, alpha = _fixed_label_overlay(t < 179)
    image.paste(labels, (0, 0), alpha)
    _write_nodes(image, t, territory, active, pulse_time)
    return image


DETAIL_EXTENT = (Z_X - 53, Z_Y - 65, Z_X + 165, Z_Y + 55)
DISTRICTS = {'east': (Z_X + 84, Z_Y + 2), 'south': (Z_X + 48, Z_Y + 21)}



@lru_cache(maxsize=2)
def _detail_plates(size):
    left,top,right,bottom=DETAIL_EXTENT
    # Work at native magnification; keep the two administrative fills and the atlas stationary.
    return tuple(cv2.resize(layer[top:bottom,left:right],size,interpolation=cv2.INTER_CUBIC)
                 for layer in _base_layers()[:6])


def _detail_mosaic(t,size,territory,dispute):
    left,top,right,bottom=DETAIL_EXTENT
    def alpha_plane(mask):
        part=mask[top:bottom,left:right]
        return cv2.resize(part,size,interpolation=cv2.INTER_LINEAR)
    grey,red,clip,gained,ceded,disputed_plate=_detail_plates(size)
    field=alpha_plane(territory)
    scene=grey.copy()
    current=(field>=128).astype('uint8')*255
    cv2.copyTo(red,current,scene)
    ref=_delta_reference(t)
    if ref is not None:
        prev=(alpha_plane(_key_mask(ref))>=128).astype('uint8')*255
        delta=cv2.bitwise_xor(current,prev)
        cv2.copyTo(gained,cv2.bitwise_and(current,delta),scene)
        cv2.copyTo(ceded,cv2.bitwise_and(cv2.bitwise_not(current),delta),scene)
    if 78<=t<164:
        guide=alpha_plane(_previous_edge(78))
        cv2.copyTo(np.broadcast_to(np.uint8(PREVIOUS),scene.shape),cv2.threshold(guide,125,255,cv2.THRESH_BINARY)[1],scene)
    if dispute is not None:
        partial=np.zeros((H,W),'uint8');partial[LOCAL]=dispute
        area=cv2.threshold(alpha_plane(partial),127,255,cv2.THRESH_BINARY)[1]
        yp,xp=np.indices(area.shape)
        lines=(((xp-yp)%13)<2).astype('uint8')*255
        cv2.copyTo(disputed_plate,area,scene)
        cv2.copyTo(np.broadcast_to(np.uint8((208,174,111)),scene.shape),cv2.bitwise_and(area,lines),scene)
    # Smooth pixel-source corners and draw a one-screen-pixel foreground stroke at native inset resolution.
    # This keeps fine front geometry legible without magnifying the theater map's thick keyline.
    padded=cv2.copyMakeBorder(current,4,4,4,4,cv2.BORDER_REPLICATE)
    outlines,_=cv2.findContours(padded,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)
    zoom=size[0]/(right-left)
    for points in outlines:
        a=points[:,0,:]-4
        if len(a)<4:continue
        curve=(a*.5+np.roll(a,1,axis=0)*.25+np.roll(a,-1,axis=0)*.25)
        op=np.rint(curve*16).astype('int32')
        cv2.polylines(scene,[op],True,(33,40,40),3,cv2.LINE_AA,4)
        is_pocket=106<=t<145 and np.max(a[:,0])<(Z_X+49-left)*zoom
        cv2.polylines(scene,[op],True,OCHRE if is_pocket else (235,136,111),1,cv2.LINE_AA,4)
    return Image.fromarray(scene)


def render_detail(t: float, size: tuple[int, int] = (436, 240), active=None) -> Image.Image:
    """Fixed Zubtsov region inset with the same time and control layers as the theater."""
    t = min(float(DURATION), max(0., float(t)))
    _, territory, dispute = _paint_mosaic(t)
    active = editorial_spots(t) if active is None else active
    left, top, right, bottom = DETAIL_EXTENT
    image = _detail_mosaic(t,size,territory,dispute)
    draw = ImageDraw.Draw(image)
    width, height = size
    width_scale, height_scale = width / (right - left), height / (bottom - top)
    size_ratio = min(width / 436, height / 240)

    def placed(point):
        return (round((point[0] - left) * width_scale), round((point[1] - top) * height_scale))

    def label(city, offset, font_size, short=None, accent=False):
        wx, wy = locate_city(city)
        x, y = placed((wx, wy))
        label_x = x + round(offset[0] * size_ratio)
        label_y = y + round(offset[1] * size_ratio)
        radius = max(2, round(4 * size_ratio))
        color = RED if territory[wy, wx] else BLUE
        if accent and city in active:
            _ring(draw, x, y, radius + 4, OCHRE, 1)
        draw.line((x, y, label_x, label_y + 8 * size_ratio), fill=(164, 160, 138), width=1)
        draw.ellipse((x - radius - 1, y - radius - 1, x + radius + 1, y + radius + 1), fill=INK)
        _ring(draw, x, y, radius, color, 2)
        _text(image, (label_x, label_y), short or CITIES[city][0], geo.FONT_CJK,
              max(10, round(font_size * size_ratio)), PAPER, stroke=2)

    label('rzhev', (-55, -29), 19, accent=True)
    label('zubtsov', (-65, 40), 20, accent=True)
    label('tver', (15, 0), 16, accent=True)
    label('staritsa', (14, -27), 16, accent=True)
    label('moscow', (-74, 17), 16, accent=True)

    if 'bolshaya' in active:
        px, py = placed(SPECIAL['bolshaya'])
        radius = 4 * size_ratio
        draw.polygon([(px, py-radius), (px+radius, py), (px, py+radius), (px-radius, py)], fill=OCHRE, outline=INK)

    for area, name, offset in [('east', '城东乡区', (35, -25)), ('south', '城南乡区', (32, 26))]:
        wx, wy = DISTRICTS[area]
        x, y = placed((wx, wy))
        tx = x + round(offset[0] * size_ratio)
        ty = y + round(offset[1] * size_ratio)
        color = RED if territory[wy, wx] else BLUE
        draw.line((x, y, tx, ty + 8 * size_ratio), fill=(171, 163, 139), width=1)
        radius = 3 * size_ratio
        draw.rectangle((x-radius, y-radius, x+radius, y+radius), fill=color, outline=INK)
        _text(image, (tx, ty), name, geo.FONT_CJK, max(10, round(15 * size_ratio)), PAPER, stroke=2)
    return image


if __name__ == '__main__':
    from time import perf_counter

    t0 = perf_counter()
    seconds = [float(t) for t in sys.argv[1:]] or [0, 25, 40, 58, 77, 90, 99, 110, 130, 140, 145, 157, 163, 173, 190, 198]
    for t in seconds:
        render_map(t).save(Path(__file__).parent / f'map-v2-{t:05.1f}.jpg', quality=95)
    print(f'{len(seconds)} previews generated in {perf_counter() - t0:.2f} seconds')
