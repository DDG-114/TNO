"""Projected, animated historical-fiction map for the Volga film."""

import json
import zipfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
DATA = HERE / "cartography-data"
W, H = 1376, 824
MW, MH = 3140, 2260
M_PER_PIXEL = 1000
TRANSFORM = Transformer.from_crs(
    "EPSG:4326", "+proj=lcc +lat_1=48 +lat_2=64 +lat_0=56 +lon_0=35.5 +datum=WGS84",
    always_xy=True,
)
FONT_CJK = "/System/Library/Fonts/Hiragino Sans GB.ttc"
FONT_SERIF = "/System/Library/Fonts/Supplemental/Songti.ttc"
FONT_LATIN = "/System/Library/Fonts/Supplemental/Georgia Italic.ttf"
FONT_MONO = "/System/Library/Fonts/Supplemental/Courier New.ttf"
FONT_TALL = "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf"
RED = (242, 118, 94)
BLUE = (157, 187, 205)
GOLD = (230, 192, 124)
INK = (17, 26, 30)
LIGHT = (241, 233, 213)


def project(lon, lat):
    x, y = TRANSFORM.transform(lon, lat)
    return np.asarray([x / M_PER_PIXEL + MW / 2, MH / 2 - y / M_PER_PIXEL]).T


def geographic(x, y):
    return TRANSFORM.transform(
        (x - MW / 2) * M_PER_PIXEL, (MH / 2 - y) * M_PER_PIXEL,
        direction="INVERSE",
    )


# These administrative edges describe the chosen alternate-history theater.
# They are drawn independently of modern national borders and military control.
FINLAND_EDGE = [
    (27.9, 60.50), (28.6, 60.38), (29.34, 60.34), (29.94, 60.39),
    (30.26, 60.55), (30.88, 60.63), (31.37, 60.84), (31.82, 60.82),
    (32.18, 60.86), (32.77, 60.99), (33.38, 61.04), (33.70, 61.13),
    (34.07, 61.25), (34.50, 61.40), (34.71, 61.74), (35.22, 62.11),
    (35.91, 62.48), (36.10, 62.77), (35.96, 63.05), (35.69, 63.43),
    (35.91, 63.84), (36.23, 64.21), (36.1, 65.0), (35.8, 68.5),
]
OSTLAND_EDGE = [
    (29.46, 59.68), (29.54, 59.35), (29.20, 59.13), (29.49, 58.91),
    (29.95, 58.65), (30.05, 58.29), (30.26, 57.95), (30.55, 57.61),
    (30.39, 57.25), (30.70, 56.91), (30.54, 56.50), (30.94, 56.12),
    (30.71, 55.74), (30.88, 55.39), (30.96, 54.96), (30.83, 54.53),
    (31.18, 54.21), (31.13, 53.91), (30.81, 53.53), (30.58, 53.11),
    (30.36, 52.67), (30.29, 52.31), (30.17, 51.90), (30.46, 51.50),
]
SOUTH_EDGE = [
    (18.0, 51.7), (21.2, 51.58), (23.53, 51.79), (24.96, 51.54),
    (26.35, 51.53), (27.48, 51.69), (28.74, 51.47), (29.35, 51.55),
    (30.46, 51.50), (31.07, 51.65), (31.75, 51.92), (32.48, 52.16),
    (33.14, 52.24), (34.00, 52.00), (34.50, 51.64), (35.11, 51.55),
    (35.84, 51.26), (36.58, 51.06), (37.21, 50.68), (38.37, 50.38),
    (39.37, 49.95), (40.8, 49.95), (44, 49.8), (50, 48.9), (68.0, 48.7),
]
RUTHENIA_EDGE = [
    (23.35, 54.18), (24.02, 54.50), (24.93, 54.49), (25.38, 54.46),
    (25.86, 54.50), (26.22, 54.73), (26.51, 54.98), (27.20, 55.13),
    (28.37, 55.44), (29.38, 55.53),
    (30.71, 55.74),
]
REICH_EDGE = [
    (21.31, 55.61), (22.2, 55.27), (22.22, 54.69), (23.49, 54.36),
    (23.35, 54.18), (23.80, 53.91), (23.54, 53.24), (23.28, 52.62),
    (23.54, 51.79),
]

CITIES = [
    # name, alternate atlas label, longitude, latitude, priority, offset preference
    ("莫斯科", "MOSKVA", 37.6173, 55.7558, 0, "R"),
    ("斯摩棱斯克", "SMOLENSK", 32.0453, 54.7826, 1, "L"),
    ("列宁格勒", "LENINGRAD", 30.335, 59.934, 2, "B"),
    ("高尔基", "GORKY", 44.002, 56.3269, 2, "R"),
    ("加里宁", "KALININ", 35.91, 56.86, 2, "T"),
    ("勒热夫", "RZHEV", 34.33, 56.26, 2, "L"),
    ("维捷布斯克", "VITEBSK", 30.2049, 55.1904, 2, "T"),
    ("明斯克", "MINSK", 27.5615, 53.9022, 3, "B"),
    ("沃洛格达", "", 39.8915, 59.2205, 3, "T"),
    ("保卢斯堡", "", 44.5133, 48.7080, 5, "L"),
    ("里加", "RIGA", 24.1052, 56.9496, 3, "B"),
    ("雅罗斯拉夫尔", "", 39.88, 57.63, 3, "T"),
    ("维亚济马", "", 34.30, 55.21, 3, "B"),
    ("卡卢加", "", 36.26, 54.51, 3, "L"),
    ("普斯科夫", "", 28.33, 57.81, 4, "T"),
    ("诺夫哥罗德", "", 31.27, 58.52, 4, "R"),
    ("弗拉基米尔", "", 40.40, 56.13, 3, "B"),
    ("伊万诺沃", "", 40.97, 57.00, 5, "R"),
    ("科斯特罗马", "", 40.93, 57.77, 5, "R"),
    ("雷宾斯克", "", 38.83, 58.04, 5, "L"),
    ("梁赞", "", 39.74, 54.63, 3, "R"),
    ("图拉", "", 37.62, 54.19, 4, "B"),
    ("大卢基", "", 30.54, 56.34, 4, "B"),
    ("布良斯克", "", 34.36, 53.25, 4, "T"),
    ("奥廖尔", "", 36.07, 52.97, 5, "B"),
    ("库尔斯克", "", 36.19, 51.73, 4, "L"),
    ("沃罗涅日", "", 39.20, 51.66, 4, "B"),
    ("奔萨", "", 45.00, 53.19, 5, "R"),
    ("坦波夫", "", 41.45, 52.73, 4, "T"),
    ("萨拉托夫", "", 46.01, 51.53, 5, "B"),
    ("萨马拉", "", 50.10, 53.20, 4, "R"),
    ("切博克萨雷", "", 47.25, 56.14, 5, "B"),
    ("喀山", "", 49.10, 55.78, 4, "R"),
    ("克林", "", 36.73, 56.33, 5, "B"),
    ("亚历山德罗夫", "", 38.73, 56.39, 5, "T"),
    ("乌格利奇", "", 38.32, 57.53, 5, "L"),
    ("莫吉廖夫", "", 30.35, 53.91, 4, "B"),
    ("奥尔沙", "", 30.43, 54.51, 5, "L"),
    ("戈梅利", "", 30.98, 52.43, 5, "T"),
    ("基辅", "KYIV", 30.5234, 50.4501, 3, "L"),
    ("华沙", "", 21.0122, 52.2297, 4, "B"),
    ("柯尼斯堡", "", 20.4939, 54.7104, 4, "L"),
    ("维尔纽斯", "", 25.2797, 54.6872, 4, "T"),
    ("赫尔辛基", "", 24.9384, 60.1699, 4, "B"),
    ("塔林", "", 24.7536, 59.4370, 4, "B"),
    ("彼得罗扎沃茨克", "", 34.3469, 61.7849, 5, "T"),
    ("阿尔汉格尔斯克", "", 40.52, 64.54, 4, "L"),
    ("切列波韦茨", "", 37.90, 59.13, 5, "L"),
    ("别洛焦尔斯克", "", 37.79, 60.03, 5, "T"),
    ("穆罗姆", "", 42.05, 55.57, 5, "T"),
    ("萨索沃", "", 41.92, 54.35, 5, "R"),
    ("切尔尼戈夫", "", 31.29, 51.50, 5, "B"),
    ("波洛茨克", "", 28.77, 55.49, 5, "B"),
    ("哈里科夫", "", 36.23, 49.99, 4, "R"),
]
CITY_POINTS = np.asarray([project(c[2], c[3]) for c in CITIES])

# Representative control sections specify a continuous, original dramatic front.
# Changes interpolate smoothly through the major story beats at this map's scale.
LATS = np.array([47, 49, 51, 52.8, 54.05, 54.78, 55.21, 55.7558,
                 56.26, 56.86, 57.66, 58.52, 59.4, 60.02, 61.0, 62.0, 63.2, 66, 68])
FRONT = {
    0:   [45.2,44.0,42.6,42.4,42.0,42.2,41.6,41.45,41.00,40.06,38.76,37.08,36.32,35.82,34.40,35.04,36.1,36.4,36.4],
    16:  [45.2,44.0,42.6,42.4,42.0,42.2,41.6,41.45,41.00,40.06,38.76,37.08,36.32,35.82,34.40,35.04,36.1,36.4,36.4],
    27:  [44.9,43.6,42.0,41.9,41.8,40.8,40.49,40.41,40.05,38.8,37.9,36.75,35.96,35.63,34.40,35.04,36.1,36.4,36.4],
    40:  [44.8,43.4,41.7,41.4,40.7,40.02,39.7,39.12,38.35,35.85,36.26,35.83,35.54,35.23,34.40,35.04,36.1,36.4,36.4],
    49:  [43.8,43.1,41.6,40.3,39.8,39.12,38.72,38.23,37.45,35.47,35.40,35.69,35.24,35.08,34.40,35.04,36.1,36.4,36.4],
    56:  [43.4,42.6,41.0,39.8,39.02,37.91,37.93,37.6173,36.78,35.29,35.10,35.33,35.20,34.91,34.40,35.04,36.1,36.4,36.4],
    65:  [42.68,41.5,40.01,39.0,38.03,37.09,36.73,36.53,35.36,35.03,34.8,35.08,34.89,34.71,34.40,35.04,36.1,36.4,36.4],
    78:  [42.80,41.77,40.29,39.54,38.82,37.67,37.62,37.14,35.81,35.4,34.98,35.14,34.98,34.75,34.40,35.04,36.1,36.4,36.4],
    87:  [42.44,41.23,39.78,38.93,38.18,36.75,36.48,36.08,34.78,35.01,34.78,34.9,34.82,34.64,34.40,35.04,36.1,36.4,36.4],
    92:  [41.94,40.41,38.88,38.33,37.62,35.41,35.22,35.14,34.33,34.6,34.52,34.69,34.60,34.58,34.40,35.04,36.1,36.4,36.4],
    96:  [41.78,39.97,38.0,37.6,36.45,34.55,34.30,34.08,33.78,33.8,34.08,34.3,34.40,34.51,34.40,35.04,36.1,36.4,36.4],
    104: [40.9,39.67,37.0,36.73,34.98,32.0453,32.26,32.78,32.70,33.02,33.51,33.91,34.11,34.39,34.40,35.04,36.1,36.4,36.4],
    114: [40.31,38.81,36.34,35.98,33.04,31.40,30.86,31.52,32.09,32.45,32.89,33.49,33.8,34.05,34.40,35.04,36.1,36.4,36.4],
    123: [40.10,38.61,36.05,35.46,32.20,30.61,30.49,30.76,31.24,31.75,32.51,33.28,33.65,34.06,34.40,35.04,36.1,36.4,36.4],
    144: [40.10,38.61,36.05,35.46,32.20,30.61,30.49,30.76,31.24,31.75,32.51,33.28,33.65,34.06,34.40,35.04,36.1,36.4,36.4],
}

FRONT_TIMES = np.array(list(FRONT), dtype=float)
FRONT_SAMPLES_LAT = np.linspace(47, 67.7, 594)
FRONT_SAMPLES = np.asarray([PchipInterpolator(LATS, FRONT[t])(FRONT_SAMPLES_LAT) for t in FRONT_TIMES])
FRONT_DETAIL = .105 * np.sin((FRONT_SAMPLES_LAT - 55.7558) * 17.0) * np.sin((FRONT_SAMPLES_LAT - 55.7558) * 4.0)
FRONT_DETAIL += .036 * np.sin((FRONT_SAMPLES_LAT - 55.7558) * 59.0)
FRONT_DETAIL *= np.exp(-np.maximum(0, FRONT_SAMPLES_LAT - 60) * 2)
FRONT_DEFAULT = project(FRONT_SAMPLES[0] + FRONT_DETAIL, FRONT_SAMPLES_LAT)
# Fixed overview and close detail cameras. Interstitial motion is deliberately slower.
CAMERAS = [
    (0, 34.70, 56.5, 1.57),
    (15, 37.8, 56.05, 1.04),
    (22, 37.6, 56.0, .99),
    (40, 37.17, 55.85, .85),
    (43, 37.1, 55.85, .79),
    (58, 37.05, 55.68, .77),
    (64, 37.0, 55.7, .82),
    (68, 36.75, 55.9, .95),
    (83, 36.14, 55.84, 1.04),
    (91, 34.66, 55.52, 1.08),
    (99, 33.7, 55.33, .84),
    (112, 32.06, 55.32, .90),
    (123, 33.40, 55.39, 1.23),
    (134, 33.50, 56.12, 1.62),
    (144, 33.50, 56.12, 1.62),
]
CAM_VALUES = np.asarray([[*project(x, y), z] for _, x, y, z in CAMERAS])
CAM_SPLINE = PchipInterpolator([c[0] for c in CAMERAS], CAM_VALUES, axis=0)
AREA_LABELS = [
    ("芬 兰", "FINLAND", 27.2, 61.10, "neutral"),
    ("德 属 东 方 辖 地", "OSTLAND", 24.5, 57.12, "german"),
    ("莫 斯 科 德 占 区", "MOSKOWIEN", 31.52, 57.55, "german"),
    ("白 鲁 塞 尼 亚", "WHITE RUTHENIA", 25.90, 52.86, "german"),
    ("德 属 乌 克 兰", "UKRAINE", 34.84, 50.1, "german"),
    ("重 建 苏 联", "SOVIET UNION", 44.84, 58.13, "russia"),
    ("德 属 波 兰", "GERMAN-HELD POLAND", 20.65, 53.5, "german"),
]
WATER_LABELS = [
    ("B A L T I C   S E A", 19.65, 57.65),
    ("GULF OF FINLAND", 26.25, 60.13),
    ("L. LADOGA", 31.52, 60.94), ("L. ONEGA", 35.64, 61.79),
    ("VOLGA", 45.0, 56.12), ("VOLGA", 39.12, 57.39),
    ("OKA", 41.72, 55.0), ("UPPER DNEPR", 31.98, 54.18),
    ("W. DVINA", 28.7, 55.79),
]
AREA_POINTS = [project(a[2], a[3]) for a in AREA_LABELS]
WATER_POINTS = [project(a[1], a[2]) for a in WATER_LABELS]


def _line(points):
    return np.rint(project(*np.asarray(points).T)).astype(np.int32)


def _polygon(mask, coords, value):
    cv2.fillPoly(mask, [_line(coords)], int(value), lineType=cv2.LINE_8)


def _parts(geometry, name):
    if geometry["type"] == name:
        return [geometry["coordinates"]]
    if geometry["type"] == "Multi" + name:
        return geometry["coordinates"]
    return []


def _vector(name):
    return json.loads((DATA / f"{name}10.json").read_text())["features"]


def _ring_project(coords):
    values = np.asarray(coords)
    if (values[:, 0].max() < 6 or values[:, 0].min() > 70 or
            values[:, 1].max() < 42 or values[:, 1].min() > 72):
        return None
    p = project(*values.T)
    if not np.isfinite(p).all():
        return None
    return np.rint(p).astype(np.int32)


def _filled_vectors(name, canvas, value):
    for feature in _vector(name):
        for polygon in _parts(feature["geometry"], "Polygon"):
            exterior = _ring_project(polygon[0])
            if exterior is None:
                continue
            cv2.fillPoly(canvas, [exterior], value)
            for ring in polygon[1:]:
                interior = _ring_project(ring)
                if interior is not None:
                    cv2.fillPoly(canvas, [interior], 0)


def _relief():
    with zipfile.ZipFile(DATA / "relief.zip") as archive:
        with archive.open("GRAY_50M_SR_W.tif") as file:
            relief = np.asarray(Image.open(file).convert("L"))
    X, Y = np.meshgrid(np.arange(MW, dtype=np.float32), np.arange(MH, dtype=np.float32))
    lon, lat = geographic(X, Y)
    x = ((lon + 180) / 360 * relief.shape[1] - .5).astype(np.float32)
    y = ((90 - lat) / 180 * relief.shape[0] - .5).astype(np.float32)
    return cv2.remap(relief, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _smooth_edge(points):
    # Geography-like gentle deviations make the fictional holding edges legible as boundaries.
    p = project(*np.asarray(points).T)
    dist = np.concatenate([[0], np.cumsum(np.hypot(*(np.diff(p, axis=0).T)))])
    out = np.column_stack([PchipInterpolator(dist, p[:, i])(np.arange(0, dist[-1], 1.7)) for i in range(2)])
    return np.rint(out).astype(np.int32)


def _read_master():
    cache = DATA / "master-v5.npz"
    if cache.exists():
        with np.load(cache) as arrays:
            return arrays["base"], arrays["soviet"], arrays["frontClip"]
    land = np.zeros((MH, MW), dtype=np.uint8)
    lake = np.zeros_like(land)
    _filled_vectors("land", land, 255)
    _filled_vectors("lakes", lake, 255)
    solid = cv2.bitwise_and(land, cv2.bitwise_not(lake))
    terrain = _relief()
    country = np.zeros_like(land)
    _polygon(country, [(10, 73), (40, 74)] + FINLAND_EDGE[::-1] + [(24, 60.2), (16, 61)], 1)
    _polygon(country, [(19, 58.6), (27.1, 60)] + OSTLAND_EDGE + [(24.5, 51.7), (22.8, 54.85), (19, 55)], 2)
    _polygon(country, RUTHENIA_EDGE + OSTLAND_EDGE[13:] + [(27, 51.4), (23.56, 51.77)], 3)
    _polygon(country, SOUTH_EDGE + [(68, 43), (18, 43)], 4)
    _polygon(country, [(10, 55.5), (19, 55.5)] + REICH_EDGE + [(10, 50.3)], 5)

    gray = np.array([
        (65, 78, 76), (70, 79, 66), (56, 71, 74), (63, 72, 72),
        (73, 73, 62), (60, 64, 65),
    ], dtype=np.float32)
    palette = gray[country]
    rng = np.random.default_rng(957)
    fine = rng.normal(0, 1.32, size=(MH, MW)).astype(np.float32)
    clouds = cv2.resize(rng.normal(0, 4.15, size=(26, 37)).astype(np.float32), (MW, MH), interpolation=cv2.INTER_CUBIC)
    shade = np.clip((terrain.astype(np.float32) - 189.0) * .47, -29.0, 19.0)
    texture = shade + fine * .70 + clouds
    coast = cv2.morphologyEx(solid, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    water_edge = cv2.distanceTransform(cv2.bitwise_not(solid), cv2.DIST_L2, 3)
    shallow = np.exp(-water_edge / 32) * 11 + np.exp(-water_edge / 7) * 5 + fine * .60 + clouds * .27
    sea = np.clip(np.array([20., 33., 42.])[None, None] + shallow[..., None], 0, 255).astype(np.uint8)
    base = np.clip(palette + texture[..., None], 0, 255).astype(np.uint8)
    soviet = np.clip(np.array([93., 57., 55.]) + texture[..., None] * .97, 0, 255).astype(np.uint8)
    water = cv2.bitwise_not(solid)
    cv2.copyTo(sea, water, base)
    cv2.copyTo(sea, water, soviet)

    rivers = np.zeros_like(land)
    for feature in _vector("rivers"):
        info = feature["properties"]
        if info.get("featurecla") == "Lake Centerline":
            continue
        rank = info.get("scalerank", 5)
        if rank is None or rank > 6:
            continue
        for line in _parts(feature["geometry"], "LineString"):
            p = _ring_project(line)
            if p is None or len(p) < 2:
                continue
            cv2.polylines(rivers, [p], False, 226 if rank <= 3 else 115, 3 if rank <= 3 else 1, cv2.LINE_AA)
    rivers = cv2.bitwise_and(rivers, solid)
    border = np.zeros_like(land)
    for edge in [FINLAND_EDGE, OSTLAND_EDGE, SOUTH_EDGE, RUTHENIA_EDGE, REICH_EDGE]:
        cv2.polylines(border, [_smooth_edge(edge)], False, 128, 2, cv2.LINE_AA)
    border = cv2.bitwise_and(border, solid)
    grid = np.zeros_like(land)
    for lon in range(12, 65, 2):
        lats = np.linspace(42, 70, 160)
        cv2.polylines(grid, [_line(ziplist(np.full_like(lats, lon), lats))], False, 35, 1, cv2.LINE_AA)
    for lat in range(42, 70, 2):
        lons = np.linspace(9, 68, 180)
        cv2.polylines(grid, [_line(ziplist(lons, np.full_like(lons, lat)))], False, 35, 1, cv2.LINE_AA)

    def tint(image, mask, rgb, amount):
        mix = (mask.astype(np.float32) / 255 * amount)[..., None]
        return np.rint(image * (1.0 - mix) + np.asarray(rgb) * mix).astype(np.uint8)

    base = tint(base, coast, (126, 150, 152), .49)
    soviet = tint(soviet, coast, (140, 137, 128), .47)
    base = tint(base, rivers, (132, 159, 163), .44)
    soviet = tint(soviet, rivers, (150, 154, 151), .54)
    base = tint(base, border, (193, 181, 146), .52)
    # Do not display former German administrative boundaries inside captured territory.
    soviet = tint(soviet, border, (145, 114, 107), .14)
    base = tint(base, grid, (169, 177, 166), .40)
    soviet = tint(soviet, grid, (177, 159, 144), .39)
    front_clip = np.where((country != 1) & (solid > 0), 255, 0).astype(np.uint8)

    np.savez(cache, base=base, soviet=soviet, frontClip=front_clip)
    return base, soviet, front_clip


def ziplist(a, b):
    return list(zip(a, b))


@lru_cache(maxsize=1)
def _master():
    return _read_master()


@lru_cache(maxsize=80)
def _font(path, size):
    return ImageFont.truetype(path, size)


# Project the front only once per fixed control preset, then interpolate in map space.
PROJECTED_FRONTS = np.stack([project(lons + FRONT_DETAIL, FRONT_SAMPLES_LAT) for lons in FRONT_SAMPLES])
PROJECTED_CITIES = CITY_POINTS.copy()
IYX, IXX = np.indices((H, W))
VIGNETTE = np.clip((((IXX - W * .48) / W) ** 2 + ((IYX - H * .45) / H) ** 2) * 22, 0, 15).astype(np.uint8)
VIGNETTE_RGB = cv2.merge([VIGNETTE] * 3)
HATCH = ((IXX + IYX) % 8 < 2).astype(np.uint8) * 255
HATCH_COLORS = {color: np.full((H, W, 3), tuple(int(c * .66) for c in color), dtype=np.uint8) for color in [RED, GOLD]}
CV_BORDER = (24, 36, 42)


def _screen(points, camera):
    x, y, zoom = camera
    return (np.asarray(points) - np.array([x, y])) / zoom + np.array([W * .5, H * .5])


def _warp(source, camera):
    x, y, zoom = camera
    transform = np.array([[zoom, 0, x - W * .5 * zoom], [0, zoom, y - H * .5 * zoom]], dtype=np.float32)
    return cv2.warpAffine(source, transform, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=CV_BORDER)


def _front_points(t, camera):
    upper = np.clip(np.searchsorted(FRONT_TIMES, t, side="right"), 1, len(FRONT_TIMES) - 1)
    a, b = FRONT_TIMES[upper - 1], FRONT_TIMES[upper]
    frac = (t - a) / (b - a)
    return _screen(PROJECTED_FRONTS[upper - 1] * (1 - frac) + PROJECTED_FRONTS[upper] * frac, camera)


def _integer_poly(points):
    return np.rint(points).astype(np.int32)


def _front_cut(points, after=True):
    points = points[np.argsort(points[:, 1])]
    boundary = np.interp(np.arange(H + 4) - 2, points[:, 1], points[:, 0])
    x = np.clip(boundary, -16, W + 16)
    y = np.arange(H + 4) - 2
    edge = np.column_stack([x, y])
    bound_x = W + 16 if after else -16
    return edge, np.vstack([edge, [[bound_x, H + 1], [bound_x, -2]]])


def _segmented_polyline(scene, vertices, outer, inner, width, intervals):
    d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(vertices, axis=0).T))]
    runs = []
    for start in np.arange(0, d[-1], intervals[0] + intervals[1]):
        end = min(start + intervals[0], d[-1])
        samples = np.arange(start, end, 2.25)
        if len(samples) == 0:
            continue
        samples = np.r_[samples, end]
        run = _integer_poly(np.column_stack([np.interp(samples, d, vertices[:, i]) for i in (0, 1)]))
        runs.append(run)
    cv2.polylines(scene, runs, False, outer, width + 4, cv2.LINE_AA)
    cv2.polylines(scene, runs, False, inner, width, cv2.LINE_AA)


def _map_mosaic(t, camera):
    base, soviet, clip_master = _master()
    scene = _warp(base, camera)
    red_scene = _warp(soviet, camera)
    clip = _warp(clip_master, camera)
    edge, polygon = _front_cut(_front_points(t, camera))
    red_control = np.zeros_like(clip)
    cv2.fillPoly(red_control, [_integer_poly(polygon)], 255)
    red_control = cv2.bitwise_and(red_control, clip)
    cv2.copyTo(red_scene, red_control, scene)

    # Initial front is retained as a restrained reference after adjacent territory changes hands.
    if 29 < t < 123:
        initial, _ = _front_cut(_screen(FRONT_DEFAULT, camera))
        _segmented_polyline(scene, initial[::3], (69, 64, 61), (126, 112, 105), 1, (5, 9))

    main = _integer_poly(edge)
    band = np.zeros_like(clip)
    width = 5 if t >= 123 else (14 if 16 < t < 122 else 8)
    cv2.polylines(band, [main], False, 255, width, cv2.LINE_AA)
    hatch = cv2.bitwise_and(cv2.bitwise_and(HATCH, band), clip)
    color = GOLD if t >= 123 else RED
    cv2.copyTo(HATCH_COLORS[color], hatch, scene)
    if t >= 123:
        _segmented_polyline(scene, edge[::2], (56, 41, 34), GOLD, 2, (8, 4))
    else:
        cv2.polylines(scene, [main], False, (64, 42, 38), 7, cv2.LINE_AA)
        cv2.polylines(scene, [main], False, color, 2, cv2.LINE_AA)

    cv2.subtract(scene, VIGNETTE_RGB, dst=scene)
    return scene, edge


def _safe_point(x, y, xmargin=13, ymargin=15):
    return xmargin < x < W - xmargin and ymargin < y < H - ymargin


def _within(rect, occupied):
    x0, y0, x1, y1 = rect
    if x0 < 8 or x1 > W - 8 or y0 < 10 or y1 > H - 11:
        return False
    return not any(x0 < x3 and x1 > x2 and y0 < y3 and y1 > y2 for x2, y2, x3, y3 in occupied)


@lru_cache(maxsize=256)
def _text_width(text, path, size):
    return _font(path, size).getlength(text)


@lru_cache(maxsize=350)
def _lettering(text, path, size, fill, stroke_width, stroke_fill, anchor):
    font = _font(path, size)
    bounds = font.getbbox(text, anchor=anchor, stroke_width=stroke_width)
    bx, by, right, bottom = bounds
    tile = Image.new("RGBA", (max(1, right - bx), max(1, bottom - by)), (0, 0, 0, 0))
    ImageDraw.Draw(tile).text((-bx, -by), text, font=font, fill=fill, anchor=anchor,
                              stroke_width=stroke_width, stroke_fill=stroke_fill)
    return tile, tile.getchannel("A"), bx, by


def _place(frame, where, text, path, size, fill, anchor="lt", stroke_width=1, stroke_fill=INK):
    tile, mask, bx, by = _lettering(text, path, size, fill, stroke_width, stroke_fill, anchor)
    frame.paste(tile, (round(where[0] + bx), round(where[1] + by)), mask)


def _write_area_labels(frame, camera, edge):
    scale = camera[2]
    if scale < .98:
        return []
    taken = []
    for i, (cn, latin, _, _, kind) in enumerate(AREA_LABELS):
        x, y = _screen(AREA_POINTS[i], camera)
        if not _safe_point(x, y, 96, 34):
            continue
        if kind == "german" and x > edge[int(y) + 2, 0] - 68:
            continue
        color = (197, 165, 155) if kind == "russia" else (179, 188, 174)
        _place(frame, (x, y), cn, FONT_SERIF, 24, color, anchor="mm", stroke_fill=(49, 55, 53))
        _place(frame, (x, y + 23), " ".join(latin), FONT_TALL, 13, color, anchor="mm", stroke_fill=(48, 52, 48))
        taken.append((x - 105, y - 13, x + 105, y + 34))
    return taken


def _write_xy(frame, draw, camera):
    grid_color = (137, 154, 154)
    center = geographic(camera[0], camera[1])
    width_km = camera[2] * W * M_PER_PIXEL / 1000
    km = 100 if width_km < 1400 else 200
    span = km * 1000 / M_PER_PIXEL / camera[2]
    x, y = 31, H - 43
    draw.line([(x, y), (x + span, y)], fill=grid_color, width=1)
    draw.line([(x, y - 4), (x, y + 3)], fill=grid_color, width=1)
    draw.line([(x + span, y - 4), (x + span, y + 3)], fill=grid_color, width=1)
    _place(frame, (x, y + 9), f"{km} KM    /    {center[1]:.1f}°N  {center[0]:.1f}°E", FONT_MONO, 11, grid_color)
    x, y = W - 34, H - 35
    draw.line([(x, y - 17), (x, y + 3)], fill=grid_color, width=1)
    draw.polygon([(x, y - 24), (x - 4, y - 12), (x + 4, y - 12)], fill=grid_color)
    _place(frame, (x, y + 7), "N", FONT_MONO, 12, grid_color, anchor="mt")


def _write_cities(frame, draw, t, camera, edge, occupied):
    screen = _screen(PROJECTED_CITIES, camera)
    markers = [
        (40.0, 0.0, 4), (56.0, 0.0, 0), (92.0, 0.0, 5), (96.0, 0.0, 12),
        (104.0, 0.0, 1), (118.0, 0.0, 6)
    ]
    spotlight = next((index for at, _, index in markers if abs(t - at) < 3.8), None)
    expanded = camera[2] < 1.12
    for i, (city, latin, _, _, priority, default) in sorted(enumerate(CITIES), key=lambda item: (item[1][4], item[0])):
        x, y = screen[i]
        if not _safe_point(x, y, 19, 20):
            continue
        political_x = edge[min(H + 1, max(0, int(y) + 2)), 0]
        color = RED if x > political_x + 4 else BLUE
        if city in {"赫尔辛基", "彼得罗扎沃茨克"}:
            color = (165, 178, 144)
        if abs(political_x - x) < 5 and i < 7 and t > 16:
            color = GOLD
        radius = 6 if priority <= 2 else (4 if priority <= 4 else 2)
        if priority <= 2:
            if i == spotlight:
                at = next(value for value, _, index in markers if index == i)
                reach = int(12 + (t - at + 4) % 2 * 5)
                draw.ellipse((x - reach, y - reach, x + reach, y + reach),
                             outline=(223, 188, 119), width=1)
                reach += 5
                for dx, dy in [(reach, 0), (-reach, 0), (0, reach), (0, -reach)]:
                    draw.line((x + dx * .83, y + dy * .83, x + dx, y + dy), fill=GOLD, width=1)
            draw.ellipse((x - radius - 2, y - radius - 2, x + radius + 2, y + radius + 2),
                         fill=INK, outline=(106, 111, 103), width=1)
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=2)
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=LIGHT)
        else:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=INK, width=1)
        if priority == 5 and not expanded:
            continue
        fs = 26 if i == 0 else 21 if priority <= 2 else 16 if priority <= 4 else 13
        alt = latin if priority < 3 or (latin and not expanded) else ""
        label_width = max(int(_text_width(city, FONT_CJK, fs)), int(_text_width(alt, FONT_TALL, 11)))
        lh = fs + (13 if alt else 0)
        bx, by = 11, 10
        options = {
            "R": (x + bx, y - lh // 2), "L": (x - bx - label_width, y - lh // 2),
            "T": (x - label_width / 2, y - lh - by), "B": (x - label_width / 2, y + by),
        }
        pl = (default,) + tuple(k for k in ("R", "L", "T", "B") if k != default)
        for p in pl:
            sx, sy = options[p]
            rect = (sx - 4, sy - 2, sx + label_width + 4, sy + lh + 2)
            if not _within(rect, occupied) and not (i < 2 and p == pl[-1]):
                continue
            _place(frame, (sx, sy), city, FONT_CJK, fs, LIGHT if priority <= 3 else (209, 210, 194),
                   stroke_width=2 if priority <= 3 else 1)
            if alt:
                _place(frame, (sx, sy + fs + 1), alt, FONT_TALL, 11, GOLD if i == spotlight else color)
            occupied.append(rect)
            break


def render_map(t: float) -> Image.Image:
    """Render a 1376×824 RGB map at time t seconds, clamped to the cut."""
    t = min(144.0, max(0.0, float(t)))
    camera = CAM_SPLINE(t)
    scene, edge = _map_mosaic(t, camera)
    frame = Image.fromarray(scene)
    draw = ImageDraw.Draw(frame)
    boxes = _write_area_labels(frame, camera, edge)
    _write_cities(frame, draw, t, camera, edge, boxes)
    for name, point in zip((a[0] for a in WATER_LABELS), WATER_POINTS):
        x, y = _screen(point, camera)
        size = 12 if "SEA" not in name else 15
        length = _text_width(name, FONT_LATIN, size)
        rect = (x - length * .5 - 3, y - 9, x + length * .5 + 3, y + 9)
        if _within(rect, boxes):
            _place(frame, (x, y), name, FONT_LATIN, size, (160, 192, 202), anchor="mm", stroke_fill=(27, 45, 51))
    _write_xy(frame, draw, camera)
    return frame


if __name__ == "__main__":
    import sys
    from time import perf_counter

    t0 = perf_counter()
    stages = [float(t) for t in sys.argv[1:]] or [0, 29, 57, 76, 106, 137]
    for t in stages:
        render_map(t).save(DATA / f"preview-{int(t):03d}.png")
    print("Generated", stages, "in", round(perf_counter() - t0, 3), "seconds")
