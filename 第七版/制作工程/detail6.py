"""Close-up views and diplomatic maps for the fourth panel of Volga Echo."""
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

from eastmap import BATUM, BATUMI_PORT_DISTRICT as PORT_DISTRICT, CITIES, COAST_INK, PALETTE, display_city_name, edge

HERE = Path(__file__).resolve().parent
V5 = HERE / "detail-legacy"
sys.path.append(str(V5))
SIZE = (420, 303)
MAP_HEIGHT = 245
OCEAN = (13, 28, 35)
INK = (13, 25, 30)
LINE = (56, 87, 87)
PAPER = (211, 227, 215)
MUTE = (126, 151, 149)
CYAN = (140, 216, 204)
AMBER = (232, 178, 123)
RED = (220, 124, 105)
MONO = "/System/Library/Fonts/Menlo.ttc"
FONT = "/System/Library/Fonts/Hiragino Sans GB.ttc"
KAZAKH_REFERENCE = (81, 73, 101)
KAZAKH_INDEPENDENT = (108, 80, 85)
KAZAKH_UNION = (150, 82, 72)

ACCESSION = {
    "1975.02.18": ("索洛缅采夫政府提议谈判", "讨论加盟", True),
    "1975.04.08": ("签署《阿拉木图协定》", "等待批准", True),
    "1975.05.01": ("哈萨克 SSR 正式加入苏联", "最高苏维埃批准", True),
    "1975.05.19": ("朱可夫开始筹备收复失地", "", False),
}
KAZAKH_VIEW = (36.0, 37.2, 89.0, 63.45)

# The same 1974 street plate as the theater production. Bounds correspond to
# the story in the review, including the closed perimeter and final western pocket.
MOSCOW = {
    "1975.10.24": (131.2, 134.8, "外围合围推进", "城西通道尚未切断"),
    "1975.11.03": (138.4, 141.9, "城西缺口已封闭", "德军仍守市区"),
    "1975.11.07": (143.5, 150.65, "城东巷战", "城西与中心仍由德军控制"),
    "1975.11.18": (155.0, 161.3, "苏军控制市中心", "城西仍在交战"),
    "1975.11.26": (164.0, 164.0, "城西德军缴械", "苏军控制全城"),
}

ZUBTSOV = {
    "1975.12.08": (69, 71, "苏军抵达东郊", "德军仍守市中心"),
    "1975.12.22": (75, 77, "苏军控制城区及东、南乡", "陆路连通"),
    "1976.02.12": (78, 78, "上伏尔加对峙", "陆路仍连通"),
    "1976.05.25": (91, 93, "苏军自南郊后撤", "仍守城区"),
    "1976.06.02": (93, 96, "德军夺回南乡", "苏军仍守城区及东乡"),
    "1976.06.10": (100, 104, "德军夺取东乡", "仅余一条陆路"),
    "1976.06.17": (105, 106, "陆路切断", "苏军坚守被围城区"),
    "1976.06.26": (106, 106, "祖布佐夫空域交战", "城区仍被围"),
    "1976.08.08": (134, 136, "白帆攻势发起", "城区仍被围"),
    "1976.08.16": (136, 137, "苏军收复东乡", "城区仍被围"),
    "1976.08.25": (139, 143, "苏军收复南乡", "城区仍被围"),
    "1976.09.04": (144, 145, "城东陆路打通", "祖布佐夫解围"),
    "1976.09.19": (148, 150, "苏军占据局部空中优势", "勒热夫仍由德军控制"),
    "1976.10.07": (156, 157, "苏军攻占勒热夫", "兵锋转向维亚济马"),
}

# Local timeline keys corresponding to the theater's dated outcomes. The cap on a
# destination is the last tested local configuration before the reported change.
# This keeps a passage open or a defended locality in its old color until the report.
CITY_SETTLED = {
    "1975.10.14": (130.0, 130.0, "莫斯科空域交战", "德军仍守市区"),
    "1975.10.24": (134.0, 134.0, "莫斯科外围交战", "德军仍守市区"),
    "1975.11.03": (138.4, 137.94, "包围圈逐步收紧", "城西通道尚未切断"),
    "1975.11.07": (143.5, 143.05, "苏军已完成外围合围", "德军仍守市区"),
    "1975.11.18": (155.0, 153.94, "城东巷战向市中心推进", "德军仍守克里姆林宫一带"),
    "1975.11.26": (164.0, 163.35, "城西德军阵地缩小", "苏军已控制市中心"),
}

VALLEY_SETTLED = {
    "1975.12.08": (70.0, 70.0, "苏军向祖布佐夫推进", "德军仍守市中心"),
    "1975.12.22": (78.0, 75.94, "苏军攻入祖布佐夫东郊", "德军仍守市中心"),
    "1976.02.12": (78.0, 78.0, "上伏尔加进入冬季对峙", "祖布佐夫陆路连通"),
    "1976.05.25": (93.0, 93.0, "德军在祖布佐夫南侧集结", "苏军仍守城区"),
    "1976.06.02": (96.0, 94.44, "德军向祖布佐夫南乡推进", "苏军仍守城区及东乡"),
    "1976.06.10": (104.0, 102.34, "德军进逼祖布佐夫东乡", "通往加里宁的陆路仍连通"),
    "1976.06.17": (106.0, 105.94, "德军压缩城东通道", "苏军仍保有最后一段陆路"),
    "1976.06.26": (106.0, 106.0, "苏军坚守被围城区", "城区陆路仍未打通"),
    "1976.08.08": (136.0, 135.9, "围城仍在继续", "苏军继续守住城区"),
    "1976.08.16": (137.0, 136.82, "白帆攻势向东乡推进", "祖布佐夫城区仍被围"),
    "1976.08.25": (143.0, 142.46, "苏军从东乡向南推进", "祖布佐夫城区仍被围"),
    "1976.09.04": (145.0, 144.92, "苏军由东、南两面靠近城区", "最后一段通道仍在交战"),
    "1976.09.19": (151.0, 151.0, "解围后苏军向勒热夫推进", "德军仍守勒热夫"),
    "1976.10.07": (157.0, 156.94, "苏军进逼勒热夫", "德军仍守城区"),
}
CITY_KEYS = tuple(CITY_SETTLED)
VALLEY_KEYS = tuple(VALLEY_SETTLED)
LOCAL_SAMPLES = 48
CITY_FIELD_TIMES = (130.0, 134.0, 137.94, 138.4, 143.05, 143.5, 153.94, 155.0, 163.35, 164.0)
CITY_WEST_LINK = ((0, 143), (39, 141), (71, 147), (99, 144), (127, 153))
# The downtown historical street plate is fixed. These interpretive outlines
# give the reported general districts a readable sequence on that plate.
CITY_WEST_OPEN = (
    (-2, 66), (49, 60), (77, 34), (111, 41), (137, 30), (175, 45), (203, 27),
    (231, 34), (248, 26), (278, 43), (311, 45), (315, 62), (341, 74),
    (336, 91), (361, 105), (356, 130), (389, 139), (385, 156), (368, 163),
    (381, 187), (359, 199), (350, 221), (325, 222), (315, 249), (290, 243),
    (268, 257), (239, 247), (216, 259), (193, 244), (169, 253), (146, 240),
    (109, 251), (85, 226), (57, 230), (43, 211), (22, 214), (-2, 203),
)
CITY_ENCIRCLED = (
    (62, 96), (82, 73), (108, 79), (130, 56), (165, 61), (189, 48),
    (213, 57), (239, 49), (255, 63), (281, 61), (293, 77), (312, 76),
    (314, 92), (341, 101), (338, 118), (356, 127), (350, 153), (362, 170),
    (350, 189), (358, 205), (329, 218), (311, 211), (298, 234), (266, 234),
    (247, 244), (224, 234), (212, 244), (187, 232), (165, 238), (133, 221),
    (107, 229), (94, 206), (74, 206), (72, 183), (53, 171), (63, 152),
    (55, 134), (66, 120),
)
CITY_EAST_LOST = (
    (78, 91), (101, 74), (120, 79), (140, 65), (167, 69), (185, 59),
    (214, 72), (233, 67), (254, 80), (256, 96), (277, 98), (267, 124),
    (287, 133), (276, 149), (285, 168), (267, 181), (273, 207), (241, 203),
    (231, 223), (206, 227), (184, 218), (161, 226), (131, 210), (105, 207),
    (97, 186), (75, 186), (80, 163), (65, 152), (74, 133), (66, 115),
)
CITY_KREMLIN_HELD = (
    (66, 127), (83, 105), (99, 112), (122, 98), (142, 111), (160, 100),
    (182, 111), (194, 126), (211, 130), (216, 144), (204, 166), (181, 168),
    (178, 195), (151, 202), (134, 189), (111, 202), (104, 184), (84, 186),
    (72, 168), (59, 155),
)
CITY_WEST_HELD = (
    (64, 131), (85, 113), (101, 123), (121, 108), (142, 124), (167, 117),
    (172, 137), (159, 157), (170, 169), (159, 188), (135, 181), (122, 199),
    (102, 185), (80, 187), (72, 169), (58, 157),
)
CITY_LAST_HOLDOUT = ((82, 134), (99, 128), (108, 132), (121, 124), (138, 140),
                     (129, 148), (138, 160), (124, 172), (112, 164), (97, 177),
                     (84, 169), (79, 155), (71, 146))

# Diplomatic maps use the appropriate geography. Event wording stays in the
# report panel, so these cards only annotate the named parties and outcomes.
DIPLOMACY = {
    "1975.06.04": ("world", ("wash", "nz", "de"), "对德海运承保预警", "OFN"),
    "1975.06.08": ("eurasia", ("tokyo", "de"), "暂停对德新增贸易贷款", "CPS"),
    "1975.09.22": ("europe", ("sw", "de", "mos"), "瑞典提议斡旋", ""),
    "1976.01.15": ("world", ("wash", "nz", "de"), "停止承保新增合同", "OFN"),
    "1976.03.04": ("world", ("wash", "can", "aus", "nz", "de"), "冻结资产／限制机床出口", "OFN"),
    "1976.03.25": ("europe", ("rome", "de"), "限制德国新增港口转运", ""),
    "1976.04.18": ("eurasia", ("tokyo", "de", "sw"), "拒绝延展指定贷款", "CPS"),
    "1976.07.10": ("world", ("can", "aus", "nz", "gorky"), "援苏采购贷款与食品", "OFN"),
    "1976.07.27": ("europe", ("slov", "de"), "维持对德钢材合同", "EP"),
    "1976.08.02": ("world", ("can", "aus", "nz", "gorky"), "采购款拨付／食品启运", "OFN"),
    "1977.03.12": ("eurasia", ("tokyo", "de"), "日本警告冻结官方结算", "CPS"),
    "1977.08.31": ("europe", ("sw", "de", "mos"), "瑞典斡旋／核通牒撤回", ""),
}

# Political dispatches that share a day with sea or land bulletins.
CRISIS_DIPLOMACY = {
    ("1977.02.20", 0): ("europe", ("de", "kyiv"), "日耳曼尼亚发出首次核警告", ""),
    ("1977.03.04", 0): ("world", ("wash", "de"), "OFN 谴责核威胁", ""),
    ("1977.03.04", 1): ("world", ("wash", "de"), "美国向日耳曼尼亚发出警告", ""),
    ("1977.06.12", 0): ("central", ("de", "sevastopol"), "德国再提核威胁", ""),
    ("1977.06.12", 1): ("world", ("wash", "tokyo", "sw", "de"), "美日要求撤回威胁", "瑞典重启联络"),
    ("1977.08.26", 0): ("central", ("de", "ratibor"), "德国发出核通牒", ""),
    ("1977.08.28", 0): ("world", ("wash", "de"), "美国再次警告日耳曼尼亚", ""),
    ("1977.08.28", 1): ("eurasia", ("tokyo", "de"), "日本警告暂停对德结算", ""),
    ("1977.08.31", 0): ("europe", ("sw", "de", "ratibor"), "瑞典转交停火条件", ""),
    ("1977.08.31", 1): ("europe", ("sw", "de", "mos"), "德国撤回核通牒", ""),
    ("1977.09.05", 0): ("europe", ("de", "mos"), "东线停火生效", "德方解除核戒备"),
}

PINS = {
    "wash": (-77.04,38.91,"华盛顿"), "de": (13.40,52.52,"德国"),
    "tokyo": (139.69,35.68,"东京"), "nz": (174.78,-41.29,"新西兰"),
    "can": (-75.70,45.42,"渥太华"), "gorky": (44.00,56.33,"高尔基"),
    "slov": (17.11,48.15,"斯洛伐克"), "sw": (18.07,59.33,"斯德哥尔摩"),
    "mos": (37.62,55.75,"莫斯科"), "aus": (149.13,-35.28,"澳大利亚"),
    "rome": (12.49,41.89,"罗马"),
    "ratibor": (18.22,50.09,"拉蒂博尔"), "kyiv": (30.52,50.45,"基辅"),
    "sevastopol": (33.52,44.62,"塞瓦斯托波尔"),
}
CITY_PIN_LABELS = {"nz": "惠灵顿", "slov": "布拉迪斯拉发", "aus": "堪培拉"}
BOUNDS = {"eurasia": (-11, -6, 168, 79),
          "world": (-140, -56, 191, 79), "europe": (4, 45, 45, 64),
          "central": (-1, 40, 40, 61)}
PIN_OFFSETS = {
    "wash": (8, 9, "lt"), "can": (7, -15, "lt"), "de": (-8, -7, "rt"),
    "tokyo": (7, 7, "lt"), "nz": (4, 11, "rt"), "aus": (-9, -9, "rt"),
    "gorky": (10, -8, "lt"), "slov": (9, 6, "lt"), "sw": (9, 6, "lt"),
    "mos": (-8, 9, "rt"), "rome": (-8, -7, "rt"),
    "kyiv": (8, 8, "lt"), "ratibor": (7, 6, "lt"), "sevastopol": (-7, 7, "rt"),
}

@lru_cache(maxsize=16)
def face(size, mono=False):
    return ImageFont.truetype(MONO if mono else FONT, size)


def text(draw, xy, value, *, size=16, color=PAPER, anchor="lt", mono=False, stroke=1):
    draw.text(xy, value, font=face(size, mono), fill=color, anchor=anchor,
              stroke_width=stroke, stroke_fill=INK)


def project(lon, lat, kind):
    west, south, east, north = BOUNDS[kind]
    return ((lon - west) * SIZE[0] / (east - west),
            (north - lat) * MAP_HEIGHT / (north - south))


@lru_cache(maxsize=5)
def geographic_plate(kind):
    if kind == "central":
        return detailed_plate(BOUNDS["central"])
    source = V5 / "map-data" / f"record-{kind}.png"
    chart = Image.open(source).convert("RGB").resize((SIZE[0], MAP_HEIGHT), Image.Resampling.LANCZOS)
    image = Image.new("RGB", SIZE, INK)
    image.paste(chart)
    return image


def status(image, lead, right="", accent=CYAN):
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, MAP_HEIGHT, SIZE[0], SIZE[1]), fill=INK)
    draw.line((0, MAP_HEIGHT, SIZE[0] - 1, MAP_HEIGHT), fill=LINE)
    text(draw, (12, 275), lead, size=17, color=accent, anchor="lm", stroke=0)
    if right:
        text(draw, (SIZE[0] - 12, 275), right, size=15, color=PAPER, anchor="rm", stroke=0)
    return image


def dotted(draw, start, end, color, gap=9):
    from math import hypot
    x, y = start
    dx, dy = end[0] - x, end[1] - y
    length = max(1, hypot(dx, dy))
    for t in range(0, int(length), gap):
        u, v = t / length, min(1, (t + 3) / length)
        draw.line((x + dx*u, y + dy*u, x + dx*v, y + dy*v), fill=color)


def point(draw, xy, color):
    x, y = xy
    draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline=color, fill=INK)
    draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=color)


@lru_cache(maxsize=16)
def diplomatic(date, report=None, *, cities_only=False):
    key = (date, report)
    kind, parties, note, bloc = CRISIS_DIPLOMACY[key] if key in CRISIS_DIPLOMACY else DIPLOMACY[date]
    if "rome" in parties:
        kind = "central"
    chart = geographic_plate(kind).copy()
    draw = ImageDraw.Draw(chart)
    for pin in parties:
        lon, lat, label = PINS[pin]
        if cities_only:
            label = CITY_PIN_LABELS.get(pin, label)
            if pin in {"de", "sevastopol"}:
                label = display_city_name("germania" if pin == "de" else pin, date)
        x, y = project(lon, lat, kind)
        color = AMBER if pin == "de" else CYAN
        point(draw, (x, y), color)
        dx, dy, anchor = PIN_OFFSETS[pin]
        text(draw, (x + dx, y + dy), label, color=color, anchor=anchor)
    return status(chart, note, bloc)


@lru_cache(maxsize=1)
def moscow_fields():
    import cv2
    import moscow_v31 as streets
    import numpy as np

    shape = (streets.HEIGHT, streets.WIDTH)

    def district(polygon):
        field = np.zeros(shape, dtype="uint8")
        cv2.fillPoly(field, [np.asarray(polygon, dtype="int32")], 1)
        blurred = cv2.GaussianBlur(field.astype("float32"), (0, 0), 2.2)
        return np.uint8(blurred >= .5)

    closed = district(CITY_ENCIRCLED)
    approach = closed.copy()
    cv2.polylines(approach, [np.asarray(CITY_WEST_LINK, dtype="int32")], False, 1, 9)
    contained = cv2.erode(closed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 7)))
    masks = [np.ones(shape, dtype="uint8"), district(CITY_WEST_OPEN), approach, closed,
             contained, district(CITY_EAST_LOST), district(CITY_KREMLIN_HELD),
             district(CITY_WEST_HELD), district(CITY_LAST_HOLDOUT), np.zeros(shape, dtype="uint8")]
    fields = []
    for mask in masks:
        if mask.all() or not mask.any():
            fields.append(np.full(shape, 29.0 if mask.all() else -29.0, dtype="float32"))
            continue
        inside = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        outside = cv2.distanceTransform(1 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        fields.append(np.clip(inside - outside, -45, 45))
    return fields


def moscow_city_field(time):
    import cv2
    import numpy as np

    fields = moscow_fields()
    index = max(0, min(len(fields) - 2, bisect_right(CITY_FIELD_TIMES, time) - 1))
    left, right = CITY_FIELD_TIMES[index:index+2]
    progress = min(1, max(0, (time-left)/(right-left)))
    field = fields[index]*(1-progress) + fields[index+1]*progress
    if 134.0 <= time <= 137.94:
        # The narrowing western passage remains joined through the last frame before closure.
        width = round(9 + 23*(137.94-time)/3.94)
        cv2.polylines(field, [np.asarray(CITY_WEST_LINK, dtype="int32")], False, 1.2, width)
    return field


def moscow_street_view(time):
    import cv2
    import moscow_v31 as streets
    import numpy as np
    import siege5

    german, soviet = siege5.city_plates()
    field = moscow_city_field(time)
    mix = np.clip(.5 - field / 2, 0, 1)[:, :, None]
    pixels = np.rint(german + (soviet.astype("float32") - german) * mix).astype("uint8")
    paint = np.uint8(field > 0)
    border = cv2.morphologyEx(paint, cv2.MORPH_GRADIENT, np.ones((3, 3), dtype="uint8"))
    opacity = cv2.GaussianBlur(border.astype("float32"), (3, 3), .65)[:, :, None] * .82
    pixels = np.rint(pixels * (1 - opacity) + np.array([226, 146, 111]) * opacity).astype("uint8")
    urban = Image.fromarray(pixels).convert("RGBA")
    urban.alpha_composite(streets.lettering())
    x, y = map(round, streets.pixels(streets.CITY_POINT))
    point(ImageDraw.Draw(urban), (x, y), RED if field[y, x] <= 0 else AMBER)
    return urban.convert("RGB").resize((SIZE[0], MAP_HEIGHT), Image.Resampling.LANCZOS)


def local_caption(panel, first, second):
    chart = Image.new("RGB", SIZE, INK)
    chart.paste(panel, (0, 0))
    draw = ImageDraw.Draw(chart)
    draw.rectangle((0, MAP_HEIGHT, SIZE[0], SIZE[1]), fill=INK)
    draw.line((0, MAP_HEIGHT, SIZE[0] - 1, MAP_HEIGHT), fill=LINE)
    text(draw, (13, 255), first, size=16, color=CYAN, stroke=0)
    text(draw, (13, 278), second, size=16, stroke=0)
    return chart


@lru_cache(maxsize=144)
def local_picture(city, time, first, second):
    if city:
        panel = moscow_street_view(time)
    else:
        import map_v3
        panel = map_v3.render_detail(time, (SIZE[0], MAP_HEIGHT), active=())
    return local_caption(panel, first, second)


def upper_volga_view(main_plate, project, first, second):
    # Use the movie's already painted territory and border, including its city/river labels.
    cx, cy = project(35.45, 56.28)
    width = 236
    height = round(width * MAP_HEIGHT / SIZE[0])
    left = max(0, min(main_plate.width - width, round(cx-width/2)))
    top = max(0, min(main_plate.height - height, round(cy-height/2)))
    box = (left, top, left+width, top+height)
    panel = main_plate.crop(box).resize((SIZE[0], MAP_HEIGHT), Image.Resampling.LANCZOS)
    # The outer frame softens partial large-area labels inherited from the theater plate.
    panel.paste(INK, mask=valley_edge_matte())
    return local_caption(panel, first, second)


@lru_cache(maxsize=1)
def valley_edge_matte():
    height = MAP_HEIGHT
    fade = [max(0, 221 - min(y, height - y - 1) * 9) for y in range(height)]
    strip = Image.new("L", (1, height))
    strip.putdata(fade)
    return strip.resize((SIZE[0], height), Image.Resampling.NEAREST)


def northern(date, tick):
    city = date in MOSCOW
    lo, hi, first, second = (MOSCOW if city else ZUBTSOV)[date]
    return local_picture(city, lo + (hi-lo) * tick / 36, first, second)


def detail_during(current_date: str, target_date: str, progress: float, fraction: float = 1.0,
                  main_plate: Image.Image | None = None, project=None) -> Image.Image | None:
    """Show progress toward the next local territorial dispatch on the same view.

    Province, corridor and district results switch at the dated endpoint. A source
    date with a nonterritorial update is resolved to the latest finished local event.
    The caller gives archival and diplomacy cutaways priority over this picture.
    When available, the upper-Volga panel uses the very same raster as the main theater.
    """
    if CITY_KEYS[0] <= current_date < VALLEY_KEYS[0]:
        keys, settled, finished, city = CITY_KEYS, CITY_SETTLED, MOSCOW, True
    elif VALLEY_KEYS[0] <= current_date < "1976.11.03":
        keys, settled, finished, city = VALLEY_KEYS, VALLEY_SETTLED, ZUBTSOV, False
    else:
        return None

    def picture(time, first, second):
        if not city and main_plate is not None and project is not None:
            return upper_volga_view(main_plate, project, first, second)
        return local_picture(city, time, first, second)

    start = keys[bisect_right(keys, current_date) - 1]
    end = target_date if target_date in settled else start
    if end <= start or progress <= 0:
        shown = start
    elif progress >= 1:
        shown = end
    else:
        _, cap, first, second = settled[end]
        initial = settled[start][0]
        if cap != initial:
            step = min(LOCAL_SAMPLES - 1, int(progress * LOCAL_SAMPLES))
            time = initial + (cap - initial) * step / (LOCAL_SAMPLES - 1)
            return picture(time, first, second)
        shown = start

    time, _, first, second = settled[shown]
    if shown in finished:
        _, _, first, second = finished[shown]
    return picture(time, first, second)


def detail(date: str, fraction: float = 1.0, *, cities_only=False):
    """Return a read-only RGB panel or None when the main map supplies the view."""
    if date in ACCESSION:
        return accession_card(date, cities_only=cities_only)
    if date == "1975.07.14" and fraction >= .5:
        return caucasus_declaration()
    if date in MOSCOW or date in ZUBTSOV:
        return northern(date, max(0, min(36, round(fraction * 36))))
    if date in DIPLOMACY:
        return diplomatic(date, cities_only=cities_only)
    if date == "1977.04.12":
        return bosphorus(cities_only=cities_only)
    if date in HARBORS:
        return diplomatic_harbor(date, cities_only=cities_only)
    if date in BATUMI:
        return batumi(date, cities_only=cities_only)
    return None

BATUMI = {
    "1977.10.12": ("苏方提出归还巴统", "港口仍由土方管理"),
    "1978.02.15": ("商业泊位保留十五年", "拟定民用港安排"),
    "1978.06.21": ("巴统议定书签署", "虚线划出移交范围"),
    "1978.10.01": ("苏方接管港务与海关", "巴统为民用港"),
}
BATUMI_BOX = (41.22, 41.43, 42.06, 41.885)
STRAIT_BOX = (28.59, 40.79, 29.48, 41.35)
HARBOR_BOX = (24.3, 40.3, 36.9, 48.4)
CAUCASUS_BOX = (34, 38.2, 52.6, 49.7)
CAUCASUS_NORTH = (
    (36.62,46.05), (37.5,47.28), (38.69,47.68), (39.13,48.3),
    (40.58,48.6), (41.7,48.42), (43.26,48.06), (45.00,47.5), (48,47.3),
    (50.5,40), (43,38.2), (37,40), (36.62,45.52),
)
HARBORS = {
    "1976.05.12": ((30.730, 46.480), "敖德萨", "罗马尼亚拒绝德国接管港务", "民用码头照常运作"),
    "1976.12.15": ((27.916, 43.205), "瓦尔纳", "保加利亚拒绝增设基地", "既有港务协定照旧"),
}
def regional_xy(lon, lat, bounds):
    west, south, east, north = bounds
    return (int(round((lon - west) * SIZE[0] / (east - west))),
            int(round((north - lat) * MAP_HEIGHT / (north - south))))


def detailed_plate(bounds):
    """Local background, backed by a cached vector coastline raster."""
    from pathlib import Path
    import json
    from shapely.geometry import shape, box

    kind = {BOUNDS["central"]: "central", BATUMI_BOX: "batumi", STRAIT_BOX: "strait",
            HARBOR_BOX: "harbors", CAUCASUS_BOX: "caucasus-coast", KAZAKH_VIEW: "eurasia-accession"}[bounds]
    cache = HERE / "detail-data" / f"{kind}.png"
    if cache.exists():
        import numpy as np
        with Image.open(cache) as asset:
            pixels = np.array(asset.convert("RGB"))
        pixels[np.all(pixels == (96, 137, 132), axis=2)] = COAST_INK
        return Image.fromarray(pixels)

    source = HERE / "cartography-data" / "land10.json"
    outline = json.loads(source.read_text())
    clip = box(*bounds)
    west, south, east, north = bounds
    image = Image.new("RGB", SIZE, OCEAN)
    draw = ImageDraw.Draw(image)
    for feature in outline["features"]:
        region = feature.get("bbox")
        if region and (west > region[2] or east < region[0] or south > region[3] or north < region[1]):
            continue
        land = shape(feature["geometry"]).intersection(clip)
        polygons = land.geoms if hasattr(land, "geoms") else (land,)
        for unit in polygons:
            if unit.geom_type != "Polygon" or unit.is_empty:
                continue
            xy = [regional_xy(x, y, bounds) for x, y, *_ in unit.exterior.coords]
            draw.polygon(xy, fill=(49, 69, 67), outline=COAST_INK)
            for ring in unit.interiors:
                draw.polygon([regional_xy(x, y, bounds) for x, y, *_ in ring.coords],
                             fill=OCEAN, outline=COAST_INK)
    return image


@lru_cache(maxsize=3)
def coastal_plate(bounds):
    return detailed_plate(bounds)


@lru_cache(maxsize=4)
def batumi(date, *, cities_only=False):
    plate = coastal_plate(BATUMI_BOX)
    chart = plate.copy()
    draw = ImageDraw.Draw(chart)
    port = regional_xy(41.637, 41.647, BATUMI_BOX)
    if date in {"1978.06.21", "1978.10.01"}:
        polygon = [regional_xy(x, y, BATUMI_BOX) for x, y in PORT_DISTRICT]
        if date == "1978.10.01":
            import numpy as np
            mask = Image.new("L", SIZE)
            ImageDraw.Draw(mask).polygon(polygon, fill=255)
            land = np.any(np.array(plate) != np.array(OCEAN), axis=2)
            mask = Image.fromarray(np.where(land, np.array(mask), 0).astype("uint8"))
            fill = Image.new("RGB", SIZE, tuple(int(channel) for channel in PALETTE[BATUM]))
            chart.paste(fill, (0, 0), mask)
        else:
            for start, end in zip(polygon, polygon[1:] + polygon[:1]):
                dotted(draw, start, end, AMBER, gap=6)
    point(draw, port, CYAN if date == "1978.10.01" else AMBER)
    text(draw, (port[0] + 12, port[1] - 10), "巴统", size=20)
    if not cities_only:
        text(draw, (103, 81), "黑海", size=16, color=MUTE)
    sarpi_xy = regional_xy(41.553, 41.528, BATUMI_BOX)
    point(draw, sarpi_xy, MUTE)
    text(draw, (sarpi_xy[0] + 8, sarpi_xy[1] - 5), "萨尔皮", size=14)
    kobuleti_xy = regional_xy(41.776, 41.821, BATUMI_BOX)
    point(draw, kobuleti_xy, MUTE)
    text(draw, (kobuleti_xy[0] + 8, kobuleti_xy[1] - 7), "科布列季", size=14)
    name, lon, lat, *_ = CITIES['keda']
    x, y = regional_xy(lon, lat, BATUMI_BOX)
    point(draw, (x, y), MUTE)
    text(draw, (x + 8, y - 7), name, size=14)
    return status(chart, *BATUMI[date])


@lru_cache(maxsize=2)
def bosphorus(*, cities_only=False):
    chart = coastal_plate(STRAIT_BOX).copy()
    draw = ImageDraw.Draw(chart)
    ist = regional_xy(28.979, 41.010, STRAIT_BOX)
    point(draw, ist, CYAN)
    text(draw, (ist[0] + 12, ist[1] + 6), "伊斯坦布尔", size=16)
    if not cities_only:
        text(draw, (28, 209), "马尔马拉海", size=16, color=MUTE)
        text(draw, (319, 40), "黑海", size=16, color=MUTE)
    return status(chart, "拒绝苏德新增军事通行", "既有通行制度照旧")


@lru_cache(maxsize=2)
def diplomatic_harbor(date, *, cities_only=False):
    location, name, lead, second = HARBORS[date]
    chart = coastal_plate(HARBOR_BOX).copy()
    draw = ImageDraw.Draw(chart)
    xy = regional_xy(*location, HARBOR_BOX)
    point(draw, xy, AMBER)
    text(draw, (xy[0] + 12, xy[1] + 7), name, size=18)
    if not cities_only:
        text(draw, (286, 178), "黑海", size=16, color=MUTE)
    return status(chart, lead, second)


@lru_cache(maxsize=1)
def accession_geography():
    import json
    import cv2
    import numpy as np
    from pyproj import Transformer
    from shapely.geometry import box, shape

    west, south, east, north = KAZAKH_VIEW
    window = box(*KAZAKH_VIEW)

    def paint_polygon(draw, geometry, value):
        inside = shape(geometry).intersection(window)
        for part in inside.geoms if hasattr(inside, "geoms") else (inside,):
            if part.geom_type != "Polygon" or part.is_empty:
                continue
            draw.polygon([regional_xy(x, y, KAZAKH_VIEW) for x, y, *_ in part.exterior.coords], fill=value)

    chart = detailed_plate(KAZAKH_VIEW)
    water = ImageDraw.Draw(chart)
    lakes = json.loads((HERE / "cartography-data" / "lakes10.json").read_text())["features"]
    for lake in lakes:
        left, bottom, right, top = lake["bbox"]
        if left <= east and right >= west and bottom <= north and top >= south:
            paint_polygon(water, lake["geometry"], OCEAN)

    admin = json.loads((HERE / "ne_countries.geojson").read_text())["features"]
    kazakh = next(record["geometry"] for record in admin if record["properties"]["ADM0_A3"] == "KAZ")
    footprint = Image.new("L", SIZE)
    paint_polygon(ImageDraw.Draw(footprint), kazakh, 1)
    region = np.asarray(footprint).copy().astype(bool)

    # Within the existing geographic atlas coverage, favor the published TNO
    # reference over the modern boundary file. The accession itself preserves edges.
    ref_file = HERE / "tno-south-ownership.npz"
    if ref_file.exists():
        with np.load(ref_file) as data:
            classified = data["owner"]
        xy = Transformer.from_crs(
            "EPSG:4326", "+proj=lcc +lat_1=43 +lat_2=61 +lat_0=51.6 +lon_0=31.2 +datum=WGS84",
            always_xy=True,
        )
        rows, cols = np.indices(region.shape)
        lon = west + (east - west) * cols / SIZE[0]
        lat = north - (north - south) * rows / MAP_HEIGHT
        gx, gy = xy.transform(lon, lat)
        labels = cv2.remap(classified, (gx / 2630 + classified.shape[1]/2).astype("float32"),
                           (classified.shape[0]/2 - gy / 2630).astype("float32"), cv2.INTER_NEAREST)
        region[labels != 0] = labels[labels != 0] == 4

    solid = np.any(np.asarray(chart) != OCEAN, axis=2)
    region &= solid
    dry_edges = edge(np.uint8(region), np.uint8(solid) * 255)
    fill = Image.fromarray(np.uint8(region) * 255)
    return chart, fill, Image.fromarray(dry_edges)


@lru_cache(maxsize=4)
def accession_card(date, *, cities_only=False):
    caption, right, almaty_pin = ACCESSION[date]
    joined = date >= "1975.05.01"
    base, region, boundary = accession_geography()
    chart = base.copy()
    chart.paste(KAZAKH_UNION if joined else KAZAKH_INDEPENDENT, mask=region)
    chart.paste((194, 140, 132) if joined else (150, 132, 165), mask=boundary)
    draw = ImageDraw.Draw(chart)
    if not cities_only:
        text(draw, (257, 123), "哈萨克 SSR", color=(234, 196, 184) if joined else (213, 189, 226),
             size=18, anchor="mm")
        text(draw, (100, 180), "里海", size=14, color=MUTE, anchor="mm")
    gorky = regional_xy(44.003, 56.327, KAZAKH_VIEW)
    point(draw, gorky, CYAN)
    text(draw, (gorky[0] + 9, gorky[1] - 4), "高尔基", color=CYAN)
    if almaty_pin:
        almaty = regional_xy(76.886, 43.238, KAZAKH_VIEW)
        point(draw, almaty, CYAN if joined else AMBER)
        text(draw, (almaty[0] + 9, almaty[1] + 2), "阿拉木图")
    return status(chart, caption, right)


def build_caucasus_plate():
    import json
    import zipfile
    import cv2
    import numpy as np
    from pyproj import Transformer
    from shapely.geometry import shape, box

    bounds = CAUCASUS_BOX
    clip = box(*bounds)
    base = detailed_plate(bounds)
    land = np.any(np.array(base) != np.array(OCEAN), axis=2)
    factions = Image.new("L", SIZE)
    d = ImageDraw.Draw(factions)
    north = ((38.9,49.7),(39.0,48.6),(43.8,48.05),(47.6,47.45),(52.6,47.0),(52.6,49.7))
    d.polygon([regional_xy(x, y, bounds) for x,y in north], fill=3)
    d.polygon([regional_xy(x, y, bounds) for x,y in CAUCASUS_NORTH], fill=1)

    countries = json.loads((HERE / "ne_countries.geojson").read_text())["features"]
    for ft in countries:
        iso = ft["properties"]["ADM0_A3"]
        if iso not in {"GEO", "ARM", "AZE", "TUR", "KAZ"}:
            continue
        area = shape(ft["geometry"]).intersection(clip)
        for unit in area.geoms if hasattr(area, "geoms") else (area,):
            if unit.geom_type == "Polygon" and not unit.is_empty:
                d.polygon([regional_xy(x,y,bounds) for x,y,*_ in unit.exterior.coords],
                          fill=2 if iso == "TUR" else 5 if iso == "KAZ" else 1)
    d.polygon([regional_xy(x, y, bounds) for x,y in PORT_DISTRICT], fill=2)
    territory = np.array(factions)
    region_file = HERE / "tno-south-ownership.npz"
    if region_file.exists():
        with np.load(region_file) as region_data:
            atlas = region_data["owner"]
        azimuth = Transformer.from_crs(
            "EPSG:4326", "+proj=lcc +lat_1=43 +lat_2=61 +lat_0=51.6 +lon_0=31.2 +datum=WGS84",
            always_xy=True,
        )
        rows, cols = np.indices(territory.shape)
        west, south, east, north = bounds
        lon = west + (east-west) * cols / SIZE[0]
        lat = north - (north-south) * rows / SIZE[1]
        x, y = azimuth.transform(lon, lat)
        close_region = cv2.remap(atlas, (x / 2630 + atlas.shape[1]/2).astype('float32'),
                                 (atlas.shape[0]/2 - y / 2630).astype('float32'), cv2.INTER_NEAREST)
        labels = np.array([0, 4, 1, 3, 5, 6], dtype='uint8')
        sourced = (close_region != 0) & (territory != 2)
        territory[sourced] = labels[close_region[sourced]]
        # Continue the west-side occupied land across the reference window edge.
        # The Azov and the Black Sea are still assigned by the coastline plate.
        edge_slate = (lon < 36.6) & (lat > 45.23) & (territory == 0)
        territory[edge_slate] = 6
    palette = np.array([(52, 65, 66), (72, 62, 70), (69, 85, 78), (111, 61, 62),
                        (53, 63, 68), KAZAKH_REFERENCE, (59, 63, 70)], dtype="float32")

    relief_file = HERE / "cartography-data" / "relief.zip"
    with zipfile.ZipFile(relief_file) as archive:
        full = Image.open(archive.open("GRAY_50M_SR_W.tif")).convert("L")
        w, h = full.size
        west, south, east, north = bounds
        extent = ((west + 180) / 360 * w, (90 - north) / 180 * h,
                  (east + 180) / 360 * w, (90 - south) / 180 * h)
        relief = np.array(full.transform(SIZE, Image.Transform.EXTENT, extent,
                                        resample=Image.Resampling.BICUBIC), dtype="float32")
    shade = np.clip((relief - 181) * .17 + (relief - cv2.GaussianBlur(relief,(0,0),2)) * .61, -20, 25)
    rgb = np.array(base)
    rgb[land] = np.clip(palette[territory[land]] + shade[land,None],0,255).astype("uint8")
    boundary = edge(territory, np.uint8(land) * 255) != 0
    sea_edge = (cv2.morphologyEx(land.astype("uint8"), cv2.MORPH_GRADIENT,
                                 np.ones((2,2),np.uint8)) > 0) & land
    rgb[boundary] = (132, 124, 114)
    rgb[sea_edge] = COAST_INK
    return Image.fromarray(rgb, "RGB")


@lru_cache(maxsize=1)
def caucasus_declaration():
    import numpy as np

    asset = HERE / "detail-data" / "caucasus.png"
    if asset.exists():
        with Image.open(asset) as cached:
            pixels = np.array(cached.convert("RGB"))
        pixels[np.all(pixels == (103, 139, 134), axis=2)] = COAST_INK
        chart = Image.fromarray(pixels)
    else:
        chart = build_caucasus_plate()
    # Preserve exact cached relief values and surroundings. Only recolor the
    # original Kazakh fill; all relief pixels share the same channel offset.
    colors = np.asarray(chart, dtype="int16").copy()
    relative = colors - np.asarray(KAZAKH_REFERENCE)
    kazakh_fill = (relative[:, :, 0] == relative[:, :, 1]) & (relative[:, :, 0] == relative[:, :, 2])
    colors[kazakh_fill] = np.asarray(KAZAKH_UNION) + relative[kazakh_fill]
    chart = Image.fromarray(colors.clip(0, 255).astype("uint8"))
    draw = ImageDraw.Draw(chart)
    text(draw, (216, 135), "高加索专员辖区", size=21, anchor="mm")
    if (HERE / "tno-south-ownership.npz").exists():
        text(draw, (214, 24), "莫斯科专员辖区", size=14, color=MUTE, anchor="mm")
        text(draw, (368, 27), "哈萨克 SSR", size=14, color=(232,191,183), anchor="mm")
    text(draw, (60, 173), "黑海", size=16, color=MUTE)
    text(draw, (347, 178), "里海", size=16, color=MUTE)
    text(draw, (72, 220), "土耳其", size=14, color=MUTE)
    for coords, name, color, dx, dy, anchor in (
        ((44.793, 41.715), "第比利斯", AMBER, 9, -11, "lt"),
        ((41.637, 41.647), "巴统", CYAN, -8, -11, "rt"),
    ):
        x,y = regional_xy(*coords,CAUCASUS_BOX)
        point(draw,(x,y),color)
        text(draw,(x+dx,y+dy),name,size=16,anchor=anchor)
    return status(chart, "苏联对高加索专员辖区宣战", "辖区控制未变")


if __name__ == "__main__":
    directory = HERE / "detail-data"
    directory.mkdir(exist_ok=True)
    for kind, bounds in (("central", BOUNDS["central"]), ("batumi", BATUMI_BOX),
                         ("strait", STRAIT_BOX), ("harbors", HARBOR_BOX)):
        detailed_plate(bounds).save(directory / f"{kind}.png")
    build_caucasus_plate().save(directory / "caucasus.png")
