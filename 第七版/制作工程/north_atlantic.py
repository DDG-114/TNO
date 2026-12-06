"""Fixed-camera sea chart for Volga Echo. Coordinates of fleets are schematic.

The land and shaded relief are local Natural Earth products. This panel depicts
only the relative presence and public maritime notices in the fictional story.
"""
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
import json
from math import cos, radians
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import box, shape

from eastmap import COAST_INK

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "cartography-data"
FUSION = ROOT / "fonts" / "fusion-pixel-12px-proportional-zh_hans.otf"
MONO = "/System/Library/Fonts/Menlo.ttc"

# Logical canvas. Equirectangular projection true to scale at 54°N.
W, H = 420, 303
TOP, BASE = 26, 250
WEST, NORTH = -31.4, 58.80
XDEG = 12.05
YDEG = XDEG / cos(radians(54))

# Cartographic colours, with the issuer repeated in text and symbol shape.
SEA, INK = (16, 33, 41), (13, 26, 31)
TEAL, AMBER, IVORY = (140, 226, 213), (241, 174, 119), (226, 223, 181)
GRID, DIM, PAPER = (44, 66, 71), (135, 157, 157), (216, 232, 220)
PORTS = {"galway": (-9.046, 53.27), "clyde": (-4.72, 55.94)}
ROCKALL = (-13.68901, 57.59705)
# Fixed broad areas; icon positions are diagrammatic and never show tracks.
SEA_MARKS = {
    "carrier": (-15.2, 54.5), "destroyer": (-13.1, 55.7),
    "second": (-18.3, 55.75), "cruiser": (-15.25, 56.80),
    "air": (-16.5, 55.3),
    "escort": (-14.0, 54.13),
}


@dataclass(frozen=True)
class Notice:
    phase: str
    focus: str
    title: str
    subtitle: str


# Exact (date, zero-based dispatch) keys. Other dispatches on the same date
# retain their original detail view. The state is already current at progress 0.
CUES = {
    ("1977.02.12", 0): Notice("present", "carrier", "美加舰艇抵达爱尔兰以西", "企业号航母与安纳波利斯号驱逐舰进入公海。"),
    ("1977.02.12", 1): Notice("present", "notice", "OFN 发布商船通行照会", "OFN 照会柏林，要求保障中立商船通行。"),
    ("1977.02.14", 0): Notice("present", "galway", "戈尔韦开始加发渔讯", "港口每日公布本地渔船归港消息。"),
    ("1977.02.14", 1): Notice("present", "galway", "爱尔兰维持军舰访港许可制", "外国军舰靠港须由都柏林逐案批准。"),
    ("1977.02.20", 1): Notice("contact", "destroyer", "德国驱逐舰开始跟随美加编队", "德国海军提高戒备，双方在罗科尔海台附近接触。"),
    ("1977.02.23", 0): Notice("contact", "clyde", "英国拒绝 OFN 舰艇访问克莱德", "伦敦驳回此次军舰访港申请。"),
    ("1977.02.23", 1): Notice("contact", "clyde", "英国向船东转发海区通报", "船东接到德国海军的通报，民船照常进港。"),
    ("1977.03.04", 2): Notice("contact", "air", "美方证实企业号舰载机参加警戒", "E-2C 预警机与 F-14A 战斗机在编队上空活动。"),
    ("1977.06.12", 2): Notice("reinforced", "escort", "加利福尼亚号加入 OFN 编队", "美巡洋舰抵达海台，德国驱逐舰继续跟随。"),
    ("1977.06.17", 0): Notice("reinforced", "coruna", "拉科鲁尼亚接纳等候商船", "两家船公司暂停北上货班。"),
    ("1977.08.26", 1): Notice("peak", "second", "尼米兹号与德国巡洋舰抵达", "德巡洋舰增援驱逐舰，双方升至最高常规戒备。"),
    ("1977.08.27", 0): Notice("peak", "query", "两艘赴英货轮误点", "伦敦向都柏林查询，扣船传闻待核。"),
    ("1977.08.27", 1): Notice("peak", "galway", "戈尔韦核实两艘货轮均在港", "两艘货轮应船东要求留港，船员平安。"),
    ("1977.08.28", 2): Notice("receding", "destroyer", "德国巡洋舰驶离接触海区", "德国驱逐舰留下观察，OFN 维持警戒。"),
    ("1977.09.05", 1): Notice("separate", "carrier", "双方舰艇终止相互跟随", "OFN 继续临时巡航。"),
    ("1977.09.09", 0): Notice("separate", "galway", "戈尔韦恢复例行通报", "爱尔兰海务通报恢复平时频次。"),
    ("1977.09.09", 1): Notice("separate", "coruna", "拉科鲁尼亚恢复北上货班", "两家船公司恢复六月暂停的班期。"),
    ("1977.10.06", 0): Notice("ended", "end", "OFN 结束临时巡航", "罗科尔海台对峙结束。"),
    ("1977.10.06", 1): Notice("ended", "trade", "四国恢复部分对德民船保险", "美、加、澳、新恢复部分对德民用船运承保。"),
}


def _project(lon, lat):
    return (lon - WEST) * XDEG, TOP + (NORTH - lat) * YDEG


@lru_cache(maxsize=1)
def _geo():
    data = json.loads((DATA / "land10.json").read_text())
    return tuple(shape(feature["geometry"]) for feature in data["features"])


@lru_cache(maxsize=2)
def _land_rings(detail=False):
    if detail:
        window = box(-11.4, 42.0, -4.8, 44.6)
        project = lambda x,y: (12+(x+11.4)*21.2, 190+(44.35-y)*29.3)
    else:
        window = box(WEST - 1, NORTH - (BASE - TOP) / YDEG - 1,
                     WEST + W / XDEG + 1, NORTH + 1)
        project = _project
    rings = []
    for region in _geo():
        clipped = region.intersection(window)
        for poly in getattr(clipped, "geoms", (clipped,)):
            if poly.geom_type == "Polygon" and not poly.is_empty:
                exterior = [project(x, y) for x, y in poly.exterior.coords]
                holes = [[project(x, y) for x, y in ring.coords] for ring in poly.interiors]
                rings.append((exterior, holes))
    return rings


def crop_relief(bounds, size):
    """Read a shaded-relief tile for geographic bounds in west/south/east/north order."""
    west, south, east, north = bounds
    with ZipFile(DATA / "relief.zip") as bundle:
        raster = Image.open(BytesIO(bundle.read("GRAY_50M_SR_W.tif")))
        cols, rows = raster.size
        corners = ((west + 180) * cols / 360, (90 - north) * rows / 180,
                   (east + 180) * cols / 360, (90 - south) * rows / 180)
        return raster.transform(size, Image.Transform.EXTENT, corners,
                                resample=Image.Resampling.BILINEAR)


@lru_cache(maxsize=1)
def _relief():
    bounds = WEST, NORTH - (BASE - TOP) / YDEG, WEST + W / XDEG, NORTH
    return crop_relief(bounds, (1000, 535))


@lru_cache(maxsize=100)
def _font(pixel_size, mono=False):
    return ImageFont.truetype(MONO if mono else str(FUSION), pixel_size)


class Pen:
    def __init__(self, im, scale):
        self.im = im
        self.draw = ImageDraw.Draw(im)
        self.scale = scale

    def point(self, p):
        return tuple(round(v * self.scale) for v in p)

    def line(self, points, color, width=1):
        self.draw.line([self.point(p) for p in points], fill=color,
                       width=max(1, round(width * self.scale)), joint="curve")

    def box(self, coords, color):
        self.draw.rectangle(self.point(coords), fill=color)

    def circle(self, p, radius, color, fill=False, width=1):
        x, y = p
        self.draw.ellipse(self.point((x-radius, y-radius, x+radius, y+radius)),
                          fill=color if fill else None, outline=color,
                          width=max(1, round(width * self.scale)))

    def polygon(self, pts, color):
        self.draw.polygon([self.point(p) for p in pts], fill=color)

    def label(self, p, words, color, size=12, anchor="la", halo=0, mono=False):
        f = _font(max(1, round(self.scale * size)), mono)
        self.draw.text(self.point(p), words, font=f, fill=color, anchor=anchor,
                       stroke_width=round(halo * self.scale), stroke_fill=SEA)


@lru_cache(maxsize=4)
def chart_geography(scale):
    sw, sh = round(W * scale), round(H * scale)
    image = Image.new("RGB", (sw, sh), SEA)
    pen = Pen(image, scale)
    mask = Image.new("L", image.size, 0)
    mp = Pen(mask, scale)
    for outer, holes in _land_rings():
        mp.polygon(outer, 255)
        for hole in holes:
            mp.polygon(hole, 0)
    top, bottom = round(TOP * scale), round(BASE * scale)
    relief = np.asarray(_relief().resize((sw, bottom-top), Image.Resampling.BILINEAR))
    shade = (relief.astype(float) - 190) * 0.24
    terrain = np.clip(shade[..., None] + np.array([57, 77, 74]), 0, 255).astype("uint8")
    image.paste(Image.fromarray(terrain), (0, top), mask.crop((0, top, sw, bottom)))
    for lon in (-30, -25, -20, -15, -10, -5, 0):
        x, _ = _project(lon, NORTH)
        pen.line([(x, TOP), (x, BASE)], GRID, .50)
    for lat in (48, 50, 52, 54, 56, 58):
        _, y = _project(WEST, lat)
        pen.line([(0, y), (W, y)], GRID, .50)
    for outer, holes in _land_rings():
        pen.line(outer, COAST_INK, .75)
        for ring in holes:
            pen.line(ring, COAST_INK, .5)
    return image


def draw_geographic_labels(pen):
    for lon in (-25, -15, -5):
        x, _ = _project(lon, NORTH)
        pen.label((x+2, TOP+3), f"{abs(lon)}°W", DIM, 7.5, mono=True)
    for lat in (50, 54, 58):
        _, y = _project(WEST, lat)
        pen.label((4, y-9), f"{lat}°N", DIM, 7.5, mono=True)
    # Landmass names and the position of the exposed rock.
    pen.label((290, 145), "爱尔兰岛", (180, 196, 184), 12, anchor="mm", halo=.9)
    pen.label((360, 144), "大不列颠岛", (164, 181, 170), 12, anchor="mm", halo=.9)
    pen.label((358, 237), "布列塔尼", DIM, 11, anchor="mm", halo=.8)
    rock = _project(*ROCKALL)
    pen.circle(rock, 1.25, DIM, True)
    pen.line([(rock[0]-2, rock[1]-1), (rock[0]-9, rock[1]-5),
              (rock[0]-18, rock[1]-5)], DIM, .7)
    pen.label((rock[0]-21, rock[1]-5), "罗科尔礁", (163, 186, 182), 12,
              anchor="rm", halo=.8)


@lru_cache(maxsize=4)
def _plate(scale):
    image = chart_geography(scale).copy()
    pen = Pen(image, scale)
    draw_geographic_labels(pen)
    pen.box((0, 0, W, TOP-1), INK)
    pen.line([(0, TOP-1), (W, TOP-1)], (82, 121, 120), .85)
    pen.label((11, 13), "东北大西洋", TEAL, 18, anchor="lm")
    pen.label((W-12, 13), "欧洲近海", DIM, 12, anchor="rm")
    pen.box((0, BASE, W, H), INK)
    pen.line([(0, BASE), (W, BASE)], (83, 125, 123), .8)
    return image


def _fleet(pen, point, role, color, dim=False):
    x, y = point
    # The German destroyer has a single dot. The larger cruiser has two bars.
    if role == "destroyer":
        outline = [(0,-6.0),(4.4,1.1),(2.5,5),(-2.5,5),(-4.4,1.1)]
    elif role == "cruiser":
        outline = [(0,-7.0),(5.6,-1.6),(4.3,5.5),(-4.3,5.5),(-5.6,-1.6)]
    else:
        outline = [(1.8,-6.2),(4.7,-4.4),(2.0,5.6),(-2.4,6),(-4.0,3.5),(-.6,-5.2)]
    polygon = [(x+dx, y+dy) for dx,dy in outline]
    pen.polygon(polygon, SEA)
    pen.line([*polygon,polygon[0]], color, 1.45 if not dim else 1)
    if role == "carrier":
        pen.line([(x-1,y+2.6),(x+1.4,y-2.6)], color, 1)
    elif role == "destroyer":
        pen.circle((x,y+1.5), .9, color, True)
    elif role == "cruiser":
        for dy in (-.8,2.0):
            pen.line([(x-2.3,y+dy),(x+2.3,y+dy)],color,1)


def _leader(pen, point, offset, label, color):
    x,y = point
    dx,dy = offset
    side = 1 if dx > 0 else -1
    pen.line([(x+side*5,y),(x+side*11, y+dy),(x+dx, y+dy)], color,.8)
    pen.label((x+dx+side*3, y+dy), label, color, 12,
              anchor="lm" if side==1 else "rm", halo=1.05)


def _port(pen, site, active, tag=None):
    p = _project(*PORTS[site])
    if active:
        pen.circle(p, 4.6, IVORY, width=1.2)
    pen.circle(p, 1.65, IVORY if active else DIM, True)
    if active:
        if site == "galway":
            _leader(pen, p, (-16,22), tag or "戈尔韦", IVORY)
        else:
            _leader(pen, p, (14,-11), "克莱德湾", IVORY)


def _galicia_inset(pen):
    # A second native chart locates the off-frame port without moving the camera.
    left, top, right, bottom = 10, 174, 144, 244
    patch = Image.new("RGB", pen.im.size, (18, 38, 45))
    gp = Pen(patch, pen.scale)
    for outer, holes in _land_rings(True):
        gp.polygon(outer, (54, 73, 69))
        gp.line(outer, COAST_INK, .75)
        for ring in holes:
            gp.polygon(ring, SEA)
    port = (12+(-8.40+11.4)*21.2, 190+(44.35-43.36)*29.3)
    gp.circle(port, 4.0, IVORY, width=1.1)
    gp.circle(port, 1.25, IVORY, True)
    gp.line([(port[0]+3,port[1]),(port[0]+9,port[1]+6)],IVORY,.8)
    gp.label((port[0]+8,port[1]+12),"拉科鲁尼亚",IVORY,11,anchor="mm",halo=1)
    gp.box((left, top, right, 187), INK)
    gp.label((left+5,181),"向南 / 加利西亚",DIM,11,anchor="lm")
    area=pen.point((left,top,right,bottom))
    pen.im.paste(patch.crop(area),area)
    pen.line([(left,top),(right,top),(right,bottom),(left,bottom),(left,top)],
             (94,129,127),.8)
    return port


def _query(pen):
    # There is no ship-position report yet. Locate the issuers of the enquiry.
    dublin = _project(-6.26,53.35)
    london = _project(-.127,51.51)
    for point, offset, name in ((dublin,(-12,23),"都柏林"),(london,(-12,13),"伦敦")):
        pen.circle(point,3.7,IVORY,width=1)
        pen.circle(point,1.35,IVORY,True)
        _leader(pen,point,offset,name,IVORY)
    return dublin


def _scene(pen, notice):
    phase, focus = notice.phase, notice.focus
    pts = {name: _project(*coords) for name, coords in SEA_MARKS.items()}
    for site in PORTS:
        tag = "戈尔韦 · 两船在港" if notice.title == "戈尔韦核实两艘货轮均在港" else None
        _port(pen,site,site == focus,tag)
    if phase != "ended":
        _fleet(pen, pts["carrier"], "carrier", TEAL)
        _leader(pen, pts["carrier"], (-17,9), "美加编队", TEAL)
    if phase in {"peak","receding","separate"}:
        _fleet(pen,pts["second"],"carrier",TEAL)
        _leader(pen,pts["second"],(-17,-6),"尼米兹号",TEAL)
    if phase in {"contact","reinforced","peak","receding"}:
        _fleet(pen,pts["destroyer"],"destroyer",AMBER)
        _leader(pen,pts["destroyer"],(15,-4),"德驱逐舰",AMBER)
    if phase == "peak":
        _fleet(pen,pts["cruiser"],"cruiser",AMBER)
        _leader(pen,pts["cruiser"],(15,-1),"德巡洋舰",AMBER)
    if phase in {"reinforced","peak","receding","separate"}:
        _fleet(pen,pts["escort"],"escort",TEAL,True)
        if focus == "escort":
            _leader(pen,pts["escort"],(-16,23),"加利福尼亚号",TEAL)
    if focus == "air":
        x,y=pts["air"]
        pen.line([(x-4,y+2),(x,y),(x+4,y+2),(x,y),(x,y-4)],TEAL,1.2)
        _leader(pen,(x,y),(-17,-8),"E-2C / F-14A",TEAL)
    if focus == "query":
        return _query(pen),IVORY
    if focus == "coruna":
        return _galicia_inset(pen),IVORY
    if focus in PORTS:
        return _project(*PORTS[focus]),IVORY
    if focus in {"trade","end","notice"}:
        return None,IVORY if focus in {"notice","trade"} else TEAL
    return pts[focus], AMBER if focus == "destroyer" else TEAL


@lru_cache(maxsize=5)
def _frame(key, size, flash):
    notice = CUES[key]
    width,height = size
    # Resample a freshly drawn 1.5–2x plate; large previews receive native outlines
    # and rerasterised type rather than a resized 420-pixel panel.
    display_scale=min(width/W,height/H)
    scale=max(2.,display_scale*1.5)
    im = _plate(scale).copy()
    pen=Pen(im,scale)
    focal,color=_scene(pen,notice)
    if focal and flash < 6:
        radius = 7.5 + flash * .92
        blend=.42*(1-flash/7)
        pulse=tuple(round(a+(b-a)*blend) for a,b in zip(SEA,color))
        pen.circle(focal,radius,pulse,width=.8)
    pen.box((10,260,12.5,292),color)
    pen.label((19,268),notice.title,PAPER,17,anchor="lm")
    pen.label((19,289),notice.subtitle,DIM,12,anchor="lm")
    intended = (max(1,round(W*display_scale)),max(1,round(H*display_scale)))
    im=im.resize(intended,Image.Resampling.LANCZOS)
    if intended == size:
        return im
    padded=Image.new("RGB",size,INK)
    padded.paste(im,((width-intended[0])//2,(height-intended[1])//2))
    return padded


def render(day, report, progress=1.0, size=(420,303)):
    """Render the supported dispatch. Date format YYYY.MM.DD, report is zero-based."""
    key=(day,report)
    if key not in CUES:
        raise KeyError(f"No northeast Atlantic chart for {key!r}")
    flash=min(6,max(0,int(progress*16)))
    return _frame(key, tuple(size), flash)
