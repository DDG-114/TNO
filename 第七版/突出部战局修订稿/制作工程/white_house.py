"""白宫电讯、总统肖像和美国海军装备档案。"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


WIDTH, HEIGHT = 420, 303
ASSETS = Path(__file__).with_name("assets")
FONT = (Path(__file__).resolve().parents[2] / "制作工程" / "fonts"
        / "fusion-pixel-12px-proportional-zh_hans.otf")
MONO = "/System/Library/Fonts/Menlo.ttc"
BACKGROUND = (13, 26, 31)
ILLUSTRATION = (16, 33, 41)
LINE = (66, 106, 106)
GRID = (35, 59, 64)
INK = (216, 232, 220)
MUTED = (148, 170, 171)
TEAL = (140, 226, 213)
AMBER = (241, 174, 119)


@dataclass(frozen=True)
class Notice:
    heading: str
    subject: str
    detail: str
    footer: str
    artwork: str


CUES = {
    ("1977.03.04", 1): Notice(
        "亨利·M·杰克逊",
        "敦促日耳曼尼亚勿先用核",
        "若德国率先用核，美国将介入危机",
        "白宫公开声明",
        "president",
    ),
    ("1977.06.12", 1): Notice(
        "国务院照会",
        "经斯德哥尔摩转递日耳曼尼亚",
        "要求撤回核威胁并恢复紧急联络",
        "瑞典担任外交联络方",
        "dispatch",
    ),
    ("1977.08.28", 0): Notice(
        "本杰明·富兰克林号",
        "瑞典转达美方条件",
        "",
        "日耳曼尼亚撤回通牒并解除核戒备后，美方结束额外巡航",
        "submarine",
    ),
    ("1977.09.05", 0): Notice(
        "白宫停火声明",
        "美国结束额外潜艇巡航",
        "东线停火生效，德国解除本轮核戒备",
        "斯德哥尔摩向各方通报停火",
        "dispatch",
    ),
}


@lru_cache(maxsize=16)
def _face(px, scale, monospace=False):
    return ImageFont.truetype(MONO if monospace else str(FONT), round(px * scale))


def _portrait(size):
    with Image.open(ASSETS / "jackson_portrait_statement.png") as source:
        return ImageOps.fit(source.convert("RGB"), size, Image.Resampling.LANCZOS)


@lru_cache(maxsize=8)
def _card(day, report, dimensions):
    cue = CUES[day, report]
    width, height = dimensions
    scale = max(2, width / WIDTH, height / HEIGHT)
    base = Image.new("RGB", (round(WIDTH * scale), round(HEIGHT * scale)), BACKGROUND)
    draw = ImageDraw.Draw(base)
    accent = AMBER if cue.artwork == "submarine" else TEAL

    def point(x, y):
        return round(x * scale), round(y * scale)

    def label(x, y, value, px, color, anchor="lm", monospace=False):
        draw.text(point(x, y), value, anchor=anchor, fill=color,
                  font=_face(px, scale, monospace))

    def line(vertices, color, stroke=1):
        draw.line([point(x, y) for x, y in vertices], fill=color,
                  width=max(1, round(stroke * scale)))

    def rectangle(bounds, fill=None, outline=None):
        left, top, right, bottom = bounds
        draw.rectangle((*point(left, top), *point(right, bottom)), fill=fill, outline=outline)

    heading = "美国海军 · 装备档案" if cue.artwork == "submarine" else "华盛顿 · 白宫电讯"
    label(14, 16, heading, 17, TEAL)
    label(406, 16, day, 11, MUTED, "rm", monospace=True)
    line(((0, 32), (WIDTH, 32)), LINE)

    if cue.artwork == "president":
        # 保留肖像的手工着色效果，点阵样式用于头像外的电讯文字。
        portrait_left, portrait_top = point(19, 53)
        portrait_right, portrait_bottom = point(155, 237)
        face = _portrait((portrait_right - portrait_left, portrait_bottom - portrait_top))
        base.paste(face, (portrait_left, portrait_top))
        rectangle((19, 53, 155, 237), outline=LINE)
        for x in (19, 155):
            for y in (53, 237):
                line(((x, y), (x + (10 if x == 19 else -10), y)), TEAL, 1.3)
        label(173, 63, "美国总统", 15, TEAL)
        label(173, 101, cue.heading, 25, INK)
        label(173, 132, "HENRY M. JACKSON", 12, MUTED, monospace=True)
        line(((173, 148), (401, 148)), LINE)
        label(173, 173, cue.subject, 17, INK)
        label(173, 205, cue.detail, 14, MUTED)
    elif cue.artwork == "submarine":
        label(18, 57, cue.heading, 24, INK)
        label(401, 57, "SSBN-640", 14, TEAL, "rm", monospace=True)
        frame_ink = (67, 131, 130)
        trace = (205, 229, 220)
        detail = (112, 174, 168)
        lower = (183, 103, 98)
        rectangle((18, 79, 401, 189), fill=(11, 24, 30), outline=frame_ink)
        for y in range(83, 189, 4):
            line(((20, y), (399, y)), (16, 31, 37), .5)

        # 艏尖、艉轴和整条水线共用水平基准，图中仅表现艇体外观。
        waterline_y = 151
        stern = (41, waterline_y)
        bow = (379, waterline_y)
        upper = [stern,(54,148),(71,144),(94,140),(119,137),(148,137),
                 (161,136),(174,132),(189,130),(332,130),(349,132),
                 (363,136),(373,142),(378,147),bow]
        keel = [bow,(377,156),(373,160),(365,163),(351,166),(333,167),
                (129,167),(107,166),(87,163),(66,158),(50,154),stern]
        line(((29,waterline_y), (391,waterline_y)), detail, .85)
        line(upper, trace, 1.15)
        line(keel, lower, 1.15)
        line(((40,146),(40,156)), trace, .7)
        line(((49,149),(49,126),(59,126),(69,145)), trace, .9)
        line(((49,154),(49,174),(57,174),(66,158)), lower, .85)
        line(((259,130),(261,113),(265,109),(287,109),(293,112),(294,130)),
             trace, 1.05)
        line(((269,109),(269,99),(271,99)), trace, .8)
        line(((281,109),(281,94)), detail, .85)
        line(((287,109),(287,100)), detail, .7)
        line(((265,116),(286,116),(291,119),(285,122),(265,122)), detail, .7)
        line(((177,137),(333,137),(357,139)), detail, .7)
        line(((81,148),(99,143),(140,142),(161,142)), detail, .6)
        line(((84,158),(115,162),(331,162),(350,160)), frame_ink, .65)
        for x in (119, 166, 223, 306, 346):
            line(((x,153), (x,158)), frame_ink, .5)

        line(((184, 213), (230, 213)), frame_ink)
        rectangle((18, 200, 184, 226), outline=frame_ink)
        rectangle((230, 200, 401, 226), outline=AMBER)
        label(101, 213, "战略导弹核潜艇", 17, TEAL, "mm")
        label(315, 213, "额外巡航获批", 17, AMBER, "mm")
        label(19, 246, cue.subject, 14, INK)
    else:
        label(19, 64, cue.heading, 26, INK)
        rectangle((19, 87, 401, 184), fill=ILLUSTRATION, outline=GRID)
        for y in range(100, 182, 12):
            line(((20, y), (400, y)), GRID, 0.5)
        for x in (125, 275):
            corners = [(x, 103), (x + 31, 103), (x + 42, 114), (x + 42, 157), (x, 157)]
            line(corners + corners[:1], TEAL, 1.3)
            for y in range(124, 149, 8):
                line(((x + 8, y), (x + 34, y)), LINE)
        line(((177, 132), (266, 132)), TEAL)
        line(((260, 127), (266, 132), (260, 137)), TEAL)
        label(19, 207, cue.subject, 22, accent)
        label(19, 238, cue.detail, 16, INK)

    line(((0, 262), (WIDTH, 262)), LINE)
    label(19, 282, cue.footer, 14, MUTED)

    ratio = min(width / WIDTH, height / HEIGHT)
    image = base.resize((round(WIDTH * ratio), round(HEIGHT * ratio)), Image.Resampling.LANCZOS)
    if image.size == dimensions:
        return image
    frame = Image.new("RGB", dimensions, BACKGROUND)
    frame.paste(image, ((width - image.width) // 2, (height - image.height) // 2))
    return frame


def render(day, report, progress=1.0, size=(WIDTH, HEIGHT)):
    """绘制指定白宫电讯。report 为从零开始的电讯序号。"""
    return _card(day, report, tuple(size))
