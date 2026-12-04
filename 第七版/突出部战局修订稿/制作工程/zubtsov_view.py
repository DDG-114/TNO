"""固定视角的祖布佐夫局部图，以原版影片帧号读取战线和通道。"""
from bisect import bisect_right
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

import battle_screen
import eastmap
import film6


WIDTH, HEIGHT = film6.VIEW_SIZE
CHART_HEIGHT = 266
# Coordinates are on the 1436 × 968 master political atlas.
LEFT, TOP, RIGHT, BOTTOM = 777, 252, 874, 313
BOX = np.s_[TOP:BOTTOM, LEFT:RIGHT]
SCALE_X, SCALE_Y = WIDTH / (RIGHT - LEFT), CHART_HEIGHT / (BOTTOM - TOP)
INK = (15, 29, 32)
LABEL = (225, 231, 216)
PALE = (148, 187, 178)
ROAD = ((34.59, 56.17), (34.81, 56.21), (35.12, 56.30))


def point(x, y):
    return (round((x - LEFT + 0.5) * SCALE_X - 0.5),
            round((y - TOP + 0.5) * SCALE_Y - 0.5))


def dated(day):
    return film6.REPORT_TIMES[day][0]


QUARTER_STATUS = (
    # The two unnamed local districts are reported in the original dispatches.
    # Their administration is displayed under the chart; only the dated
    # geographic cities and the mapped road are pinned to exact coordinates.
    (0, False, False),
    (dated('1975.12.22'), True, True),
    (dated('1976.06.02'), True, False),
    (dated('1976.06.10'), False, False),
    (dated('1976.08.16'), True, False),
    (dated('1976.08.25'), True, True),
)
QUARTER_TIMES = tuple(row[0] for row in QUARTER_STATUS)
CITY_TAKEN = dated('1975.12.22')
ROAD_CLOSED = dated('1976.06.17')
ROAD_REOPENED = dated('1976.09.04')


@lru_cache(maxsize=1)
def geography():
    atlas = film6.atlas()
    shape = (WIDTH, CHART_HEIGHT)
    terrain = cv2.resize(atlas.shade[BOX].astype('float32'), shape,
                         interpolation=cv2.INTER_CUBIC)
    sea = cv2.resize(atlas.land[BOX], shape, interpolation=cv2.INTER_CUBIC) < 115
    rivers = np.zeros((CHART_HEIGHT, WIDTH), np.uint8)
    for feature in eastmap.features(eastmap.GEODATA / 'rivers10.json'):
        for line in eastmap.geometry_parts(feature['geometry'], 'LineString'):
            loc = np.asarray(line)
            # Keep the detailed river path at the local chart's native scale.
            if (loc[:, 0].max() < 32 or loc[:, 0].min() > 41
                    or loc[:, 1].max() < 54 or loc[:, 1].min() > 59):
                continue
            x, y = atlas.project(loc[:, 0], loc[:, 1])
            if x.max() < LEFT or x.min() > RIGHT or y.max() < TOP or y.min() > BOTTOM:
                continue
            vertices = np.column_stack(((x-LEFT+0.5)*SCALE_X-0.5,
                                        (y-TOP+0.5)*SCALE_Y-0.5))
            coords = np.rint(vertices*16).astype(np.int32)
            cv2.polylines(rivers, [coords], False, 200, 1, cv2.LINE_AA, 4)
    coords = tuple(point(*atlas.project(*ll)) for ll in ROAD)
    labels = []
    for key, dx, dy, align in (('zubtsov', -24, 12, 'lt'),
                               ('rzhev', -27, -7, 'lb'),
                               ('kalinin', 6, -4, 'lb')):
        name, lon, lat, *_ = eastmap.CITIES[key]
        x, y = point(*atlas.project(lon, lat))
        labels.append((key, name, x, y, dx, dy, align))
    return terrain, sea, rivers, coords, labels


@lru_cache(maxsize=6)
def front_field(frame):
    owner = battle_screen.ownership(frame)[BOX]
    held = np.uint8(np.isin(owner, tuple(eastmap.WAR_IDS)))
    inside = cv2.distanceTransform(held, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - held, cv2.DIST_L2, 5)
    field = np.clip(inside-outside, -8, 8)
    return cv2.resize(field, (WIDTH, CHART_HEIGHT), interpolation=cv2.INTER_CUBIC)


@lru_cache(maxsize=24)
def lettering(east, south, road_state, city_held):
    _, _, _, route, labels = geography()
    overlay = Image.new('RGBA', (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(overlay)
    # The underlying atlas includes the surviving strip of road. This fine
    # dashed centerline remains visible under either military color.
    for a, b in zip(route, route[1:]):
        ax, ay = a
        bx, by = b
        length = np.hypot(bx-ax, by-ay)
        for start in range(0, round(length), 7):
            end = min(start+3, length)
            line = [(round(ax+(bx-ax)*v/length), round(ay+(by-ay)*v/length))
                    for v in (start, end)]
            draw.line(line, fill=(241, 224, 177, 220), width=1)
    if road_state == '切断':
        # This point is the last gap on the centerline on August 25.
        ax, ay = route[0]
        bx, by = route[1]
        x, y = round(ax+(bx-ax)*.72), round(ay+(by-ay)*.72)
        draw.ellipse((x-5,y-5,x+5,y+5), fill=(34,35,34,245))
        draw.line((x-3,y-3,x+3,y+3), fill=(243,188,121), width=2)
        draw.line((x-3,y+3,x+3,y-3), fill=(243,188,121), width=2)
    face = film6.font(film6.FONT, 16)
    for key, label, x, y, dx, dy, anchor in labels:
        color = (255,204,166) if key == 'zubtsov' and city_held else LABEL
        if key == 'zubtsov':
            draw.ellipse((x-5,y-5,x+5,y+5),outline=color,width=1)
        draw.ellipse((x-2,y-2,x+2,y+2),fill=color,outline=INK)
        draw.text((x+dx,y+dy),label,anchor=anchor,font=face,fill=LABEL,
                  stroke_width=1,stroke_fill=INK)
    draw.rectangle((0,CHART_HEIGHT,WIDTH,HEIGHT),fill=(12,26,30,255))
    draw.line((0,CHART_HEIGHT,WIDTH,CHART_HEIGHT),fill=(61,94,94))
    mid = (CHART_HEIGHT+HEIGHT)//2
    for x, name, soviet in ((12, '东乡', east), (122, '南乡', south)):
        status = '苏控' if soviet else '德控'
        color = (235,166,146) if soviet else (188,202,203)
        draw.text((x,mid), name, anchor='lm', font=face, fill=PALE)
        draw.text((x+40,mid), status, anchor='lm', font=face, fill=color)
    draw.line((224,mid-7,224,mid+7),fill=(54,86,88))
    draw.text((242,mid),'城东公路',font=face,anchor='lm',fill=PALE)
    color = (243,188,121) if road_state=='切断' else LABEL
    draw.text((320,mid),road_state,font=face,anchor='lm',fill=color)
    return overlay


def render(source_frame: int) -> Image.Image:
    """Draw the same geographic window throughout the recut's enclave sequence."""
    # Partition at every committed dispatch. This permits smooth interpolation
    # inside a dispatch without bleeding the next outcome into its last frame.
    cut = bisect_right(film6.MOTION_CUTS, source_frame) - 1
    start, stop = film6.MOTION_CUTS[cut:cut+2]
    left = start + (source_frame-start)//8*8
    right = min(left+8, stop-1)
    field = front_field(left)
    if source_frame > left and right > left:
        w = (source_frame-left)/(right-left)
        field = cv2.addWeighted(field, 1-w, front_field(right), w, 0)
    terrain, sea, river, _, _ = geography()
    soviet = eastmap.PALETTE[eastmap.MIL].astype('float32')
    german = eastmap.PALETTE[eastmap.MOS].astype('float32')
    mix = np.clip(.5+field*2.8, 0, 1)[:, :, None]
    pixels = german + mix*(soviet-german) + terrain[:, :, None]
    pixels[sea] = (14,31,38)
    river_alpha = (river.astype('float32')*(eastmap.RIVER_OPACITY/255))[:, :, None]
    pixels += river_alpha*(np.array(eastmap.RIVER_INK,np.float32)-pixels)
    stroke = np.clip(1.42 - np.abs(field)*2.25, 0, 1)[:, :, None]
    pixels += stroke*(np.array((230,154,117),np.float32)-pixels)
    chart = Image.new('RGB', (WIDTH, HEIGHT))
    chart.paste(Image.fromarray(np.clip(pixels,0,255).astype(np.uint8)), (0,0))
    _, east, south = QUARTER_STATUS[bisect_right(QUARTER_TIMES, source_frame)-1]
    city_held = source_frame >= CITY_TAKEN
    if not city_held:
        road_state = '德方控制'
    elif ROAD_CLOSED <= source_frame < ROAD_REOPENED:
        road_state = '切断'
    else:
        road_state = '通行'
    overlay = lettering(east, south, road_state, city_held)
    chart.paste(overlay,mask=overlay.getchannel('A'))
    return chart
