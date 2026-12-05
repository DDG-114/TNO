"""基辅固定镜头。城市两岸以母图河线为参照，收复后接着表现西郊移交。"""
from functools import lru_cache, wraps

import cv2
import numpy as np
from PIL import Image, ImageDraw

import eastmap as geo
import film6 as film

EAST_BANK = film.REPORT_TIMES['1977.03.18'][0]
CITY = film.REPORT_TIMES['1977.03.28'][0]
END = film.REPORT_TIMES['1977.04.05'][0]


@lru_cache(maxsize=1)
def river_profile():
    """取母图上流经基辅的第聂伯河河段及库区中心线。"""
    segments = []
    for feature in geo.features(geo.GEODATA / 'rivers10.json'):
        if feature['properties'].get('name_en') != 'Dnieper':
            continue
        for line in geo.geometry_parts(feature['geometry'], 'LineString'):
            lon, lat = np.array(line).T
            nearby = (lon > 29.6) & (lon < 32.25) & (lat > 49.63) & (lat < 51.75)
            if nearby.any():
                segments.append(np.column_stack((lat[nearby], lon[nearby])))
    points = np.unique(np.concatenate(segments), axis=0)
    return points[:, 0], points[:, 1]


@lru_cache(maxsize=2)
def sequence(atlas):
    previous = atlas.control('1977.03.18', peripheries=False)
    following = atlas.control('1977.03.28', peripheries=False)
    difference = (previous != following) & (following == geo.MIL) & atlas._battle_domains()['kyiv_west']
    yy, xx = np.nonzero(difference)

    # 旧版狭长灰带来自原来专为“守至电讯”留下的最短连通线。这里改用
    # 整个河弯的前后两幅轮廓；沿河相邻的地段仍各自保有不同的变化时间。
    lat, lon = atlas.lat[yy, xx], atlas.lon[yy, xx]
    lat_river, lon_river = river_profile()
    city_x, city_y = (round(n) for n in atlas.project(*geo.CITIES['kyiv'][1:3]))
    city_lat, city_lon = atlas.lat[city_y, city_x], atlas.lon[city_y, city_x]
    city_offset = city_lon - np.interp(city_lat, lat_river, lon_river)
    offset = np.interp(lat,
        [49.65,49.95,50.17,50.30,city_lat,50.54,50.66,50.85,51.05,51.34,51.66],
        [-.13,-.22,-.16,-.09,city_offset,-.10,.04,.09,.055,-.09,-.12])
    west_edge = np.interp(lat, lat_river, lon_river) + offset
    # 换成母图像素，以便同旧战线、下一幅战线的距离直接比较。
    east_of_edge = (lon - west_edge) * np.cos(np.deg2rad(lat)) * 111320 / atlas.metres
    allied = tuple(geo.WAR_IDS)
    depth = cv2.distanceTransform(np.uint8(~np.isin(previous, allied)), cv2.DIST_L2, 5)[yy, xx]
    remaining = cv2.distanceTransform(np.uint8(np.isin(following, allied)), cv2.DIST_L2, 5)[yy, xx]
    early = east_of_edge >= 0
    times = np.empty(yy.size, np.float32)
    times[early] = depth[early] / np.maximum(.01, depth[early] + east_of_edge[early])
    late = -east_of_edge[~early]
    times[~early] = 1 + late / np.maximum(.01, late + remaining[~early])
    times[(yy == city_y) & (xx == city_x)] = 1
    return yy, xx, times, previous[yy, xx], following[yy, xx]


def install():
    if getattr(film.screen_control, '_uses_kyiv_banks', False):
        return
    original = film.screen_control

    @wraps(original)
    def with_kyiv(beat, frame):
        owner = original(beat, frame)
        if not EAST_BANK <= frame < END:
            return owner
        y, x, moments, before, after = sequence(film.atlas())
        if frame <= CITY:
            passage = (frame - EAST_BANK) / (CITY - EAST_BANK)
        else:
            passage = 1 + (frame - CITY) / (END - CITY)
        owner = owner.copy()
        owner[y,x] = np.where(moments <= passage, after, before)
        return owner

    with_kyiv._uses_kyiv_banks = True
    film.screen_control = with_kyiv

    # 城区易手后原剪辑留在此镜头 13 秒。注册这段地图运动，使主图与局部
    # 图都继续逐帧绘制。该段照用 3 月 28 日政治状态，到 4 月 5 日换报。
    move = film.Motion('1977.03.28', '1977.03.28', CITY, END)
    central = tuple(sorted((*film.MOTION_TRACKS[0], move), key=lambda item: item.start))
    film.MOTION_TRACKS = (central, *film.MOTION_TRACKS[1:])
    film.TRACK_STARTS = (tuple(item.start for item in central), *film.TRACK_STARTS[1:])


@lru_cache(maxsize=1)
def map_labels():
    import battle_screen
    atlas = film.atlas()
    x, y, width, height = battle_screen.window('kyiv')

    def project(lon, lat):
        px, py = atlas.project(lon, lat)
        return (round((px - x + .5) * film.VIEW_SIZE[0] / width - .5),
                round((py - y + .5) * film.VIEW_SIZE[1] / height - .5))

    rlat, rlon = river_profile()
    return project(*geo.CITIES['kyiv'][1:3]), project(float(np.interp(50.20, rlat, rlon)),50.20)


@lru_cache(maxsize=1)
def city_ring():
    # 在城名一侧留缺口，缩放后的细线仍能透出地图颜色。
    mask = Image.new('L', (80,80))
    draw = ImageDraw.Draw(mask)
    draw.arc((10,10,70,70), 62, 345, fill=255, width=5)
    return mask.resize((32,32), Image.Resampling.LANCZOS)


def annotate(plate, src):
    (cx,cy), (rx,ry) = map_labels()
    result = plate.copy()
    draw = ImageDraw.Draw(result)
    face = film.font(film.FONT,14)
    draw.text((rx+7,ry+5), '第聂伯河', font=face, anchor='lt',
              fill=(136,192,204), stroke_width=1, stroke_fill=film.BG)
    for position, label, anchor in (((cx-8,cy-17),'西岸城区','rb'),
                                    ((cx+27,cy-17),'东岸','lb')):
        draw.text(position,label,font=face,anchor=anchor,fill=(175,197,187),
                  stroke_width=1,stroke_fill=(30,42,43))
    # 以源帧计时，光环仅在城市易手电讯的最初约两秒半出现。
    elapsed = (src-CITY)/film.FPS
    if 0 <= elapsed < 3.15:
        strength = min(1., .32+elapsed/.45) * min(1., (3.15-elapsed)/1.55)
        glow = city_ring().point(lambda value: round(value*.90*strength))
        result.paste((244,204,145),(cx-16,cy-16,cx+16,cy+16),glow)
    return result
