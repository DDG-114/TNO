"""主图与固定局部镜头采用同一份逐帧控制权。坐标均在母图投影上。"""
from bisect import bisect_right
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw
from shapely import clip_by_rect
from shapely.geometry import mapping, shape

import eastmap as geo
import film6 as film
import don_front
from war_entry import WARTIME_PALETTE
import west_front

SECTORS = {'west': west_front, 'don': don_front}
BOUNDS = {name: sector.BOUNDS for name,sector in SECTORS.items()}
BOUNDS['volhynia'] = (22.5,49.20,26.8,51.65)
BOUNDS['smolensk'] = (31.55,54.49,32.75,55.08)
BOUNDS['kuban'] = (37.10,44.05,39.45,45.26)
BOUNDS['kharkiv_voronezh'] = (35.65,49.50,39.95,52.15)
BOUNDS['belarus'] = (22.65,51.45,32.50,57.15)
BOUNDS['kyiv'] = (29.65,49.95,31.55,50.93)
BEAT_STARTS = tuple(beat.start for beat in film.BEATS)
VIEW_CITIES = {
    'west': ('rzhev', 'zubtsov', 'vyazma', 'smolensk'),
    'don': ('frolovo', 'kamyshin', 'paulusburg', 'balashov'),
    'volhynia': ('lviv','lutsk','kovel','lublin'),
    'smolensk': ('smolensk',),
    'kuban': ('novorossiysk','krasnodar','tuapse'),
    'kharkiv_voronezh': ('kharkiv','voronezh'),
    'belarus': ('brest','minsk','vilnius','riga','vitebsk','orsha'),
    'kyiv': ('kyiv',),
}
FROLOVO = ('弗罗洛沃', *don_front.FROLOVO, 3, 'L')
EXTRA_CITIES = {'frolovo': FROLOVO, 'lutsk': ('卢茨克',25.33,50.75,3,'R'),
                'kovel': ('科韦利',24.71,51.22,3,'L')}
DON_LABEL_END = film.REPORT_TIMES['1977.02.27'][1]
VOLHYNIA_WITHDRAWAL = (film.REPORT_TIMES['1977.06.27'][1], film.REPORT_TIMES['1977.07.03'][1])
WIDTH, HEIGHT = film.VIEW_SIZE
SCALE = 2
DRAW_SIZE = (WIDTH*SCALE, HEIGHT*SCALE)


@lru_cache(maxsize=5)
def ownership(frame):
    atlas = film.atlas()
    beat = bisect_right(BEAT_STARTS, frame) - 1
    owner = film.screen_control(beat, frame)
    for sector in SECTORS.values():
        if sector.active(frame):
            owner = sector.apply(atlas, owner, frame)
    return owner


def samples(frame):
    # 逐条电讯和原片转场均是取样分界，新的战果不会从下一条电讯提前淡入。
    index = bisect_right(film.MOTION_CUTS, frame) - 1
    start, stop = film.MOTION_CUTS[index:index+2]
    left = start + (frame - start) // 8 * 8
    right = min(left + 8, stop - 1)
    return left, right


@lru_cache(maxsize=4)
def main_key(frame):
    atlas = film.atlas()
    stamp = film.BEATS[bisect_right(BEAT_STARTS, frame)-1].date
    owner = ownership(frame)
    plate = atlas._map_markers(atlas._paint(owner, stamp, palette=WARTIME_PALETTE), owner, stamp,
                              cities_only=True)
    if don_front.OPEN <= frame < DON_LABEL_END:
        name, lon, lat, *_ = FROLOVO
        x, y = (round(v) for v in atlas.project(lon, lat))
        ink = (244,172,148) if owner[y,x] in geo.WAR_IDS else (200,205,187)
        draw = ImageDraw.Draw(plate)
        draw.ellipse((x-2,y-2,x+2,y+2), fill=ink, outline=(20,35,34))
        draw.text((x-5,y+3), name, font=atlas.font[14], anchor='rt', fill=(222,224,205),
                  stroke_width=1, stroke_fill=(20,35,34))
    return plate


def theater(beat, frame):
    if (don_front.OPEN <= frame < DON_LABEL_END or west_front.active(frame)
            or VOLHYNIA_WITHDRAWAL[0] <= frame < VOLHYNIA_WITHDRAWAL[1]):
        # 控制区按当前帧实绘。快速收缩时始终只有一条接触线。
        return main_key(frame)
    return film.theater(beat, frame, film.motion_at(frame), palette=WARTIME_PALETTE, cities_only=True)


@lru_cache(maxsize=len(BOUNDS))
def window(sector):
    """外接框按同一比例扩至窗口宽高比，保留经纬网投影朝向。"""
    atlas = film.atlas()
    west, south, east, north = BOUNDS[sector]
    lon, lat = np.meshgrid(np.linspace(west,east,13), np.linspace(south,north,13))
    px, py = atlas.project(lon, lat)
    gain = min(WIDTH / (px.max()-px.min()), HEIGHT / (py.max()-py.min()))
    w, h = round(WIDTH / gain), round(HEIGHT / gain)
    x = round((px.max()+px.min()-w)/2)
    y = round((py.max()+py.min()-h)/2)
    return x, y, w, h


@lru_cache(maxsize=len(BOUNDS))
def geography(sector):
    atlas = film.atlas()
    x, y, w, h = window(sector)
    region = np.s_[y:y+h, x:x+w]
    shade = cv2.resize(atlas.shade[region].astype(np.float32), DRAW_SIZE, interpolation=cv2.INTER_CUBIC)
    native = cv2.resize(atlas.territory[region], DRAW_SIZE, interpolation=cv2.INTER_NEAREST_EXACT)

    def in_window(coords):
        px, py = atlas.project(*np.asarray(coords)[:,:2].T)
        if px.min() > x+w or px.max() < x or py.min() > y+h or py.max() < y:
            return None
        uv = np.column_stack((((px-x+.5)*DRAW_SIZE[0]/w-.5), ((py-y+.5)*DRAW_SIZE[1]/h-.5)))
        return np.rint(uv*16).astype(np.int32)

    land = np.zeros(DRAW_SIZE[::-1], np.uint8)
    lakes = np.zeros_like(land)
    lon, lat = atlas.lon[region], atlas.lat[region]
    bounds = (float(lon.min())-.25, float(lat.min())-.25,
              float(lon.max())+.25, float(lat.max())+.25)
    for layer, plane in (('land',land), ('lakes',lakes)):
        for feature in geo.features(geo.GEODATA / f'{layer}10.json'):
            clipped = clip_by_rect(shape(feature['geometry']), *bounds)
            if clipped.is_empty:
                continue
            for rings in geo.geometry_parts(mapping(clipped), 'Polygon'):
                outline = in_window(rings[0])
                if outline is None:
                    continue
                cv2.fillPoly(plane, [outline], 255, cv2.LINE_8, 4)
                for ring in rings[1:]:
                    hole = in_window(ring)
                    if hole is not None:
                        cv2.fillPoly(plane, [hole], 0, cv2.LINE_8, 4)
    water = (land == 0) | (lakes != 0)
    rivers = np.zeros_like(land)
    for feature in geo.features(geo.GEODATA / 'rivers10.json'):
        for line in geo.geometry_parts(feature['geometry'], 'LineString'):
            coords = np.asarray(line)
            lon, lat = coords.T
            if lon.max() < 18 or lon.min() > 50 or lat.max() < 43 or lat.min() > 59:
                continue
            points = in_window(coords)
            if points is not None:
                cv2.polylines(rivers, [points], False, 188, SCALE, cv2.LINE_AA, 4)
    towns = []
    for key in VIEW_CITIES[sector]:
        name, lon, lat, *_ = (EXTRA_CITIES[key] if key in EXTRA_CITIES else geo.CITIES[key])
        px, py = atlas.project(lon,lat)
        ix = round((px-x+.5)*WIDTH/w-.5)
        iy = round((py-y+.5)*HEIGHT/h-.5)
        if 5 <= ix < WIDTH-5 and 5 <= iy < HEIGHT-5:
            towns.append((key,name,ix,iy))
    return region, shade, water, rivers.astype(np.float32) / 255, towns, native


@lru_cache(maxsize=5)
def fields(sector, frame, original=False):
    region = geography(sector)[0]
    owner = (film.screen_control(bisect_right(BEAT_STARTS,frame)-1,frame)
             if original else ownership(frame))
    tile = owner[region]
    held = np.isin(tile, tuple(geo.WAR_IDS)).astype(np.uint8)
    dry = film.atlas().land[region] >= 115
    # 以控制区的有符号距离放大战线，避免把母图上两像素宽的描边同步放粗。
    inside = cv2.distanceTransform(held, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1-held, cv2.DIST_L2, 5)
    field = cv2.resize(np.clip(inside-outside,-16,16), DRAW_SIZE, interpolation=cv2.INTER_CUBIC)
    sovereign = cv2.resize(tile, DRAW_SIZE, interpolation=cv2.INTER_NEAREST_EXACT)
    neighbors = np.ones((3,3),np.uint8)
    red = (held.astype(bool) & dry).astype(np.uint8)
    grey = (np.isin(tile, geo.GERMAN_IDS) & dry).astype(np.uint8)
    contact = (red & cv2.dilate(grey, neighbors)) | (grey & cv2.dilate(red, neighbors))
    contact = cv2.dilate(contact, neighbors)
    near = cv2.resize(contact, DRAW_SIZE, interpolation=cv2.INTER_NEAREST_EXACT) > 0
    return field, sovereign, near


def local_chart(sector, before, after, weight):
    _, shade, water, rivers, towns, native = geography(sector)
    a, owner_a, edge_a = before
    b, owner_b, edge_b = after
    # 只移动一条等值线。直接溶解两张带描边的图会在快速撤退时留下双线。
    field = cv2.addWeighted(a, 1-weight, b, weight, 0) if weight else a
    distance = geo.contour_distance(field) / SCALE
    sovereign = owner_a if weight < .5 else owner_b
    palette = np.asarray(WARTIME_PALETTE, dtype=np.float32)
    body = palette[sovereign]
    crossing = (a >= 0) != (b >= 0)
    near = (edge_a | edge_b | crossing) & ~water
    contour = np.abs(distance)
    front = ((contour < 1.5) | crossing | ((field >= 0) != np.isin(sovereign,tuple(geo.WAR_IDS)))) & near
    if front.any():
        left, right = owner_a[front], owner_b[front]
        german = native[front]
        german = np.where(np.isin(left,geo.GERMAN_IDS),left,german)
        german = np.where(np.isin(right,geo.GERMAN_IDS),right,german)
        allied = np.where(np.isin(left,tuple(geo.WAR_IDS)),left,geo.MIL)
        allied = np.where(np.isin(right,tuple(geo.WAR_IDS)),right,allied)
        mix = np.clip(.5 + 1.4*distance[front],0,1)[:,None]
        body[front] = palette[german] + (palette[allied]-palette[german])*mix
    body += shade[...,None]
    body[water] = (14,31,38)
    body += (rivers[...,None]*geo.RIVER_OPACITY)*(np.array(geo.RIVER_INK,np.float32)-body)
    # 线宽按放映像素计算，放大比例变化时仍保留狭窄的通道。
    stroke = np.clip((.9-contour)*SCALE+.5,0,1) * near
    body += stroke[...,None]*(np.array((248,164,122))-body)
    plate = cv2.resize(np.clip(body,0,255).astype('uint8'), (WIDTH,HEIGHT), interpolation=cv2.INTER_AREA)
    chart = Image.fromarray(plate)
    draw = ImageDraw.Draw(chart)
    face = film.font(film.FONT,16)
    for key,name,ix,iy in towns:
        warm = field[iy*SCALE+SCALE//2,ix*SCALE+SCALE//2] >= 0
        color = (250,188,156) if warm else (212,219,205)
        draw.ellipse((ix-3,iy-3,ix+3,iy+3),fill=color,outline=(18,32,33))
        width = face.getlength(name)
        left = ix+7
        if key in ('rzhev','frolovo') or left+width >= WIDTH-4:
            left = ix-7-width
        left = round(max(5,min(WIDTH-width-5,left)))
        top = round(min(HEIGHT-19, max(5, iy-20 if key in ('rzhev','frolovo') else iy+4)))
        draw.text((left,top),name,anchor='lt',font=face,fill=(223,230,215),
                  stroke_width=1,stroke_fill=(16,31,32))
    return chart


@lru_cache(maxsize=4)
def local_key(sector, frame, original=False):
    state = fields(sector,frame,original)
    return local_chart(sector,state,state,0.)


def inset(sector, frame):
    left, right = samples(frame)
    if frame == left or right == left:
        return local_key(sector,left)
    return local_chart(sector,fields(sector,left),fields(sector,right),(frame-left)/(right-left))
