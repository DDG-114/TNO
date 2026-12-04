"""Draw four fixed-camera prints from the actual film's Caucasus ownership frames."""
import argparse
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import numpy as np

import eastmap as e
import film6 as film


STAGES = (
    ('1977.09.05', 0, '南线停火', '八月末，苏军在北麓停步。第比利斯与巴库仍由德方控制。'),
    ('1977.09.18', 2, '德国签署移交条款', '苏德约定移交整个专员辖区。山南两城仍待接管。'),
    ('1977.10.04', 2, '全辖区转入苏方民政', '第比利斯、巴库完成交接。巴统港仍由土耳其管理。'),
    ('1978.10.01', 0, '巴统港另行移交', '苏方依苏土协议接管巴统港和海关。埃里温仍由亚美尼亚管辖。'),
)
PAPER, INK, RULE = '#101e23', '#e4ece3', '#536c6e'
SOFT, AQUA, SEA_TEXT = '#a7beb7', '#94d6cb', '#82afbd'
MARGIN, GAP = 32, 28
SCALE = 1.4
# The national overview keeps the film's standard 2630 m per pixel and adds a
# small south margin to the full-scale production plate for the treaty review.
EXT_HEIGHT = 1128
CROP = (855, 572, 1385, 990)
TILE = (round((CROP[2]-CROP[0])*SCALE), round((CROP[3]-CROP[1])*SCALE))
ROW_H = TILE[1] + 94
CITY_LABELS = (
    ('astrakhan', '阿斯特拉罕', (7,-5), 'lb'),
    ('novorossiysk', '新罗西斯克', (6,-7), 'lb'),
    ('grozny', '格罗兹尼', (0,-9), 'mb'),
    ('tbilisi', '第比利斯', (9,-7), 'lb'),
    ('baku', '巴库', (8,-5), 'lb'),
    ('yerevan', '埃里温', (-7,1), 'rm'),
)
CITY_FALLBACK = {'baku': (49.86, 40.39), 'yerevan': (44.51, 40.18)}


@lru_cache(maxsize=24)
def face(size, mono=False):
    return ImageFont.truetype(e.LATIN if mono else e.CJK, size)


def words(draw, pos, text, size=19, color=INK, anchor='lt', *, shadow=False, mono=False):
    draw.text(pos, text, anchor=anchor, font=face(size,mono), fill=color,
              stroke_width=2 if shadow else 0, stroke_fill='#1b282c')


def coords(key):
    return tuple(e.CITIES[key][1:3]) if key in e.CITIES else CITY_FALLBACK[key]


def capture(stage, atlas, primary, start_frames):
    day, index, *_ = stage
    frame = film.REPORT_TIMES[day][index]
    actual = film.screen_control(bisect_right(start_frames, frame)-1, frame)
    # The central 968 scanlines are the exact state shown on the date's dispatch.
    extra_y = (atlas.height-primary.height)//2
    owner = atlas.control(day).copy()
    owner[extra_y:extra_y+primary.height] = actual
    art = atlas._paint(owner, day)

    crop = CROP[0],CROP[1]+extra_y,CROP[2],CROP[3]+extra_y
    tile = art.crop(crop).resize(TILE, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(tile)
    def pixel(lon, lat):
        x,y = atlas.project(lon,lat)
        return (round((x-crop[0])*SCALE),round((y-crop[1])*SCALE))

    for key, label, (dx,dy), anchor in CITY_LABELS:
        point = coords(key)
        x,y = pixel(*point)
        draw.ellipse((x-3,y-3,x+3,y+3),fill='#e2e1c9',outline='#202c2b')
        words(draw,(x+dx,y+dy),label,17,anchor=anchor,shadow=True)
    for lon,lat,name in ((37.9,42.7,'黑　海'),(50.1,43.2,'里　海')):
        words(draw,pixel(lon,lat),name,21,SEA_TEXT,'mm',shadow=True)
    for lon,lat,name in ((39.5,40.3,'土耳其'),(45.57,39.72,'亚美尼亚'),(47.9,38.72,'伊朗')):
        words(draw,pixel(lon,lat),name,17,SOFT,'mm',shadow=True)

    batum=coords('batumi')
    x,y=pixel(*batum)
    ip,jp=map(round, atlas.project(*batum))
    observed_port = owner[jp,ip]
    assert observed_port == (e.BATUM if day=='1978.10.01' else e.TUR), (day,observed_port)
    draw.ellipse((x-6,y-6,x+6,y+6),outline=AQUA,width=2)
    draw.line([(x-5,y+3),(x-16,y+14),(x-27,y+14)],fill=AQUA,width=2)
    words(draw,(x-31,y+14),'巴统',17,AQUA,'rm',shadow=True)
    # Port ownership has its own panel only on the final print, where a few
    # production map pixels cannot otherwise show the narrow district's handover.
    if day=='1978.10.01':
        detail = art.crop((ip-18,jp-13,ip+18,jp+13)).resize((126,91),Image.Resampling.NEAREST)
        inset=ImageDraw.Draw(detail)
        inset.ellipse((58,41,68,51),outline=AQUA,width=2)
        px,py = 9, TILE[1]-126
        draw.rectangle((px-1,py-1,px+126,py+115),fill='#14262a',outline=RULE)
        tile.paste(detail,(px,py))
        words(draw,(px+63,py+103),'巴统港区',15,AQUA,'mm')
    state_at = {}
    for city in ('tbilisi','baku'):
        sx,sy=map(round,atlas.project(*coords(city)))
        state_at[city]=int(owner[sy,sx])
    target = e.ANNEX if day >= '1977.10.04' else e.CAU
    if set(state_at.values()) != {target}:
        raise AssertionError(f'{day} city ownership differs from the dispatch: {state_at}')
    return tile


def board(target):
    primary=film.atlas()
    atlas=e.EastMap(width=primary.width, height=EXT_HEIGHT)
    assert atlas.metres == primary.metres
    starts=[b.start for b in film.BEATS]
    top=127
    width=2*MARGIN+2*TILE[0]+GAP
    image=Image.new('RGB',(width,top+2*ROW_H+MARGIN),PAPER)
    d=ImageDraw.Draw(image)
    words(d,(MARGIN,24),'高加索停火与全境移交',37)
    words(d,(width-MARGIN,44),'伏尔加回声  /  南线战后结算',20,SOFT,'rm')
    labels=((e.CAU,'德方管理'),(e.MIL,'苏军控制'),(e.ANNEX,'苏方民政'),(e.TUR,'土方管理'))
    x=MARGIN
    for role, label in labels:
        color=tuple(map(int,e.PALETTE[role]))
        d.rectangle((x,84,x+23,99),fill=color,outline='#82908b')
        words(d,(x+31,83),label,17,SOFT)
        x+=128
    words(d,(width-MARGIN,91),'四幅图采用同一视角和比例',17,SOFT,'rm')
    for i, stage in enumerate(STAGES):
        left=MARGIN+(i%2)*(TILE[0]+GAP)
        y=top+(i//2)*ROW_H
        d.line((left,y,left+TILE[0],y),fill=RULE)
        words(d,(left,y+18),stage[0],19,AQUA,mono=True)
        words(d,(left+141,y+14),stage[2],25)
        tile=capture(stage,atlas,primary,starts)
        image.paste(tile,(left,y+50))
        words(d,(left,y+TILE[1]+60),stage[3],17,SOFT)
    image.save(target,optimize=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    board(parser.parse_args().output)
