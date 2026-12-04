"""Print the wartime borders and the Romanian–Ukrainian transfer from the feature's dispatch frames."""
import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import eastmap as e
import film6 as film


CROP = (427, 508, 764, 768)
SCALE = 1.92
TILE = (round((CROP[2] - CROP[0]) * SCALE), round((CROP[3] - CROP[1]) * SCALE))
MARGIN, GAP = 30, 22
PAPER, WHITE, MUTED, MINT = '#0d1d21', '#e6ece3', '#b5c8c0', '#9dd6c7'
RULE, SHADOW, TREATY = '#426063', '#172829', '#ffdfa3'

# A date marks a story dispatch. The November dates deliberately have different
# geographic effects: the signature can add an outline, but the base map must
# still show Romanian authority until the handover bulletin.
STAGES = (
    ('1977.07.19', 0, '乌克兰德占区解放', '敖德萨由罗方管理，乌日霍罗德由匈方管理。'),
    ('1977.10.02', 0, '乌克兰加入苏联', '乌方按当时的实际管辖范围加盟。敖德萨仍由罗方管理。'),
    ('1977.11.01', 0, '签署《敖德萨协定》', '协议保障罗马尼亚商船靠港与货物联运。罗方仍负责行政。'),
    ('1977.11.15', 0, '罗方移交约定地区', '敖德萨、切尔诺夫策与伊兹梅尔转由乌方管理。'),
)
CITY_LAYOUT = (
    ('lviv', 6, -6, 'lb'), ('kyiv', -6, 2, 'rm'),
    ('uzhhorod', 7, -6, 'lb'), ('chernivtsi', 7, -7, 'lb'),
    ('odessa', 8, -5, 'lb'), ('izmail', 6, 8, 'lt'),
)
AREA_LABELS = (
    (22.56,48.13,'外喀尔巴阡'), (25.44,48.16,'北布科维纳'),
    (28.95,45.92,'南比萨拉比亚'), (26.17,46.26,'罗马尼亚'),
    (31.63,45.75,'黑　海'),
)


@lru_cache(maxsize=20)
def face(size, mono=False):
    return ImageFont.truetype(e.LATIN if mono else e.CJK, size)


def words(draw, point, label, size, ink=WHITE, anchor='lt', *, halo=False, mono=False):
    draw.text(point, label, fill=ink, font=face(size, mono), anchor=anchor,
              stroke_width=2 if halo else 0, stroke_fill=SHADOW)


def screen_point(atlas, lon, lat):
    x, y = atlas.project(lon, lat)
    return round((x - CROP[0]) * SCALE), round((y - CROP[1]) * SCALE)


def tile_map(atlas, day, owner, treaty):
    art = atlas._paint(owner, day).crop(CROP).resize(TILE, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(art)
    if day >= '1977.11.01':
        for contour in cv2.findContours(np.uint8(treaty), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(contour) < 3:
                continue
            outline = [(round((int(x) - CROP[0]) * SCALE), round((int(y) - CROP[1]) * SCALE))
                       for x,y in contour[:, 0, :]]
            draw.line([*outline, outline[0]], fill=TREATY, width=2, joint='curve')
    for lon, lat, label in AREA_LABELS:
        x, y = screen_point(atlas,lon,lat)
        words(draw,(x,y),label,16,MUTED,'mm',halo=True)
    for key, dx, dy, anchor in CITY_LAYOUT:
        label,lon,lat,*_ = e.CITIES[key]
        x,y = screen_point(atlas,lon,lat)
        draw.ellipse((x-3,y-3,x+3,y+3), fill=WHITE, outline=SHADOW)
        words(draw,(x+dx,y+dy),label,19,WHITE,anchor,halo=True)
    x,y = screen_point(atlas,28.8638,47.0105)
    draw.ellipse((x-2,y-2,x+2,y+2),fill=MUTED,outline=SHADOW)
    words(draw,(x-6,y-4),'奇西瑙',17,MUTED,'rb',halo=True)
    return art


def board(target):
    atlas = film.atlas()
    dry = atlas.land > 115
    romanian = atlas.domains['rom'] & dry
    hungarian = atlas.domains['hun'] & dry
    assert romanian.any() and hungarian.any()
    y,x = np.where(romanian | hungarian)
    assert CROP[0] <= x.min() and x.max() < CROP[2] and CROP[1] <= y.min() and y.max() < CROP[3]
    beats = {b.date:i for i,b in enumerate(film.BEATS)}
    width = MARGIN * 2 + TILE[0] * 2 + GAP
    top = 117
    row_height = TILE[1] + 102
    height = top + 2 * row_height + 24
    printout = Image.new('RGB', (width,height), PAPER)
    draw = ImageDraw.Draw(printout)
    words(draw,(MARGIN,25),'乌克兰西部与黑海北岸的战后交接',34)
    words(draw,(width-MARGIN,42),'伏尔加回声  /  领土与条约',19,MUTED,'rm')
    x = MARGIN
    for role, label in ((e.HUN,'匈方管辖'), (e.ROM,'罗方管辖'), (e.MIL,'苏军控制'),
                        (e.UKA,'乌方临时民政'), (e.UKSSR,'乌克兰加盟共和国')):
        draw.rectangle((x,79,x+20,94), fill=tuple(map(int,e.PALETTE[role])), outline=RULE)
        if role == e.UKSSR:
            for x1,y1,x2,y2 in ((1,86,13,80), (1,93,19,84), (13,93,19,90)):
                draw.line((x+x1,y1,x+x2,y2),fill='#b39883')
        words(draw,(x+30,86),label,17,MUTED,'lm')
        x += round(face(17).getlength(label)) + 62
    draw.line((x,86,x+27,86),fill=TREATY,width=3)
    words(draw,(x+37,86),'罗乌协议移交范围',17,MUTED,'lm')
    for i,(day,report,title,caption) in enumerate(STAGES):
        tick = film.REPORT_TIMES[day][report]
        owner = film.screen_control(beats[day],tick)
        expected = e.UKSSR if day >= '1977.11.15' else e.ROM
        assert np.all(owner[romanian] == expected), (day,'Romanian-administered Ukrainian territory')
        assert np.all(owner[hungarian] == e.HUN), (day,'Transcarpathia')
        for key,role in [('uzhhorod',e.HUN),('chernivtsi',expected),('odessa',expected),('izmail',expected)]:
            sx,sy = map(round,atlas.project(*e.CITIES[key][1:3]))
            assert owner[sy,sx] == role,(day,key)
        sx,sy = map(round,atlas.project(28.8638,47.0105))  # Chișinău lies outside the transfer area.
        assert owner[sy,sx] == e.ROM, (day,'Chișinău')
        x = MARGIN + (i % 2) * (TILE[0] + GAP)
        y = top + (i // 2) * row_height
        draw.line((x,y,x+TILE[0],y),fill=RULE)
        words(draw,(x,y+17),day,18,MINT,mono=True)
        words(draw,(x+140,y+11),title,24)
        printout.paste(tile_map(atlas,day,owner,romanian), (x,y+48))
        assert face(18).getlength(caption) <= TILE[0]
        words(draw,(x,y+TILE[1]+61),caption,18,MUTED)
    printout.save(target,optimize=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    board(parser.parse_args().output)
