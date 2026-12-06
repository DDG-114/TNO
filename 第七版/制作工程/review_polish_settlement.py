"""Print the Polish General Government, ceasefire and handover from production frames."""
import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import eastmap as e
import film6 as film


# One fixed window from the Baltic ports to the southeastern edge of Galicia.
CROP = (312, 306, 609, 638)
SCALE = 1.67
TILE = tuple(round(span * SCALE) for span in (CROP[2]-CROP[0], CROP[3]-CROP[1]))
MARGIN, GUTTER = 32, 22
PAPER, WHITE, MUTED, MINT = '#0e1c21', '#e3ece4', '#b4c7c0', '#9ed8ca'
KEYLINE, SHADOW, HISTORIC = '#405c60', '#13252a', '#d6cda4'

# Capture the beginning of the named bulletin. The Polish handover follows the
# separately announced withdrawal from Ratibor on the same day.
STAGES = (
    ('1975.07.14', 0, '宣战时的波兰总督府',
     ('华沙、克拉科夫和利沃夫属总督府。', '波兹南、罗兹与波罗的海两港属德国直辖。')),
    ('1977.09.05', 0, '停火时的控制区',
     ('波方控制府内大部，布列斯特仍由德方管理。', '卡托维兹与拉蒂博尔处于苏军临时军占。')),
    ('1977.09.23', 1, '撤军与民政交接',
     ('波方接收议定各县，布列斯特待白方接收。', '卡托维兹、拉蒂博尔归德，利沃夫依乌方条款交接。')),
)
# Offset type and city markers separately so neighbouring Silesian and coastal
# cities stay legible at the same zoom as the three maps.
CITY_LABELS = (
    ('gdynia', '格丁尼亚', -6, -7, 'rb'), ('gdansk', '但泽', 7, 4, 'lt'),
    ('poznan', '波兹南', -7, -6, 'rb'), ('lodz', '罗兹', -6, 5, 'rt'),
    ('warsaw', '华沙', 7, -5, 'lb'), ('lublin', '卢布林', 7, -5, 'lb'),
    ('brest', '布列斯特', 6, -6, 'lb'),
    ('katowice', '卡托维兹', 4, -8, 'lb'), ('ratibor', '拉蒂博尔', -6, 6, 'rt'),
    ('krakow', '克拉科夫', 4, 7, 'lt'), ('lviv', '利沃夫', 7, 5, 'lt'),
)


@lru_cache(maxsize=16)
def font(size, mono=False):
    return ImageFont.truetype(e.LATIN if mono else e.CJK, size)


def text(draw, xy, content, size, fill=WHITE, anchor='lt', *, halo=False, mono=False):
    draw.text(xy, content, font=font(size, mono), fill=fill, anchor=anchor,
              stroke_width=2 if halo else 0, stroke_fill=SHADOW)


def state_at(atlas, owner, key):
    x,y = map(round, atlas.project(*e.CITIES[key][1:3]))
    return int(owner[y,x])


def tile_map(atlas, owner, day, original):
    art = atlas._paint(owner, day).crop(CROP).resize(TILE, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(art)
    # A constant outline on all three plates allows the eye to follow the same
    # administrative line as the region inside changes from occupation to civil rule.
    boundaries, _ = cv2.findContours(np.uint8(original), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in boundaries:
        if cv2.contourArea(contour)<4:
            continue
        points = [(round((int(x)-CROP[0])*SCALE), round((int(y)-CROP[1])*SCALE))
                  for x,y in contour[:,0,:]]
        draw.line([*points, points[0]], fill=HISTORIC, width=2, joint='curve')

    for key, label, dx, dy, align in CITY_LABELS:
        sx,sy = atlas.project(*e.CITIES[key][1:3])
        x,y = round((sx-CROP[0])*SCALE), round((sy-CROP[1])*SCALE)
        color = (207,236,221) if key in ('warsaw','ratibor','lviv') else (224,221,202)
        if key=='ratibor':
            draw.ellipse((x-5,y-5,x+5,y+5), outline=color, width=1)
        draw.ellipse((x-2,y-2,x+2,y+2), fill=color, outline=SHADOW)
        text(draw, (x+dx,y+dy), label, 18, color, align, halo=True)
    return art


def board(target):
    atlas = film.atlas()
    original = (atlas.territory == e.POL0) & (atlas.land>115)
    y,x=np.where(original)
    if min(x)<CROP[0] or max(x)>=CROP[2] or min(y)<CROP[1] or max(y)>=CROP[3]:
        raise ValueError('General Government extends beyond the common camera')
    beats={b.date:i for i,b in enumerate(film.BEATS)}
    width=2*MARGIN+3*TILE[0]+2*GUTTER
    top=125
    footer=top+60+TILE[1]+93
    pic=Image.new('RGB',(width,footer+40),PAPER)
    draw=ImageDraw.Draw(pic)
    text(draw,(MARGIN,24),'波兰总督府与停战划界',34)
    text(draw,(width-MARGIN,38),'伏尔加回声  /  东欧战后结算',19,MUTED,'rm')
    x=MARGIN
    draw.line([(x,89),(x+26,89)], fill=HISTORIC, width=3)
    text(draw,(x+35,89),'战前总督府边界',18,MUTED,'lm')
    x+=220
    for role, label in ((e.REICH,'德国直辖'), (e.POL,'波兰民政'), (e.TEMP,'苏军临时占领'), (e.MIL,'苏军控制')):
        color=tuple(map(int,e.PALETTE[role]))
        draw.rectangle((x,82,x+20,97),fill=color,outline=KEYLINE)
        text(draw,(x+30,89),label,18,MUTED,'lm')
        x+=34+round(font(18).getlength(label))+30
    for i in range(3):
        draw.line((x+i*9,89,x+i*9+5,89), fill='#dfbb78', width=2)
    text(draw,(x+36,89),'停火线',18,MUTED,'lm')

    for i,(day,report,title,notes) in enumerate(STAGES):
        tick=film.REPORT_TIMES[day][report]
        owner=film.screen_control(beats[day],tick)
        if i==0:
            assert state_at(atlas, owner, 'warsaw')==e.POL0
        elif i==1:
            assert all(state_at(atlas,owner,c)==e.TEMP for c in ('katowice','ratibor'))
            assert state_at(atlas,owner,'brest')==e.POL0
        else:
            polish=(owner==e.POL) & (atlas.land>115)
            assert polish.any() and np.all(original[polish])
            assert all(state_at(atlas,owner,c)==e.POL for c in ('warsaw','krakow','lublin'))
            assert state_at(atlas,owner,'brest')==e.POL0
            assert all(state_at(atlas,owner,c)==e.REICH for c in ('ratibor','katowice','gdansk','gdynia','poznan','lodz'))
            assert state_at(atlas,owner,'lviv') in (e.MIL,e.UKA,e.UKSSR)
        x=MARGIN+i*(TILE[0]+GUTTER)
        draw.line((x,top,x+TILE[0],top),fill=KEYLINE)
        text(draw,(x,top+21),day,17,MINT,mono=True)
        text(draw,(x+127,top+15),title,24)
        pic.paste(tile_map(atlas,owner,day,original),(x,top+60))
        for j,line in enumerate(notes):
            if font(18).getlength(line)>TILE[0]:
                raise ValueError(line)
            text(draw,(x,top+TILE[1]+75+j*30),line,18,MUTED)
    draw.line((MARGIN,footer-3,width-MARGIN,footer-3),fill=KEYLINE)
    text(draw,(MARGIN,footer+11),'但泽即格但斯克。三幅图采用同一视角与比例，颜色取自对应战报上屏首帧。',16,MUTED)
    pic.save(target,optimize=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    board(parser.parse_args().output)
