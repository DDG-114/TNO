"""Fixed central Moscow plate for the 49–58 second municipal handover."""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 408, 270
CENTER = (37.619, 55.7534)
METRES_PER_PIXEL = 17.1
METRES_PER_DEGREE = np.array((111255 * np.cos(np.radians(CENTER[1])), -111255.))
CITY_POINT = (37.6175, 55.7521)
FONT = '/System/Library/Fonts/Hiragino Sans GB.ttc'
LIGHT = (230, 231, 214)
MUTED = (166, 187, 180)
WATER = (102, 156, 163)
GOLD = (228, 190, 118)


def pixels(coords):
    return ((np.asarray(coords) - CENTER) * METRES_PER_DEGREE / METRES_PER_PIXEL
            + [WIDTH/2, HEIGHT/2])


def paths(geom):
    if geom['type']=='Polygon': return geom['coordinates'][:1]
    if geom['type']=='MultiPolygon': return [p[0] for p in geom['coordinates']]
    if geom['type']=='MultiLineString': return geom['coordinates']
    return [geom['coordinates']]


@lru_cache(maxsize=1)
def layers():
    data=json.loads((HERE/'map-data'/'moscow-v31.geojson').read_text())
    # Work in the output pixel grid with OpenCV subpixel paths.
    projected=[]
    for feat in data['features']:
        props=feat['properties']
        for path in paths(feat['geometry']):
            xy=np.rint(pixels(path)*16).astype(np.int32)
            projected.append((props['kind'],props['key'],xy))

    def draw_side(soviet):
        ground=(96,52,52) if soviet else (36,50,54)
        yy,xx=np.indices((HEIGHT,WIDTH))
        v=-.10*((xx-WIDTH*.5)/(WIDTH*.5))**2-.09*((yy-HEIGHT*.5)/(HEIGHT*.5))**2
        base=np.clip(np.array(ground)+np.rint(v*12)[:,:,None],0,255).astype(np.uint8)
        palette=({'parks':(75,60,54),'street_ink':(109,65,61),'avenue':(119,76,68),
                  'ring':(152,101,83),'landmark':(107,82,62)}
                 if soviet else
                 {'parks':(45,65,60),'street_ink':(47,62,62),'avenue':(62,78,78),
                  'ring':(85,103,96),'landmark':(60,72,65)})
        for typ in ('parks','street_ink','avenue','ring','landmark','water'):
            for kind,key,xy in projected:
                if kind!=typ:continue
                if kind in ('parks','landmark'):
                    cv2.fillPoly(base,[xy],palette[kind],cv2.LINE_AA,shift=4)
                    if kind=='landmark':
                        cv2.polylines(base,[xy],True,(160,157,126),1,cv2.LINE_AA,shift=4)
                elif kind=='water':
                    # Two natural river channels remain recognizable on both sides.
                    wide=key=='moskva'
                    cv2.polylines(base,[xy],False,(84,139,146),6 if wide else 3,cv2.LINE_AA,shift=4)
                    cv2.polylines(base,[xy],False,(26,60,67),4 if wide else 1,cv2.LINE_AA,shift=4)
                else:
                    cv2.polylines(base,[xy],False,palette[kind],1,cv2.LINE_AA,shift=4)
        return base
    return draw_side(False),draw_side(True),projected


@lru_cache(maxsize=16)
def face(size):
    return ImageFont.truetype(FONT,size,index=0)


def text(draw,point,word,size,fill,anchor='mm'):
    draw.text(point,word,fill=fill,font=face(size),anchor=anchor,
              stroke_width=1,stroke_fill=(23,35,37))


@lru_cache(maxsize=1)
def lettering():
    plate=Image.new('RGBA',(WIDTH,HEIGHT))
    d=ImageDraw.Draw(plate)
    # Districts are lettered directly; only the Kremlin receives a civic point.
    text(d,tuple(pixels((37.588,55.7506))),'阿尔巴特',16,LIGHT)
    text(d,tuple(pixels((37.6516,55.7447))),'塔甘卡',16,LIGHT)
    text(d,(82,48),'花园环路',13,MUTED)
    text(d,(98,218),'莫斯科河',14,(153,204,207))
    text(d,(337,138),'亚乌扎河',14,(153,204,207))
    x,y=pixels(CITY_POINT)
    text(d,(x+10,y-21),'克里姆林宫',17,LIGHT,'lm')
    d.line((x+1,y-5,x+7,y-15),fill=(183,189,161),width=1)
    return plate


def frontier(t):
    # The contour is a municipal handover drawn for the fictional 1975 narrative.
    # It crosses the centre at exactly 58 s, independent of resampling.
    p=np.clip((float(t)-49)/9.,0,1)
    p=p*p*(3-2*p)
    center_x,center_y=pixels(CITY_POINT)
    y=np.array((0,24,42,63,83,105,123,center_y,151,168,196,217,235,254,270))
    start=np.array((380,388,378,383,397,380,364,375,377,384,378,364,372,365,369))
    end=center_x+np.array((10,5,-8,-16,-9,-11,-4,0,9,12,21,12,6,13,8))
    if t > 58:
        # After the Kremlin handover the last German district offices vacate the west.
        exit_p = np.clip((float(t)-58)/(70/23),0,1)
        exit_p = exit_p*exit_p*(3-2*exit_p)
        end = end*(1-exit_p) + (end-center_x-30)*exit_p
    return PchipInterpolator(y,start*(1-p)+end*p)(np.arange(HEIGHT))


def render_moscow(t,size=(WIDTH,HEIGHT)):
    west,east,geometry=layers()
    x=np.arange(WIDTH)[None,:]
    front=frontier(t)
    frac=np.clip(x-front[:,None]+.5,0,1).astype(np.float32)
    state=np.rint(west+(east.astype(np.float32)-west)*frac[:,:,None]).astype(np.uint8)
    loc=np.rint(np.column_stack((front,np.arange(HEIGHT)))*16).astype(np.int32)
    cv2.polylines(state,[loc],False,(37,35,32),3,cv2.LINE_AA,shift=4)
    cv2.polylines(state,[loc],False,(231,138,106),1,cv2.LINE_AA,shift=4)
    im=Image.fromarray(state).convert('RGBA')
    im.alpha_composite(lettering())
    d=ImageDraw.Draw(im)
    cx,cy=pixels(CITY_POINT)
    d.ellipse((cx-4,cy-4,cx+4,cy+4),fill=(21,35,36),outline=GOLD,width=1)
    d.ellipse((cx-1.1,cy-1.1,cx+1.1,cy+1.1),fill=GOLD)
    im=im.convert('RGB')
    if size!=(WIDTH,HEIGHT):
        im=im.resize(size,Image.Resampling.LANCZOS)
    return im


if __name__=='__main__':
    import sys
    for val in sys.argv[1:]:
        render_moscow(float(val)).save(HERE / ('plate-'+val+'.png'))
