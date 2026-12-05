"""《伏尔加回声》莫斯科逐街区巷战，独立 1080p60 试剪。"""
import argparse
from bisect import bisect_right
from datetime import date
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw
from 城图 import HERE, SERIES, X0, Y0, W, H, SIZE, PLACES, atlas
from 逐块时间 import FPS, SHEET, TICKS, TOTAL, NEWS, NEWS_TICKS, calendar, timeline

sys.path.insert(0,str(HERE.parents[1]/'围城与局部推进试剪/制作工程'))
import 围城试剪 as siege
film = siege.film
cv2.setNumThreads(1)
OUTPUT=HERE.parent/'伏尔加回声_莫斯科逐街区巷战_旧街图版_1080p60.mp4'
MUSIC=SERIES.parent/'素材库/配乐/伏尔加回声/八分钟战役版/03 钟声行动与莫斯科交接.flac'
ARCHIVE=SERIES.parent/'素材库/档案影像/伏尔加回声'
GOLD=(244,206,130)
MAPXY=film.MAP_XY


def project(p):
    return (round((p[0]-X0+.5)*SIZE[0]/W-.5), round((p[1]-Y0+.5)*SIZE[1]/H-.5))


def thin_strokes(mask):
    # 复原旧图纤细的街印，路口仍保留纸图上的印墨宽度。
    src = np.pad(mask.astype('u1'),1)
    around = np.array([[128,1,2],[64,0,4],[32,16,8]],dtype='f4')
    nums = np.arange(256)
    nb = [(nums>>i)&1 for i in range(8)]
    count = sum(nb)
    switches = sum((1-nb[i])*nb[(i+1)%8] for i in range(8))
    keep = (count>=2)&(count<=6)&(switches==1)
    tables = [keep & ~(nb[0]*nb[2]*nb[4]).astype(bool) & ~(nb[2]*nb[4]*nb[6]).astype(bool),
              keep & ~(nb[0]*nb[2]*nb[6]).astype(bool) & ~(nb[0]*nb[4]*nb[6]).astype(bool)]
    while True:
        changed=0
        for lut in tables:
            code=cv2.filter2D(src,cv2.CV_16U,around,borderType=cv2.BORDER_CONSTANT)
            rm=(src>0)&lut[code]
            changed+=np.count_nonzero(rm)
            src[rm]=0
        if not changed:
            return src[1:-1,1:-1]


@lru_cache(maxsize=1)
def engravings():
    m=atlas()
    yy,xx=np.indices((H,W),dtype='f4')
    grain=1.3*np.sin(xx/91+yy/66) + 1.6*np.cos(yy/83) - 3.4*((xx-W/2)/W)**2
    mesh=m.cells.astype('f4')
    edge=((cv2.dilate(mesh,None)!=mesh)|(cv2.erode(mesh,None)!=mesh)).astype('f4')
    narrow=thin_strokes(m.road>.24)
    filigree=cv2.GaussianBlur(narrow.astype('f4'),(3,3),.52)
    street=np.clip(.76*filigree+.53*m.road+.55*m.avenues,0,1)
    street=np.maximum(street,edge*.36)
    minor=cv2.GaussianBlur(street,(3,3),.42)
    coast=cv2.GaussianBlur(m.water.astype('f4'),(0,0),.82)
    bank=cv2.GaussianBlur(cv2.morphologyEx(m.water,cv2.MORPH_GRADIENT,np.ones((3,3),'u1')).astype('f4'),(0,0),.55)
    wall=cv2.morphologyEx(m.palace.astype('u1'),cv2.MORPH_GRADIENT,np.ones((3,3),'u1')).astype('f4')
    sheets=[]
    for base,print_ink,park in [((22,36,39),(108,143,135),(-3,7,2)),((113,42,48),(200,132,123),(-10,6,-2))]:
        b=np.array(base,'f4')+grain[...,None]+m.parks[...,None]*np.array(park,'f4')
        b+=(np.array(print_ink)-b)*minor[...,None]*.90
        b+=(np.array((164,153,110))-b)*wall[...,None]*.75
        b+=(np.array((12,43,53))-b)*coast[...,None]
        b+=(np.array((90,145,149))-b)*bank[...,None]*.78
        sheets.append(np.clip(b,0,255).astype('u1'))
    return sheets


# 地名保留在固定位置。相邻的阿尔巴特街与广场分别向右上、左下引出。
TAGS={'station':(-12,-40,'rm'),'taganka':(16,30,'lm'),'kremlin':(22,-30,'lm'),
      'arbat':(5,-35,'mm'),'west':(-12,31,'rm')}
PAPER=(207,219,205)
RIVER=(146,197,203)


@lru_cache(maxsize=1)
def lettering():
    p=Image.new('RGBA',SIZE)
    d=ImageDraw.Draw(p)
    for key, (name,point) in PLACES.items():
        x,y=project(point)
        dx,dy,anchor=TAGS[key]
        font=film.font(film.SANS,27 if key=='kremlin' else 23)
        tx,ty=x+dx,y+dy
        if key=='arbat':
            d.line((x,y-7,tx,ty+13),fill=(142,157,145),width=1)
        else:
            d.line((x+(3 if dx>0 else -3),y+(4 if dy>0 else -4),
                    tx+(5 if dx<0 else -5),ty+(6 if dy<0 else -6)),fill=(149,160,146),width=1)
        d.text((tx,ty),name,anchor=anchor,font=font,fill=GOLD if key=='kremlin' else PAPER,
               stroke_width=2,stroke_fill=(14,29,31))
    for point,text,ink in [((540,536),'莫斯科河',RIVER),((828,492),'亚乌扎河',RIVER),
                            ((489,141),'花园环路',(137,163,152))]:
        d.text(project(point),text,font=film.font(film.SANS,19),anchor='mm',fill=ink,
               stroke_width=2,stroke_fill=(18,34,36))
    # 极小的定向和图尺留在图廓内，便于观众读同一条街的长度。
    x,y=SIZE[0]-38,40
    d.polygon([(x,y-13),(x-5,y+6),(x,y+3),(x+5,y+6)],fill=(164,197,183))
    d.text((x,y+12),'N',font=film.font(film.MONO,15),fill=(160,189,181),anchor='mt')
    # 1° 经度约 62.6 km；同一工程的配准系数给出约 134 原图像素/km。
    x,y=30,SIZE[1]-27
    length=round(67*SIZE[0]/W)
    d.line((x,y,x+length,y),fill=(177,202,189),width=2)
    for xx in (x,x+length): d.line((xx,y-4,xx,y+2),fill=(177,202,189),width=2)
    d.text((x,y-7),'500 m',font=film.font(film.MONO,16),fill=(173,195,185),anchor='lb',
           stroke_width=1,stroke_fill=(15,29,30))
    return p


def markers(im,held):
    d=ImageDraw.Draw(im)
    for key,(_,p) in PLACES.items():
        x,y=project(p)
        active=held[atlas().places[key]]
        ink=GOLD if key=='kremlin' else (233,181,148) if active else (171,197,182)
        if key=='kremlin':
            pts=[]
            for i in range(10):
                a=np.pi*i/5-np.pi/2
                r=12 if i%2==0 else 5.4
                pts.append((round(x+r*np.cos(a)),round(y+r*np.sin(a))))
        else:
            pts=[(x,y-6),(x+6,y),(x,y+6),(x-6,y)]
        d.polygon(pts,fill=ink if active else (25,37,39))
        d.line(pts+[pts[0]],fill=ink,width=2)


@lru_cache(maxsize=3)
def map_state(last):
    m=atlas()
    arrivals,_=timeline()
    held=arrivals<=last
    paint=held[m.cells]
    west,east=engravings()
    img=np.where(paint[...,None],east,west)
    # 前线复用样帧的暖色墨边，水域始终保留在同一底图上。
    warm=paint.astype(np.uint8)
    cool=((~paint)&(m.cells>0)).astype(np.uint8)
    outline=(warm & cv2.dilate(cool,None)) | (cool & cv2.dilate(warm,None))
    alpha=cv2.GaussianBlur(outline.astype('f4'),(3,3),.56)*.85
    img=np.rint(img+(np.array((221,144,116),'f4')-img)*alpha[...,None]).astype('u1')
    im=Image.fromarray(cv2.resize(img,SIZE,interpolation=cv2.INTER_CUBIC))
    im.paste(lettering(),(0,0),lettering())
    markers(im,held)
    return im


@lru_cache(maxsize=5)
def glow_patch(cell,last):
    # 只在新街坊内部及其细边增亮，地名和水域继续留在上面。
    m=atlas()
    yy,xx=np.where(m.cells==cell)
    x0=max(0,xx.min()-3); x1=min(W,xx.max()+4)
    y0=max(0,yy.min()-3); y1=min(H,yy.max()+4)
    face=(m.cells[y0:y1,x0:x1]==cell).astype('u1')
    inner=cv2.erode(face,np.ones((3,3),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=1)
    alpha=(face*.20+(face-inner)*.63).astype('f4')
    native=np.array([x0,y0,x1,y1])
    box=np.rint(native*np.array([SIZE[0]/W,SIZE[1]/H]*2)).astype(int).tolist()
    size=(box[2]-box[0],box[3]-box[1])
    aa=cv2.resize(alpha,size,interpolation=cv2.INTER_LINEAR)
    # 白色注记上不染色。
    before=map_state(last).crop(tuple(box))
    rgb=np.asarray(before)
    aa*=np.clip((210-rgb.astype('f4').max(axis=2))/35.,0,1)
    after=np.rint(rgb+(np.array([251,172,125])-rgb)*aa[...,None]).astype('u1')
    return (box[0],box[1]),before,Image.fromarray(after)


@lru_cache(maxsize=1)
def install_overview():
    siege.install()
    return True


@lru_cache(maxsize=16)
def overview(day,delta):
    install_overview()
    # 概览调用前期试剪自己的日期和控制图。两次跨区电讯采用同一剪辑表。
    ordinal=day.toordinal()
    i=bisect_right(siege.DAYS,ordinal)-1
    i=max(0,min(i,len(siege.CUES)-1))
    cue=siege.CUES[i]
    tick=cue.start+int(np.ceil((ordinal-siege.DAYS[i])*(cue.end-cue.start)/(siege.STOP_DAYS[i]-siege.DAYS[i])))
    tick=max(cue.start,min(cue.end-1,tick))
    sector='volga_delta' if delta else 'moscow_outer'
    return siege.local_map(sector,tick,tick,0)


CLIPS=((5.4,9.4,'八分钟战役版/smolensk_reel.mp4',.3,'街头战地影像'),
       (36.4,39.9,'liberation.mp4',1.4,'部队进城'))


@lru_cache(maxsize=2)
def archive_frames(name):
    cap=cv2.VideoCapture(str(ARCHIVE/name))
    if not cap.isOpened():
        raise OSError(name)
    imgs=[]
    while True:
        ok,frame=cap.read()
        if not ok: break
        height,width=frame.shape[:2]
        inset=frame[round(height*.045):round(height*.955),round(width*.045):round(width*.955)]
        # 按原来 4:3 的取景嵌进副窗；窄黑边保留画面两侧。
        ratio=min(412/inset.shape[1],246/inset.shape[0])
        gray=cv2.resize(cv2.cvtColor(inset,cv2.COLOR_BGR2GRAY),None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
        tint=np.clip(gray[...,None]*np.array([.80,.87,.84])+np.array([5.,11.,12.]),0,255).astype('u1')
        tile=Image.new('RGB',(412,248),(9,20,23))
        image=Image.fromarray(tint)
        tile.paste(image,((412-image.width)//2,(248-image.height)//2))
        imgs.append(tile)
    cap.release()
    return imgs


def write_reports(draw,idx):
    face=film.font(film.FONT,26)
    y=124
    for j in range(max(0,idx-2),idx+1):
        _,day,body=NEWS[j]
        current=j==idx
        lines=film.wrap(body,face,348)
        bottom=y+len(lines)*36+43
        if current:
            draw.rectangle((1481,y-13,1890,bottom),fill=(17,39,42))
            draw.line((1481,y-13,1481,bottom),fill=(113,186,170),width=2)
        else:
            draw.line((1492,bottom+7,1879,bottom+7),fill=film.FAINT)
        color=film.INK if current else (148,178,171)
        draw.line((1494,y+10,1505,y+10),fill=color,width=2)
        for l,line in enumerate(lines):
            draw.text((1517,y+36*l),line,font=face,fill=color,anchor='lt')
        draw.text((1517,y+len(lines)*36+6),day.strftime('[%Y.%m.%d]'),font=film.font(film.MONO,18),
                  fill=(151,190,178) if current else (120,153,149),anchor='lt')
        y=bottom+35
    assert y<704


@lru_cache(maxsize=8)
def board(day,idx,caption):
    im=Image.new('RGB',(1920,1080),film.BG)
    d=ImageDraw.Draw(im)
    film.plaque(d,(14,15,1454,65),(12,27,32))
    film.plaque(d,(14,75,1453,1046))
    film.plaque(d,(1466,15,1906,1046),film.PANEL)
    d.rectangle((1468,17,1904,81),fill=(15,34,37))
    d.rectangle((1487,33,1490,65),fill=(129,211,199))
    d.text((1501,32),'战地电讯',font=film.font(film.FONT,36),fill=film.INK,anchor='lt')
    d.line((1468,82,1904,82),fill=film.EDGE)
    im.paste(film.date_strip(day),(34,22))
    d.line((216,28,216,51),fill=film.EDGE)
    d.text((237,41),'莫斯科',font=film.font(film.FONT,30),fill=film.INK,anchor='lm')
    d.text((353,42),'中心城区',font=film.font(film.FONT,20),fill=film.MUTED,anchor='lm')
    d.line((469,40,1420,40),fill=film.FAINT,width=2)
    write_reports(d,idx)
    d.line((1484,703,1888,703),fill=film.FAINT)
    film.plaque(d,(1481,730,1891,1016),(8,19,22))
    d.text((1494,997),caption,font=film.font(film.FONT,19),fill=film.MUTED,anchor='lm')
    return im


def composition(frame):
    day=calendar(frame)
    arrivals,order=timeline()
    index=np.searchsorted(arrivals[order],frame,side='right')-1
    last=int(arrivals[order[index]]) if index>=0 else -1
    next_at=int(arrivals[order[index+1]]) if index+1<len(order) else TOTAL
    idx=bisect_right(NEWS_TICKS,frame)-1
    seconds=frame/FPS
    selected=next((c for c in CLIPS if c[0]<=seconds<c[1]),None)
    delta=45*FPS<=frame<49*FPS
    caption=selected[-1] if selected else '里海北岸 · 阿斯特拉罕' if delta else '莫斯科外围'
    canvas=board(day,idx,caption).copy()
    canvas.paste(map_state(last),MAPXY)
    duration=min(31,next_at-last)
    if last<19*FPS:
        duration=min(duration,19*FPS-last)
    age=frame-last
    if index>=0 and age<duration:
        point,before,after=glow_patch(int(order[index]),last)
        glint=(1-age/duration)**1.2
        canvas.paste(Image.blend(before,after,glint),(MAPXY[0]+point[0],MAPXY[1]+point[1]))
    draw=ImageDraw.Draw(canvas)
    head=469+round((1420-469)*frame/(TOTAL-1))
    draw.line((469,40,head,40),fill=(67,119,113),width=2)
    draw.rectangle((head-2,37,head+2,43),fill=(147,209,189))
    if selected:
        begin,_,name,offset,_=selected
        reel=archive_frames(name)
        tile=reel[min(len(reel)-1,round(offset*30)+(frame-round(begin*FPS))//2)]
        canvas.paste(tile,(1481,731))
    else:
        # 原局部窗有 4:3 附近的画幅，裁掉上、下同等边距，保持原投影比例。
        inset=overview(day,delta)
        iw,ih=inset.size
        span=round(iw*248/410)
        tile=inset.crop((0,(ih-span)//2,iw,(ih+span)//2)).resize((408,246),Image.Resampling.LANCZOS)
        canvas.paste(tile,(1483,732))
    return canvas


def write_color_tags(source,target):
    # 硬件编码写入的 H.264 帧带有色彩标记。封装时再把相同标记写进
    # MP4 的轨道头，QuickTime 和其他播放器就能按同一组参数显示暗红与炭灰。
    subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(source),'-map','0','-map_metadata','0',
                    '-c','copy','-bsf:v','h264_metadata=video_full_range_flag=0:colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1',
                    '-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-color_range','tv',
                    '-movflags','+faststart+write_colr',str(target)],check=True)


def render(out):
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.street-cut-',dir=out.parent) as d:
        staged=Path(d)/'moscow.mp4'
        length=TOTAL/FPS
        cmd=['ffmpeg','-nostdin','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
             '-framerate',str(FPS),'-i','pipe:0','-i',str(MUSIC),'-map','0:v','-map','1:a',
             '-t',str(length),'-vf','scale=out_color_matrix=bt709,format=yuv420p',
             '-c:v','h264_videotoolbox','-allow_sw','1','-q:v','78','-g','120','-bf','0',
             '-profile:v','high','-color_range','tv','-colorspace','bt709','-color_primaries','bt709',
             '-bsf:v','h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1',
             '-color_trc','bt709','-video_track_timescale','60000','-c:a','aac','-b:a','256k','-ar','48000',
             '-af',f'afade=t=in:d=0.22,afade=t=out:st={length-1.2}:d=1.2',
             '-metadata','title=伏尔加回声 · 莫斯科逐街区巷战',
             '-metadata','comment=1974 Moscow street map, Library of Congress (https://www.loc.gov/item/75694097/). Waterways and Kremlin outline © OpenStreetMap contributors (https://www.openstreetmap.org/copyright), ODbL. Fictional control and dispatches.',
             '-movflags','+faststart+write_colr',str(staged)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            try:
                for frame in range(TOTAL):
                    proc.stdin.write(composition(frame).tobytes())
                    if frame%600==0:
                        print(f'{frame//FPS}/{length:g} s',flush=True)
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError('影片编码中断')
            except BaseException:
                proc.kill()
                raise
        tagged=Path(d)/'playback.mp4'
        write_color_tags(staged,tagged)
        tagged.replace(out)
    print(out,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--sample',type=float,metavar='秒')
    args=ap.parse_args()
    if args.sample is None:
        render((args.output or OUTPUT).resolve())
    else:
        tick=round(args.sample*FPS)
        if not 0<=tick<TOTAL: ap.error('时间超出试剪范围')
        dest=args.output or HERE.parent/f'样帧_{tick}.png'
        dest.parent.mkdir(parents=True,exist_ok=True)
        composition(tick).save(dest)
