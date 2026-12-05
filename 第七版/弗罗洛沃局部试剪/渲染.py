"""弗罗洛沃 / 固定局部取景；仅对相邻地图状态之间新增的控制区提亮。"""
import argparse
import ast
import csv
import gzip
import json
import os
import subprocess
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/'突出部战局修订稿/制作工程'
CORE = HERE.parent/'制作工程'
NE = HERE.parent/'东欧全局推进试剪/自然地理.json.gz'
FPS, STEP, LENGTH = 30, 6, 36
CLOSE, SHRINK, CLEAR = 17.0, 25.6, 32.0
W,H = 1304,832
X,Y = 42,151
def assignment(file,key):
    return next(n.value for n in ast.parse(file.read_text(encoding='utf8')).body if isinstance(n,ast.Assign)
                and any(getattr(t,'id',None)==key for t in n.targets))
def value(file,key):return ast.literal_eval(assignment(file,key))
palette=ast.literal_eval(assignment(CORE/'eastmap.py','PALETTE').args[0])
indices=next([t.id for t in n.targets[0].elts] for n in ast.parse((CORE/'eastmap.py').read_text(encoding='utf8')).body
             if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Tuple) and n.targets[0].elts[0].id=='FREE')
SOV=tuple(palette[indices.index('MIL')]); GER=tuple(palette[indices.index('MOS')])
WARM=(248,164,122)  # battle_screen.py, original local contact ink
WATER=(14,31,38); RIVER=value(CORE/'eastmap.py','RIVER_INK')
L,B,R,T=value(BASE/'don_front.py','BOUNDS')
TOWN=value(BASE/'don_front.py','FROLOVO')
INK='#e1e9da'; DIM='#9ab1ab'; SEA='#94c8bd'; GOLD='#f3c995'; BG='#0b191d'
cv2.setNumThreads(1)

def xy(lon,lat):return (np.asarray(lon)-L)/(R-L)*(W-1),(T-np.asarray(lat))/(T-B)*(H-1)
TX,TY=map(round,xy(*TOWN))
@lru_cache(None)
def font(size,style='normal'):
    face={'normal':'msyh.ttc','bold':'msyhbd.ttc','mono':'consola.ttf'}[style]
    return ImageFont.truetype(str(Path(os.environ['WINDIR'])/'Fonts'/face),size)
def text(dr,at,s,size,fill=INK,style='normal',anchor='lt'):
    dr.text(at,s,font=font(size,style),fill=fill,anchor=anchor)
def wrap(dr,at,words,size,width,ink=INK):
    x,y=at;line=''
    for c in words:
        if line and font(size).getlength(line+c)>width:
            text(dr,(x,y),line,size,ink);y+=size+12;line=''
        line+=c
    if line:text(dr,(x,y),line,size,ink)

def smooth(a,b,x):
    v=np.clip((x-a)/(b-a),0,1);return v*v*(3-2*v)

class Don:
    def __init__(self):
        yy,xx=np.indices((H,W),dtype='f4');self.u=x=xx/(W-1);self.v=y=yy/(H-1)
        # The shape is an editorial reconstruction, not a survey of unit positions.
        v=y+.019*np.sin(16*x+2*y)+.009*np.sin(33*x-8*y)+.004*np.sin(65*x+20*y)
        w=PchipInterpolator([0,.24,.255,.295,.365,.44,.53,.605,.67,.73,.82,1.06],
                            [0,0,.047,.104,.159,.179,.165,.140,.143,.171,.23,.45])(v.clip(0,1.06))
        mid=.533+.023*np.sin(v*14)+.018*np.sin(v*27)+.025*(v-.6)
        rough=.005*np.sin(y*82+x*7)+.003*np.sin(146*y+15*x)
        self.left=mid-w+rough;self.right=mid+w+rough*.7
        self.tip=(v>.24)&(w>.0001)
        # Two independently moving indentations deform the silhouette; their first
        # disconnection is solved on the actual pixel mask, at this output size.
        self.west=.198*np.exp(-((v-(.662+.011*np.sin(x*11)))/.067)**2)
        self.east=.179*np.exp(-((v-(.680+.016*np.sin(x*13)))/.078)**2)
        self.rear=.783+.048*np.sin(7*x-.4)+.023*np.sin(19*x+2)+rough
        self.south=(H-18,int(.53*W))
        low,high=0.,1.16
        assert self.probe(self.raw(low))[0] and not self.probe(self.raw(high))[0]
        for _ in range(23):
            mid=(low+high)/2
            if self.probe(self.raw(mid))[0]:low=mid
            else:high=mid
        # Give the first closed step a readable width; until the prior step the
        # corridor is deliberately still visible after H.264 compression.
        self.cut=min(high+.045,1.16)
        connected,pocket=self.probe(self.raw(self.cut))
        assert not connected and pocket[TY,TX]
        self.pocket=pocket
        self.outside=self.raw(self.cut)&~pocket
        self.first_y=(np.argmax(self.outside,axis=0)/(H-1)).astype('f4')
        inside=cv2.distanceTransform(pocket.astype('u1'),cv2.DIST_L2,5)
        to_city=np.maximum(0,np.hypot(xx-TX,yy-TY)-16.)
        self.survive=np.divide(inside,inside+.55*to_city,out=np.zeros_like(inside),where=pocket)
        self.ink=self.base_geography(xx,yy)
        self.labels=self.city_labels()
        self.mini=None
    def raw(self,level):
        a,b=level,level**1.20
        salient=self.tip&(self.u>self.left+self.west*a)&(self.u<self.right-self.east*b)
        # Recession after the meeting also moves the outside front, independently of the pocket.
        outside=self.v>self.rear+.063*level
        return outside|salient
    def probe(self,mask):
        _,labs=cv2.connectedComponents(mask.astype('u1'),connectivity=8)
        tid=labs[TY,TX]
        return bool(tid and tid==labs[self.south]), (labs==tid if tid else np.zeros_like(mask))
    def state(self,t):
        if t<CLOSE:
            # A small asymmetric offset makes the two edges arrive at different times.
            q=np.interp(t,[0,2.2,6.6,9.2,12.6,15.8,CLOSE-.2,CLOSE],[0,0,.30,.53,.65,.78,.85,1])
            return self.raw(self.cut*q)
        span=float(np.interp(t,[CLOSE,CLOSE+1.8,SHRINK,CLEAR],[0,0,.59,1]))
        # Move only the existing outside mask; a separate clock erodes the enclosed area.
        line=self.first_y+span**(1.12+.35*np.sin(self.u*9))*(self.rear+.124-self.first_y)
        base=self.outside.copy() if span==0 else self.outside&(self.v>=line)
        remain=self.pocket&(self.survive>np.interp(span,[0,.59,1],[0,.43,.955]))
        base[self.pocket]=remain[self.pocket] if t<CLEAR else False
        return base
    def base_geography(self,xx,yy):
        self.rivers=np.zeros((H,W),'u1');self.lakes=np.zeros_like(self.rivers)
        with gzip.open(NE,'rt',encoding='utf8') as f:g=json.load(f)
        def geom(o,layer):
            typ=o['type']; coords=o.get('coordinates')
            if typ.startswith('Multi'):
                for coords0 in coords:geom(dict(type=typ[5:],coordinates=coords0),layer)
            elif typ=='GeometryCollection':
                for z in o['geometries']:geom(z,layer)
            elif typ in ('LineString','Polygon'):
                lines=[coords] if typ=='LineString' else coords
                for j,line in enumerate(lines):
                    pts=np.asarray(line)
                    if pts[:,0].max()<L or pts[:,0].min()>R or pts[:,1].max()<B or pts[:,1].min()>T:continue
                    a=np.rint(np.column_stack(xy(*pts[:,:2].T))*16).astype('i4')
                    if typ=='LineString':cv2.polylines(layer,[a],False,155,2,cv2.LINE_AA,4)
                    else:cv2.fillPoly(layer,[a],255 if j==0 else 0,lineType=cv2.LINE_AA,shift=4)
        for layer,dest in [('rivers_lake_centerlines',self.rivers),('lakes',self.lakes)]:
            for _,o in g[layer]:geom(o,dest)
        with gzip.open(HERE/'中顿河自然河系.json.gz','rt',encoding='utf8') as f:
            for o in json.load(f):geom(o,self.rivers)
        relief=2.2*np.sin(xx*.017+yy*.021)+1.8*np.sin(xx*.033-yy*.029)+1.3*np.cos(xx*.008+yy*.012)
        grid=((xx.astype(int)%160==0)|(yy.astype(int)%140==0))*5
        return np.rint(relief+grid-1.5*(yy.astype(int)%4==0)).astype('i2')
    def city_labels(self):
        im=Image.new('RGBA',(W,H));d=ImageDraw.Draw(im)
        for label,lo,la in [('米哈伊洛夫卡',43.24,50.07),('卡梅申',45.41,50.08)]:
            x,y=map(round,xy(lo,la));d.ellipse((x-2,y-2,x+2,y+2),fill='#d8dccc')
            d.text((x+8,y-4),label,font=font(16),anchor='lm',fill='#cbd2c7',stroke_width=1,stroke_fill='#273033')
        d.ellipse((TX-5,TY-5,TX+5,TY+5),outline='#f8e5bf',width=2)
        d.ellipse((TX-2,TY-2,TX+2,TY+2),fill='#f8e5bf')
        d.text((TX+12,TY-11),'弗罗洛沃',font=font(24,'bold'),anchor='ls',fill='#fae7c4',stroke_width=2,stroke_fill='#323537')
        return im
    def paint(self,g,prev,labels=True):
        colors=np.array([SOV,GER,WARM],dtype='i2')
        ids=g.astype('u1');ids[prev&~g]=2
        rgb=np.clip(colors[ids]+self.ink[...,None],0,255).astype('u1')
        edge=cv2.morphologyEx(g.astype('u1'),cv2.MORPH_GRADIENT,np.ones((2,2),'u1'))!=0
        rgb[edge]=.52*rgb[edge]+.48*np.array(WARM)
        for a,ink in [(self.lakes,WATER),(self.rivers,RIVER)]:
            hit=a>0;alpha=a[hit,None].astype('f4')/255*.76;rgb[hit]=rgb[hit]*(1-alpha)+np.array(ink)*alpha
        img=Image.fromarray(rgb)
        if labels:img.paste(self.labels,mask=self.labels.getchannel('A'))
        return img

DATES=['1977.01.22','1977.02.03','1977.02.16','1977.02.23','1977.02.27']
AT=[0,9.2,CLOSE,SHRINK,CLEAR]
HEAD=['突出部仍与南方相连','南口收窄','城南合围','守区缩小','守军投降']
BRIEF=['德军仍固守弗罗洛沃。突出部向北伸出，南面尚与后方相连。',
       '两侧前沿相继内移。弗罗洛沃以南的通道越来越窄，但尚未断开。',
       '部分德军已向南撤出。城内仍由德军控制，但已与城外失去联系。',
       '外线继续移动。被围部队退向弗罗洛沃，城区仍未易手。',
       '城内残部停止抵抗。弗罗洛沃转由苏方控制。']
def reports():
    with (BASE/'剪辑表.tsv').open(encoding='utf8') as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    return {r['date']:r['text'] for r in rows if r['view']=='don' and r['date'] in DATES and r['date']!='1977.02.03'}
def stamp(t):
    dates=[date.fromisoformat(x.replace('.','-')) for x in DATES];start=dates[0]
    marks=[0,2.2,9.2,10.2,CLOSE,19.0,SHRINK,26.8,CLEAR,LENGTH]
    n=np.floor(np.interp(t,marks,np.repeat([(x-start).days for x in dates],2))+1e-6)
    return (start+timedelta(days=int(n))).strftime('%Y.%m.%d')
def compose(chart,g,prev,t,news):
    idx=min(4,int(np.searchsorted(AT,t,side='right')-1));im=Image.new('RGB',(1920,1080),BG);d=ImageDraw.Draw(im)
    text(d,(42,28),'伏 尔 加 回 声',35,'#dae9dd','bold');text(d,(45,83),'VOLGA ECHO    /    ARCHIVE SERIES',15,SEA,'mono')
    d.line((363,28,363,108),fill='#466367')
    text(d,(398,25),'弗罗洛沃',51,'#eee7d6','bold');text(d,(401,91),'中顿河战局     /     一九七七年冬',20,DIM)
    text(d,(1878,53),'战 地 档 案     /     02',20,SEA,'normal','rt')
    im.paste(chart.paint(g,prev),(X,Y));d.rectangle((X-1,Y-1,X+W,Y+H),outline='#608681',width=1)
    for x,y,a,b in [(X,Y,1,1),(X+W,Y,-1,1),(X,Y+H,1,-1),(X+W,Y+H,-1,-1)]:
        d.line((x,y,x+a*20,y),fill='#c2cec0',width=2);d.line((x,y,x,y+b*20),fill='#c2cec0',width=2)
    d.rectangle((X+17,Y+17,X+243,Y+55),fill='#15272a')
    text(d,(X+30,Y+26),'中顿河  /  局部态势',18,'#a9c9bb')
    l,r=1387,1876
    def rule(y):d.line((l,y,r,y),fill='#395558')
    text(d,(l,153),'编 年   /   CHRONOLOGY',16,SEA);text(d,(l,187),stamp(t),53,INK,'mono');rule(265)
    text(d,(l,291),'战况',17,SEA);text(d,(l,327),HEAD[idx],34,'#f0dfc5','bold');wrap(d,(l,389),BRIEF[idx],21,462)
    rule(502);text(d,(l,526),'中顿河电讯',17,SEA)
    # The local visual beat on Feb 3 has no separate Don dispatch; keep the last actual one.
    key=max(k for k in news if k<=stamp(t))
    text(d,(r,529),key,17,DIM,'mono','rt');wrap(d,(l,574),news[key],22,465)
    rule(693);text(d,(l,717),'开场对照',17,SEA);text(d,(r,719),'1977.01.22',16,DIM,'mono','rt')
    if chart.mini is None:
        first=chart.state(0);small=chart.paint(first,first,False)
        chart.mini=small.resize((268,171),Image.Resampling.LANCZOS)
        sd=ImageDraw.Draw(chart.mini);mx=round(TX/W*268);my=round(TY/H*171)
        sd.ellipse((mx-2,my-2,mx+2,my+2),fill='#ffefd5')
    im.paste(chart.mini,(l,761));d.rectangle((l,761,l+268,932),outline='#6c8481')
    for i,(rgb,name) in enumerate([(SOV,'苏方控制'),(GER,'德方控制'),(WARM,'新易手区域')]):
        yy=778+i*51;d.rectangle((l+294,yy,l+319,yy+16),fill=rgb,outline='#92aaa3');text(d,(l+333,yy-2),name,17,INK)
    d.line((42,1011,1876,1011),fill='#3d595b')
    text(d,(43,1031),'架空战史   /   中顿河战报',17,DIM)
    text(d,(1876,1031),'分期战线示意     /     地理底图  NATURAL EARTH',15,DIM,'normal','rt')
    return im

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--still',type=float)
    args=ap.parse_args();out=args.output.resolve()
    if out.exists():ap.error('请选择新的输出文件')
    out.parent.mkdir(parents=True,exist_ok=True);don=Don();news=reports()
    if args.still is not None:
        t=args.still;compose(don,don.state(t),don.state(max(0,t-.2)),t,news).save(out);return
    audio=next((HERE.parent/'莫斯科逐街区试剪').glob('*1080p60.mp4'))
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest=Path(tmp)/'preview.mp4'
        cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r',str(FPS),'-i','pipe:0','-ss','12','-i',str(audio),'-map','0:v','-map','1:a:0','-t',str(LENGTH),'-vf','scale=out_color_matrix=bt709,format=yuv420p','-c:v','h264_nvenc','-preset','p5','-rc','vbr','-cq','16','-b:v','0','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-bsf:v','h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1','-c:a','aac','-b:a','192k','-af',f'afade=in:d=.6,afade=out:st={LENGTH-1.25}:d=1.25'.replace('d=.6','d=0.6'),'-movflags','+faststart',str(dest)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
            prev=don.state(0)
            try:
                for i in range(0,FPS*LENGTH,STEP):
                    t=i/FPS;g=don.state(t);raw=compose(don,g,prev,t,news).tobytes();prev=g
                    for _ in range(STEP):enc.stdin.write(raw)
                enc.stdin.close()
                if enc.wait():raise RuntimeError('NVENC 编码失败')
            except BaseException:enc.kill();raise
        dest.rename(out)
    print(out)
if __name__=='__main__':main()
