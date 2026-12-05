"""东欧战局 / 1975 夏秋。30 fps 载体，每 6 帧发布一次地图状态。"""
import argparse, ast, csv, gzip, json, math, os, subprocess, sys
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2, imageio_ffmpeg, numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
CORE = HERE.parent/'制作工程'
sys.path.insert(0,str(CORE))
from campaign_front import MOSCOW_LATITUDES, MOSCOW_LIMITS
from peripheral_north import LATITUDES as NL, STAGES as NS
from peripheral_south import _DELTA_EAST

def literal(file,name):
    return next(ast.literal_eval(n.value) for n in ast.parse(file.read_text(encoding='utf8')).body
                if isinstance(n,ast.Assign) and any(getattr(t,'id','')==name for t in n.targets))

CITIES=literal(CORE/'eastmap.py','CITIES')
INITIAL=sorted(literal(CORE/'eastmap.py','MOS_EAST'),key=lambda p:p[1])
FIN=sorted(literal(CORE/'eastmap.py','FIN_EAST'),key=lambda p:p[1])
W,H=1344,876
X,Y=32,128
FPS,STEP,SECONDS=30,6,28
BEG=date(1975,7,14)
def day(s): return (date.fromisoformat(s.replace('.','-'))-BEG).days
KEYS=['1975.07.14','1975.07.19','1975.08.02','1975.08.23','1975.09.10','1975.10.03','1975.10.14']
K=np.array([day(s) for s in KEYS])
TIMES=[0,1.4,2.8,3.6,6.8,7.8,11.8,12.4,15.8,17,22.2,23.2,25.8,28]
DAYS=np.repeat(K,2)
SEA=(12,27,37); OTHER=(41,58,61); WEST=(38,48,83); EAST=(100,46,54)
GAIN=(247,70,69); BACK=(74,148,249); INK='#deede6'; TEAL='#86c5b9'; DIM='#84a1a6'
FONTDIR=Path(os.environ['WINDIR'])/'Fonts'
@lru_cache(None)
def font(n,kind='regular'):
    return ImageFont.truetype(str(FONTDIR/{'regular':'msyh.ttc','bold':'msyhbd.ttc','mono':'consola.ttf'}[kind]),n)

# Spherical Lambert conformal conic. Both geography and the inverse pixel grid use it.
N=math.sin(math.radians(54)); R=6371.; L0=np.radians(34.5); P0=np.radians(54)
F=math.cos(P0)*math.tan(math.pi/4+P0/2)**N/N; R0=R*F/math.tan(math.pi/4+P0/2)**N
SCALE=2.37
def project(lon,lat):
    p=np.radians(lat); t=N*(np.radians(lon)-L0); rho=R*F/np.tan(np.pi/4+p/2)**N
    return W/2+rho*np.sin(t)/SCALE,H/2-(R0-rho*np.cos(t))/SCALE
def coords(points):
    v=np.array(points);return np.rint(np.column_stack(project(v[:,0],v[:,1]))*16).astype('i4')
def geom(dst,g,val):
    typ=g['type'];v=g.get('coordinates')
    if typ=='Polygon':
        cv2.fillPoly(dst,[coords(v[0])],val,shift=4)
        for hole in v[1:]: cv2.fillPoly(dst,[coords(hole)],0,shift=4)
    elif typ=='LineString':cv2.polylines(dst,[coords(v)],False,val,1,cv2.LINE_AA,4)
    elif typ in ('MultiPolygon','MultiLineString'):
        for sub in v:geom(dst,{'type':typ[5:],'coordinates':sub},val)
    elif typ=='GeometryCollection':
        for sub in g['geometries']:geom(dst,sub,val)

def smooth(x,a,b):
    p=np.clip((x-a)/(b-a),0,1);return p*p*(3-2*p)

class Plate:
    def __init__(self):
        with gzip.open(HERE/'自然地理.json.gz','rt',encoding='utf8') as f:g=json.load(f)
        iso=np.zeros((H,W),'u1')
        # Only two belligerent fills; geography outside the featured theatre is subdued.
        for key,shape in g['admin_0_countries']:
            group=2 if key in ('RUS','KAZ') else 3 if key in ('BLR','UKR','EST','LVA','LTU','POL','DEU','CZE','AUT','AZE','GEO') else 1
            geom(iso,shape,group)
        lakes=np.zeros_like(iso); rivers=np.zeros_like(iso)
        for _,shape in g['lakes']:geom(lakes,shape,255)
        for _,shape in g['rivers_lake_centerlines']:geom(rivers,shape,135)
        iso[lakes>0]=0
        yy,xx=np.indices((H,W),'f4'); u=(xx-W/2)*SCALE; v=R0+(yy-H/2)*SCALE
        self.lon=np.degrees(L0+np.arctan2(u,v)/N); self.lat=np.degrees(2*np.arctan((R*F/np.hypot(u,v))**(1/N))-np.pi/2)
        self.iso=iso; self.land=iso>0
        flon=np.interp(self.lat,[p[1] for p in FIN],[p[0] for p in FIN])
        self.iso[(self.iso==2)&(self.lat>60.4)&(self.lon<flon)]=1
        self.axis=np.linspace(39,72,5000)
        # Resolve the dated front profiles at the dispatch cities, which change hands
        # on the report date, not several interpolated days earlier.
        a=self.axis
        opening=np.interp(a,[39,44,46.3,47.5,49,50]+[p[1] for p in INITIAL if p[1]>50],
                            [50.3,50.4,49.15,49.30,48.45,47]+[p[0] for p in INITIAL if p[1]>50])
        def prof(lat,row):
            return PchipInterpolator(lat,row)(np.clip(a,lat[0],lat[-1]))
        def weight(lo,hi,over):return smooth(a,lo,lo+over)*(1-smooth(a,hi-over,hi))
        opening+=weight(50.1,53.3,.85)*1.55
        opening-=weight(57.8,62.3,.85)*np.maximum(0,opening-prof(NL,NS[KEYS[1]][0])-.55)
        self.edges=[]
        for k,s in enumerate(KEYS):
            line=opening.copy()
            if k:
                cw=weight(53.4,58.3,.45); nw=weight(56.6,61.75,1.1)
                centre=prof(MOSCOW_LATITUDES,MOSCOW_LIMITS[s]); start=prof(NL,NS[KEYS[1]][0]); end=prof(NL,NS[KEYS[-1]][0])
                phase=np.clip((K[k]-K[1])/(K[-1]-K[1]),0,1)
                north=np.minimum(opening,start+(end-start)*phase)
                line=(1-cw)*line+cw*np.minimum(line,centre)
                line=np.minimum(line,(1-nw)*opening+nw*north)
                # The southern campaigns remain on the eastern side of the delta in this excerpt.
                delta_w=weight(45.95,47.55,.45)
                line-=delta_w*np.interp(K[k],[5,49,92],[.08,.69,.70])
                line-=weight(48.3,53.6,1.1)*np.interp(K[k],[5,11,92],[.03,.39,.51])
            self.edges.append(line)
        self.edges=np.array(self.edges)
        self.latidx=np.clip(np.rint((self.lat-a[0])/(a[-1]-a[0])*(len(a)-1)),0,len(a)-1).astype('i4')
        # The displayed line changes in adjacent patches, not one synchronized sweep.
        # Days between script poses are illustrative; every dated key has zero delay.
        zone=np.floor(self.lat*1.9 + .49*np.sin(self.lon*2.3+self.lat*.6)+.24*np.sin(self.lat*5.)).astype('i4')
        self.zone=(zone*5)%7
        self.lookup=self.latidx+self.zone*len(a)
        self.warp=.039*np.sin(self.lat*10.8+self.lon*2.7)+.034*np.sin(self.lat*25-self.lon*3.1)+.028*np.cos(self.lon*14+self.lat*8)
        self.delta=np.zeros_like(iso);cv2.fillPoly(self.delta,[coords(_DELTA_EAST)],1,shift=4)
        self.southern_arrival=np.clip((49.58-self.lon+.2*(self.lat-46.8))/.95,0,1)*43+6
        self.geo=np.zeros((H,W),'f4')
        self.geo+=np.where(self.land,rivers/255.*23,0)
        internal=np.zeros_like(iso)
        for name in ['MOS_SOUTH','OST_EAST']:
            cv2.polylines(internal,[coords(literal(CORE/'eastmap.py',name))],False,110,1,cv2.LINE_AA,4)
        self.geo+=np.where(self.land,internal/255.*23,0)
        coast=cv2.morphologyEx(self.land.astype('u1'),cv2.MORPH_GRADIENT,np.ones((2,2),'u1'))
        self.geo+=coast*36
        grid=np.minimum(np.abs((self.lon+2.5)%5-2.5)*.59,np.abs((self.lat+2.5)%5-2.5))
        self.geo+=np.clip(1-grid/.024,0,1)*7
        self.geo+=((yy.astype('i4')%4==0)*-2.4 + 1.3*np.cos(xx*.011+yy*.007))
        self.geo=np.rint(self.geo).astype('i2')
        self.labels=Image.new('RGBA',(W,H));self.fixed_labels()
    def line(self,d):
        j=min(len(K)-2,max(0,np.searchsorted(K,d,side='right')-1))
        t=np.clip((d-K[j])/(K[j+1]-K[j]),0,1)
        line=(1-t)*self.edges[j]+t*self.edges[j+1]
        if KEYS[j]=='1975.08.23' and d<day('1975.09.10'):
            # Hold the central reversal until the corresponding German counterattack dispatch.
            line=np.where((self.axis>55.7)&(self.axis<57.9),np.minimum(line,self.edges[j]),line)
        # Two short, local corrections align the crossing of the city centre with the script.
        for key,target,slope,spread in [('vladimir','1975.08.02',.048,.15),('kalinin','1975.10.03',.045,.21)]:
            _,lon,lat,*_=CITIES[key]; offs=d-day(target)
            if abs(offs)<9:
                at=np.interp(lat,self.axis,line)
                correction=(lon-.09-np.clip(offs,-8,8)*slope-at)*(1-smooth(abs(offs),3,9))
                line+=correction*np.exp(-((self.axis-lat)/spread)**2)
        return line
    def owner(self,d):
        past=int(K[np.searchsorted(K,d,side='right')-1])
        days=[max(past,int(d)-(int(d)-z)%7) for z in range(7)]
        lines=np.concatenate([self.line(u) for u in days]).astype('f4')
        red=(self.lon+self.warp>=lines[self.lookup])|((self.delta!=0)&(np.take(days,self.zone)>=self.southern_arrival))
        # City pixels stay on their original side up to the explicitly dated exchange.
        for key,dt in [('vladimir','1975.08.02'),('kalinin','1975.10.03')]:
            _,lon,lat,*_=CITIES[key];x,y=map(round,project(lon,lat))
            red[y-1:y+2,x-1:x+2]=d>=day(dt)
        return np.where(self.iso==2,np.where(red,3,2),np.where(self.iso==3,2,self.iso)).astype('u1')
    def fixed_labels(self):
        dr=ImageDraw.Draw(self.labels)
        for txt,lon,lat in [('波 罗 的 海',19.7,57.3),('黑　海',31.4,45.55),('里 海',51,44.1)]:
            x,y=project(lon,lat)
            if 22<y<H-16:dr.text((x,y),txt,font=font(19),anchor='mm',fill='#68959c')
        for key in ['warsaw','riga','minsk','kyiv','rostov','gorky','astrakhan','tikhvin','leningrad','moscow','vladimir','kalinin','smolensk','bucharest','saratov']:
            name,lon,lat,*_=CITIES[key]; x,y=project(lon,lat)
            if not(22<x<W-75 and 18<y<H-20):continue
            if key=='leningrad':name='圣彼得堡'
            focus=key in ('kalinin','vladimir','moscow','leningrad','tikhvin')
            ink='#f8e0aa' if focus else '#bfd1cb'
            r=3.8 if focus else 2.6
            dr.ellipse((x-r,y-r,x+r,y+r),fill=ink,outline='#101d24',width=1)
            dx,dy,anc={'moscow':(-7,12,'rt'),'kalinin':(-6,-4,'rs'),'tikhvin':(7,-7,'ls'),'leningrad':(-8,0,'rm'),'vladimir':(9,4,'lm'),'gorky':(10,-6,'ls')}.get(key,(7,1,'lm'))
            dr.text((x+dx,y+dy),name,font=font(19 if focus else 16,'bold' if focus else 'regular'),anchor=anc,fill=ink,stroke_width=2,stroke_fill='#19232e')
    def draw(self,own,prev):
        p=np.array([SEA,OTHER,WEST,EAST,GAIN,BACK],dtype='i2')
        c=own.copy();c[(own==3)&(prev==2)]=4;c[(own==2)&(prev==3)]=5
        im=Image.fromarray(np.clip(p[c]+self.geo[:,:,None],0,255).astype('u1'))
        im.paste(self.labels,mask=self.labels.getchannel('A'));return im

TITLES=['苏德开战','三线战事展开','弗拉基米尔易手','德方增援中线','加里宁城东反击','加里宁易手','圣彼得堡东郊']
SHORT=['苏德谈判破裂，东线开战。','北部、中部与下伏尔加同时出现战报。','弗拉基米尔转入苏方控制。','莫斯科与加里宁得到增援。','德军在加里宁城东反击。','苏军进入加里宁，德军西撤。','北线推进至圣彼得堡东郊。']
def read_dispatches():
    with (HERE.parent/'突出部战局修订稿/制作工程/剪辑表.tsv').open(encoding='utf8') as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    return [[r['text'] for r in rows if r['date']==d] for d in KEYS]
def text(draw,xy,s,n,fill=INK,kind='regular',anchor='lt'):
    draw.text(xy,s,font=font(n,kind),fill=fill,anchor=anchor)
def wrap(dr,x,y,s,n,width):
    line=''
    for ch in s:
        if line and font(n).getlength(line+ch)>width:
            text(dr,(x,y),line,n);line='';y+=n+12
        line+=ch
    if line:text(dr,(x,y),line,n);y+=n+12
    return y

def compose(plate,own,prev,d,reports):
    dt=BEG+timedelta(days=int(d)); j=np.searchsorted(K,d,side='right')-1
    img=Image.new('RGB',(1920,1080),'#0b171e');dr=ImageDraw.Draw(img)
    text(dr,(34,22),'伏 尔 加 回 声',38,'#e7eee3','bold');text(dr,(36,80),'VOLGA ECHO   /   EASTERN THEATRE',16,TEAL,'mono')
    dr.line((336,29,336,89),fill='#315156')
    text(dr,(366,27),'东欧战局',36);text(dr,(368,81),'一九七五年夏秋  /  战地档案 01',16,DIM)
    text(dr,(1884,46),'局 势 记 录    /    01',20,TEAL,'regular','rt')
    img.paste(plate.draw(own,prev),(X,Y));dr.rectangle((X-1,Y-1,X+W,Y+H),outline='#53797c')
    for x,y,ex,ey in [(X,Y,1,1),(X+W,Y,-1,1),(X,Y+H,1,-1),(X+W,Y+H,-1,-1)]:
        dr.line((x,y,x+ex*21,y),fill='#b0c9b9',width=2);dr.line((x,y,x,y+ey*21),fill='#b0c9b9',width=2)
    dr.rectangle((X+12,Y+12,X+190,Y+45),fill='#15272c');text(dr,(X+24,Y+20),'东线  /  全域态势',16,TEAL)
    # The short bar gives the visual scale near the central parallel.
    bx,by=X+24,Y+H-30;span=round(250/SCALE)
    dr.rectangle((bx-9,by-22,bx+span+10,by+8),fill='#14252b')
    dr.line((bx,by,bx+span,by),fill='#a3bdb3',width=2);text(dr,(bx,by-18),'250 km',14,INK,'mono')
    l,r=1412,1884
    def rule(y):dr.line((l,y,r,y),fill='#395358',width=1)
    text(dr,(l,132),'编 年  /  CHRONOLOGY',17,TEAL);text(dr,(l,166),dt.strftime('%Y.%m.%d'),55,INK,'mono');rule(246)
    text(dr,(l,271),'战 地 电 讯',17,TEAL);text(dr,(l,315),TITLES[j],33,'#f1e4ce','bold')
    yy=378
    for row in reports[j]:
        yy=wrap(dr,l,yy,row,22,467)+10
    rule(565);text(dr,(l,588),'最近记录',19,TEAL);yy=634
    for h in range(j,max(-1,j-3),-1):
        text(dr,(l,yy),KEYS[h][5:],18,'#e8c38f' if h==j else DIM,'mono')
        text(dr,(l+87,yy-1),SHORT[h],17,INK if h==j else DIM);yy+=43
    rule(797);text(dr,(l,820),'控制区',18,TEAL)
    for i,(col,name) in enumerate([(EAST,'苏方控制'),(WEST,'德方控制'),(GAIN,'苏方新占'),(BACK,'德方新占')]):
        xx=l+i%2*238; yy=867+(i//2)*51
        dr.rectangle((xx,yy,xx+32,yy+19),fill=col,outline='#708384');text(dr,(xx+48,yy-1),name,18)
    dr.line((32,1025,1884,1025),fill='#385259')
    text(dr,(34,1043),'架空战史   /   1975.07 — 1975.10',17,DIM)
    text(dr,(1884,1043),'自然地理  NATURAL EARTH     /     战役分期示意',15,DIM,'regular','rt')
    return img

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--still',type=float);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();out=args.output.resolve()
    if out.exists():ap.error('输出文件已经存在')
    out.parent.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(1)
    p=Plate(); reports=read_dispatches()
    @lru_cache(maxsize=4)
    def state(d):return p.owner(d)
    def at(i):return int(np.floor(np.interp(max(0,i)/FPS,TIMES,DAYS)+1.e-7))
    def render(i):return compose(p,state(at(i)),state(at(i-STEP)),at(i),reports)
    if args.still is not None:
        render(round(args.still*FPS/STEP)*STEP).save(out);return
    sound=next((HERE.parent/'莫斯科逐街区试剪').glob('*1080p60.mp4'))
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'render.mp4'
        cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','30','-i','pipe:0','-i',str(sound),'-map','0:v:0','-map','1:a:0','-t',str(SECONDS),'-vf','scale=out_color_matrix=bt709,format=yuv420p','-c:v','h264_nvenc','-preset','p5','-rc','vbr','-cq','16','-b:v','0','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-c:a','aac','-b:a','192k','-af',f'afade=in:d=0.5,afade=out:st={SECONDS-1.3}:d=1.3','-movflags','+faststart',str(stage)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
            try:
                for i in range(0,SECONDS*FPS,STEP):
                    raw=render(i).tobytes()
                    for _ in range(STEP):enc.stdin.write(raw)
                enc.stdin.close()
                if enc.wait():raise RuntimeError('编码失败')
            except BaseException:enc.kill();raise
        stage.rename(out)
    print(out)
if __name__=='__main__':main()
