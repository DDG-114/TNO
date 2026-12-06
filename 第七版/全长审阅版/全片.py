"""Windows full-length viewing print. The released cut and campaign clocks drive all shots."""
import argparse, ast, gzip, json, shutil, subprocess, sys, tempfile
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
import cv2, numpy as np, imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont, ImageOps
from 底图 import make, e, HERE, CORE

BASE=HERE.parent/'突出部战局修订稿/制作工程'
TMP=tempfile.TemporaryDirectory(prefix='volga-review-')
# film6 locates its project root by the archive directory. Provide the marker in a
# disposable workspace; its beat list, projection and dispatch logic stay untouched.
root=Path(TMP.name); staged=root/'第七版/制作工程';staged.mkdir(parents=True)
(root/'素材库/档案影像/伏尔加回声').mkdir(parents=True)
for name in ('film6.py','screenplay-full-front.md'): shutil.copyfile(CORE/name,staged/name)
sys.path[:0]=[str(staged),str(BASE),str(CORE)]
import film6
import 生成视频 as cut
import battle_screen as bs
import war_entry
import north_atlantic_revision as atl
from north_atlantic import ROCKALL, crop_relief

W,H=1600,900
MW,MH=1080,728
MX,MY=25,110
RX,RW=1138,430
BG='#0b191d'; PANEL='#101f23'; INK='#e6ecdf';SOFT='#a4b8b0'
TEAL='#9cd0c2';GOLD='#e9bd8e'; LINE='#375155'; MUTED='#89a39f'
FPS=5
END=cut.TOTAL//cut.FPS
START=[x//cut.FPS for x in cut.STARTS]
CH=tuple(n for n,_ in cut.CHAPTERS)
CH_START=np.cumsum([0]+[s for n,s in cut.CHAPTERS]).tolist()
SHORT=['三线开战','莫斯科','祖布佐夫','乌克兰','黑海与波兰','最后通牒','停火']
NAMES={'auto':'东欧全局','moscow':'莫斯科 · 城区','don':'中顿河 · 弗罗洛沃','rockall':'北大西洋 · 罗科尔海台','white_house':'华盛顿 · 白宫电讯','zubtsov':'祖布佐夫 · 伏尔加河上游','west':'西部战区','kuban':'黑海 · 库班','volhynia':'沃里尼亚','belarus':'白俄罗斯','kyiv':'第聂伯河 · 基辅','kharkiv_voronezh':'哈尔科夫与沃罗涅日','final':'东欧 · 战后边界'}
FONTS=Path('C:/Windows/Fonts')
@lru_cache(None)
def face(n,k): return ImageFont.truetype(str(FONTS/({'h':'msyhbd.ttc','r':'msyh.ttc','m':'consola.ttf','s':'simsun.ttc'}[k])),n)
def tx(d,xy,s,n,colour=INK,k='r',anchor='lt',**kw):
    d.text(xy,s,font=face(n,k),fill=colour,anchor=anchor,**kw)
def rule(d,y,l=RX,r=RX+RW):d.line((l,y,r,y),fill=LINE,width=1)
def wrap(d,x,y,s,n,w,k='r',colour=INK,line=1.56):
    import re
    words=re.findall(r'[A-Za-zА-Яа-я0-9]+(?:[-.][A-Za-zА-Яа-я0-9]+)*|.',s)
    buf=''
    for word in words:
        if buf and face(n,k).getlength(buf+word)>w and word not in '。，、；：！？）》」】':
            tx(d,(x,y),buf,n,colour,k);y+=int(n*line);buf=word.lstrip()
        else:buf+=word
    if buf:tx(d,(x,y),buf,n,colour,k);y+=int(n*line)
    return y
def stamp(n):return '%02d:%02d'%divmod(int(n),60)
def before(pts,x):return np.interp(x,[u for u,v in pts],[v for u,v in pts])
def mode(c,t):
    if c.chapter==2 and t>=105:return 'moscow'
    return c.view
class Footage:
    def __init__(self,folder,spec,clock):
        self.cap=cv2.VideoCapture(str(next((HERE.parent/folder).glob('*.mp4'))))
        if not self.cap.isOpened():raise RuntimeError(folder)
        self.spec,self.clock=spec,clock
        self.fr=self.cap.get(cv2.CAP_PROP_FPS);self.i=-1;self.last=None
    def at(self,t):
        target=int(before(self.clock,t)*self.fr)
        if self.i==target and self.last is not None:return self.last
        if self.i>target or target-self.i>90:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES,target);self.i=target-1
        while self.i<target:
            if not self.cap.grab():raise ValueError(('missing source frame',target,self.i))
            self.i+=1
        ok,img=self.cap.retrieve()
        if not ok:raise ValueError('source decode')
        x,y,w,h=self.spec
        a=Image.fromarray(cv2.cvtColor(img[y:y+h,x:x+w],cv2.COLOR_BGR2RGB))
        self.last=ImageOps.pad(a,(MW,MH),method=Image.Resampling.BILINEAR,color='#102025')
        return self.last

def coast_file(path):
    from shapely.geometry import box,shape,mapping
    area=box(-36,42,6,64)
    shapes=[shape(f['geometry']).intersection(area) for f in json.loads(path.read_text())['features']]
    rings=[r for p in shapes if not p.is_empty for r in e.geometry_parts(mapping(p),'Polygon')]
    data=json.dumps(rings,separators=(',',':')).encode()
    (HERE/'北大西洋海岸.json.gz').write_bytes(gzip.compress(data,mtime=0))

@lru_cache(None)
def atlantic_base():
    im=Image.new('RGB',(MW,MH),'#10252d');d=ImageDraw.Draw(im)
    west, north, xscale, yscale = -33, 62, 29.8, 53.8
    def xy(lon, lat):
        return (lon - west) * xscale, (north - lat) * yscale
    for k in range(-30,6,5):
        x,_=xy(k,55);d.line((x,0,x,MH),fill='#1b3941')
    for k in range(46,63,2):
        _,y=xy(-20,k);d.line((0,y,MW,y),fill='#1b3941')
    with gzip.open(HERE/'北大西洋海岸.json.gz', 'rt', encoding='utf-8') as coast:
        rings = [[[xy(*point[:2]) for point in ring] for ring in poly]
                 for poly in json.load(coast)]
    mask = Image.new('L', im.size)
    land = ImageDraw.Draw(mask)
    for outer, *holes in rings:
        land.polygon(outer, fill=255)
        for ring in holes:
            land.polygon(ring, fill=0)
    bounds = (west, north - MH / yscale, west + MW / xscale, north)
    relief = np.asarray(crop_relief(bounds, im.size), dtype='float32')
    shade = (relief - 190) * .24
    terrain = np.clip(shade[..., None] + (57, 77, 74), 0, 255).astype('uint8')
    im.paste(Image.fromarray(terrain), mask=mask)
    for poly in rings:
        for ring in poly:
            d.line(ring, fill=e.COAST_INK)
    for s,lon,lat in [('爱尔兰岛',-8.1,53.4),('大不列颠岛',-2.1,54.5)]:
        tx(d,xy(lon,lat),s,22,INK,'r','mm',stroke_width=2,stroke_fill='#263536')
    cx,cy=xy(*ROCKALL)
    d.ellipse((cx-2,cy-2,cx+2,cy+2),fill=GOLD)
    tx(d,(cx-12,cy),'罗科尔礁',24,GOLD,'h','rm')
    tx(d,(56,493),'N O R T H   A T L A N T I C',25,'#689399','m')
    tx(d,(57,532),'北 大 西 洋',36,'#9cbcb8','s')
    return im

def intl(c,m):
    if m=='rockall':
        im=atlantic_base().copy();d=ImageDraw.Draw(im)
        notice=atl.CUES[c.key]
        d.rectangle((28,594,MW-29,698),fill='#102127',outline=LINE)
        tx(d,(48,613),'海 务 电 讯   /   NORTH ATLANTIC',15,TEAL)
        tx(d,(48,648),notice.title,28,INK,'h')
        return im
    im=Image.new('RGB',(MW,MH),'#16272a');d=ImageDraw.Draw(im)
    for i in range(0,MH,7):d.line((0,i,MW,i),fill='#192b2c')
    d.rectangle((58,58,MW-58,MH-58),outline='#54675d',width=2)
    tx(d,(108,113),'WASHINGTON, D.C.',40,TEAL,'m')
    tx(d,(110,181),'白 宫 电 讯',52,INK,'s');d.line((111,269,MW-111,269),fill='#597068')
    wrap(d,113,321,c.text,32,840,'s',INK,1.75)
    tx(d,(112,590),'华盛顿',20,MUTED);tx(d,(MW-111,590),c.date,23,GOLD,'m','rt')
    return im

class Film:
    def __init__(self):
        self.a=make();film6.atlas=lambda:self.a
        # The authored Don pocket is carried by the dedicated local film.
        # Its 1436-wide topology test is not valid on the small overview raster.
        bs.SECTORS={'west':bs.west_front}
        bs.BOUNDS['zubtsov']=(33.92,55.90,36.27,57.09)
        bs.VIEW_CITIES['zubtsov']=('zubtsov','rzhev','kalinin')
        bs.WIDTH,bs.HEIGHT=680,458;bs.SCALE=1;bs.DRAW_SIZE=(680,458)
        with gzip.open(HERE.parent/'东欧全局推进试剪/自然地理.json.gz','rt',encoding='utf8') as f:g=json.load(f)
        ge={n:[{'geometry':v} for _,v in g[k]] for n,k in [('land','admin_0_countries'),('lakes','lakes'),('rivers','rivers_lake_centerlines')]}
        e.features=lambda p:ge[p.stem.split('10')[0]]
        self.films={'moscow':Footage('莫斯科逐街区试剪',(16,77,1436,968),[(105,0),(117,10),(132,35),(144,60),(153,63.8)]),
                    'don':Footage('弗罗洛沃局部试剪',(42,151,1304,832),[(387,0),(395,9.2),(408,17),(430,25.6),(437,32),(444,35.9)])}
        self.id=None;self.plate=None
    def ui(self,i,m):
        c=cut.CUES[i];ch=c.chapter
        im=Image.new('RGB',(W,H),BG);d=ImageDraw.Draw(im)
        d.rectangle((0,0,W,76),fill='#112328');d.rectangle((0,74,W,76),fill='#41605e')
        tx(d,(28,18),'伏尔加回声',40,INK,'h')
        tx(d,(260,28),'VOLGA ECHO',25,TEAL,'m')
        tx(d,(537,29),'第'+('一二三四五六七'[ch-1])+'章',20,GOLD)
        tx(d,(630,25),CH[ch-1],28,INK,'h')
        tx(d,(1569,32),'架空战史   /   1975—1978',17,SOFT,'r','rt')
        tx(d,(MX,84),'地图  /  '+NAMES[m],18,TEAL)
        d.rectangle((MX-1,MY-1,MX+MW,MY+MH),outline=LINE)
        d.rectangle((RX-16,MY-1,RX+RW+6,MY+MH),fill=PANEL,outline=LINE)
        tx(d,(RX,134),'战 役 电 讯',18,TEAL,'h')
        tx(d,(RX+RW-10,135),'%03d  /  %03d'%(i+1,len(cut.CUES)),20,MUTED,'m','rt')
        rule(d,177);tx(d,(RX,198),c.date,50,INK,'m');rule(d,264)
        y=wrap(d,RX+2,299,c.text,26,RW-14,'r',INK,1.64)
        rule(d,526)
        if m=='auto' or m=='final' or m=='white_house':
            if i:
                prev=cut.CUES[i-1]
                tx(d,(RX,553),'上一封电讯',17,TEAL,'h');tx(d,(RX+RW-12,552),prev.date,18,MUTED,'m','rt')
                wrap(d,RX,595,prev.text,20,RW-14,'r',SOFT,1.54)
            else:
                tx(d,(RX,555),'卷 首',17,TEAL,'h')
                wrap(d,RX,606,'从哈萨克加盟谈判，到战后最后一次领土交接。',23,RW-20,'s',INK,1.8)
        else:tx(d,(RX,549),'东欧全局   /   同期态势',17,TEAL,'h')
        rule(d,783)
        if c.date>='1977.09.05': legend=[('#ae5860','苏方'),('#596066','德方'),('#998769','战后交接')]
        elif c.date<'1975.07.14':legend=[('#734e52','苏联'),('#27313a','德国及辖区'),('#8b7b68','邻国')]
        else:legend=[('#94433f','苏方'),('#383f43','德方'),('#f8a47a','接触线')]
        x=RX
        for col,s in legend:
            d.rectangle((x,806,x+12,818),fill=col,outline='#78908a');tx(d,(x+19,803),s,16,SOFT);x+=133
        for j,t in enumerate(CH_START[:-1]):
            x=MX+round(1390*t/END);stop=MX+round(1390*CH_START[j+1]/END)-3
            d.rectangle((x,853,stop,855),fill=TEAL if j<ch-1 else '#3b5456')
            tx(d,(x,866),SHORT[j],14,GOLD if j==ch-1 else MUTED)
        return im
    def globalmap(self,src,i,t,large):
        c=cut.CUES[i];owner=bs.ownership(src)
        count=war_entry.state_at(cut.ENTRY_FRAMES,int(t*cut.FPS))[0]
        sig=(c.date,count,hash(owner.tobytes()))
        if sig!=self.id:
            opts=war_entry._paint_options(count)
            im=self.a._paint(owner,c.date,**opts)
            self.plate=self.a._map_markers(im,owner,c.date);self.id=sig;self.big=None;self.small=None
        if large:
            if self.big is None:self.big=self.plate.resize((MW,MH),Image.Resampling.BILINEAR)
            return self.big
        if self.small is None:self.small=self.plate.resize((310,198),Image.Resampling.LANCZOS)
        return self.small
    def frame(self,t):
        i=bisect_right(START,int(t))-1;c=cut.CUES[i];m=mode(c,t)
        uid=i,m
        if getattr(self,'uid',None)!=uid:self.uid=uid;self.bg=self.ui(i,m);self.sec=-1
        s=int(t);src=cut.source_frame(i,s*cut.FPS)
        if s!=self.sec:
            self.sec=s
            if m in ('rockall','white_house'):self.main=intl(c,m)
            elif m not in self.films:
                if m in ('auto','final'):self.main=self.globalmap(src,i,t,True)
                else:
                    self.main=bs.local_key(m,src).resize((MW,MH),Image.Resampling.LANCZOS)
                    if m=='zubtsov':
                        d=ImageDraw.Draw(self.main);date=c.date
                        east='苏控' if date<'1976.06.10' or date>='1976.08.16' else '德控'
                        south='苏控' if date<'1976.06.02' or date>='1976.08.25' else '德控'
                        road='切断' if '1976.06.17'<=date<'1976.09.04' else '通行'
                        d.rectangle((17,MH-58,MW-17,MH-16),fill='#102025',outline=LINE)
                        tx(d,(35,MH-48),f'东乡  {east}        南乡  {south}        加里宁公路  {road}',20,INK)
            if m not in ('auto','final','white_house'):
                self.mini=self.globalmap(src,i,t,False)
        im=self.bg.copy()
        main=self.films[m].at(t) if m in self.films else self.main
        im.paste(main,(MX,MY))
        if m not in ('auto','final','white_house'):
            im.paste(self.mini,(RX+55,577))
        dr=ImageDraw.Draw(im)
        x=MX+round(t/END*1390);dr.line((MX,854,x,854),fill=TEAL,width=3)
        tx(dr,(1569,859),stamp(t)+' / 15:00',21,INK,'m','rt')
        if t>=894:
            dr.rectangle((MX+23,MY+MH-102,MX+430,MY+MH-22),fill='#112327',outline=LINE)
            tx(dr,(MX+43,MY+MH-87),'1975 — 1978',18,TEAL,'m')
            tx(dr,(MX+43,MY+MH-59),'伏尔加回声   ·   终',24,INK,'s')
        return im

def encode(movie,audio,out,codec):
    meta=Path(TMP.name)/'chapters.txt'
    meta.write_text(';FFMETADATA1\n'+''.join(f'[CHAPTER]\nTIMEBASE=1/1000\nSTART={a*1000}\nEND={b*1000}\ntitle={n}\n' for a,b,n in zip(CH_START,CH_START[1:],CH)),encoding='utf8')
    ff=imageio_ffmpeg.get_ffmpeg_exe()
    cmd=[ff,'-hide_banner','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1600x900','-r',str(FPS),'-i','pipe:0','-i',str(audio),'-f','ffmetadata','-i',str(meta),'-map','0:v','-map','1:a','-map_chapters','2','-vf','scale=1920:1080:flags=bicubic:out_color_matrix=bt709,format=yuv420p,fps=30','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-c:v',codec]
    cmd+=['-preset','p4','-rc','vbr','-cq','19','-b:v','0'] if codec=='h264_nvenc' else ['-preset','veryfast','-crf','18']
    cmd+=['-g','120','-c:a','copy','-movflags','+faststart','-metadata','title=伏尔加回声 · 全长审阅版','-t',str(END),str(out)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        for k in range(END*FPS):
            if k%(FPS*60)==0:print('render',stamp(k/FPS),flush=True)
            p.stdin.write(movie.frame(k/FPS).tobytes())
        p.stdin.close()
        if p.wait():raise RuntimeError('编码未完成')
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--audio',type=Path);ap.add_argument('--output',type=Path);ap.add_argument('--coast',type=Path);ap.add_argument('--check',type=Path);ap.add_argument('--codec',default='h264_nvenc');a=ap.parse_args()
    if a.coast:coast_file(a.coast)
    f=Film()
    if a.check:
        a.check.mkdir(exist_ok=True)
        for k in [0,35,117,132,144,171,253,337,391,402,408,435,440,452,491,526,601,709,768,879,896]:
            f.frame(k).resize((960,540)).save(a.check/f'{k:03d}.jpg',quality=88)
        for t in START:f.frame(t)
        print('validated',len(START),'dispatch openings')
    if a.output:encode(f,a.audio,a.output,a.codec)
if __name__=='__main__':main()
