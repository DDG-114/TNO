"""弗罗洛沃独立审阅片；只使用第七版现有的窗口、色表和战报。"""
import argparse, gzip, json, os, subprocess, sys
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2, numpy as np
from PIL import Image, ImageDraw
import imageio_ffmpeg

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'全长审阅版'))
import 全片 as shared
from 底图 import ReviewAtlas, e
from 全片 import film6 as film, cut, bs, war_entry
import film_ui
DF=bs.don_front
WIDTH,HEIGHT=film.MAP_SIZE
DAYS=['1977.01.22','1977.02.03','1977.02.16','1977.02.23','1977.02.27']
IND=[next(i for i,c in enumerate(cut.CUES) if c.date==day and c.view=='don') for day in DAYS]
EDITS=np.cumsum([0]+[(cut.CUES[i].end-cut.CUES[i].start)//cut.FPS for i in IND]).tolist()
TRUE=[cut.CUES[i].start/cut.FPS for i in IND]+[cut.CUES[IND[-1]].end/cut.FPS]
FACES=DF.BEAT_STARTS

def plate(file,seconds):
    cap=cv2.VideoCapture(str(file));cap.set(cv2.CAP_PROP_POS_MSEC,seconds*1000);ok,img=cap.read();cap.release()
    if not ok:raise ValueError(f'原片 {seconds}s 无可解码帧')
    x,y=film.MAP_XY
    return np.ascontiguousarray(img[y:y+HEIGHT,x:x+WIDTH,::-1])

class Atlas(ReviewAtlas):
    def __init__(self,pre,war):
        self.pre,self.war=pre,war
        super().__init__(WIDTH,HEIGHT)
    def _jurisdictions(self):
        t,d=super()._jurisdictions()
        # Both photographed states have the same terrain. Subtracting the two
        # records the colour switch on declaration, independently of hillshade.
        delta=cv2.medianBlur(self.war,11).astype('i2')-cv2.medianBlur(self.pre,11)
        ismos=(delta[:,:,0]>=16)&(delta[:,:,1]>=13)&(delta[:,:,2]>=9)
        ismos=cv2.medianBlur(ismos.astype('u1'),15)!=0
        region=d['rus']&(self.lon>37.0)&(self.lon<52.5)&(self.lat>46.7)&(self.lat<53.7)
        filled=cv2.morphologyEx(ismos.astype('u1'),cv2.MORPH_CLOSE,np.ones((11,11),'u1'))!=0
        t[region&filled&~np.isin(t,(e.UKR,e.GOT))]=e.MOS
        # The Volga–Gorky boundary is recorded on the original prewar plate.
        # It is separable by hue even where the terrain is heavily shaded.
        pre=cv2.medianBlur(self.pre,7).astype('i2')
        east=cv2.medianBlur(((pre[:,:,0]-pre[:,:,1]>15)&(pre[:,:,0]-pre[:,:,2]>12)).astype('u1'),11)!=0
        upper=d['rus']&(self.lon>32)&(self.lon<56)&(self.lat>51.5)&(self.lat<60.1)&np.isin(t,(e.MOS,e.FREE))
        t[upper&east]=e.FREE;t[upper&~east]=e.MOS
        d['mos']=t==e.MOS
        return t,d

def init(ref,font,atlas_type=Atlas):
    e.CJK=str(Path(os.environ['WINDIR'])/'Fonts/msyh.ttc')
    e.LATIN=str(Path(os.environ['WINDIR'])/'Fonts/consola.ttf')
    film.FONT=film_ui.FONT=font;cv2.setNumThreads(1)
    a=atlas_type(plate(ref,0),plate(ref,45))
    film.atlas=lambda:a
    with gzip.open(HERE.parents[1]/'东欧全局推进试剪/自然地理.json.gz','rt',encoding='utf8') as f: geo=json.load(f)
    records={name:[{'geometry':g} for _,g in geo[key]] for name,key in (
        ('land','admin_0_countries'),('lakes','lakes'),('rivers','rivers_lake_centerlines'))}
    with gzip.open(HERE.parent/'中顿河自然河系.json.gz','rt',encoding='utf8') as f:
        records['rivers'].extend({'geometry':g} for g in json.load(f))
    e.features=lambda p:records[p.stem.split('10')[0]]
    return a

RATE=60; STEP=15
MARKS=[int(cut.CUES[i].original) for i in IND]+[cut.CUES[IND[-1]+1].original-1]
def clock(k):
    j=min(len(IND)-1,bisect_right(EDITS,k/RATE)-1)
    u=(k/RATE-EDITS[j])/(EDITS[j+1]-EDITS[j])
    # Give the reader a beat after closure and surrender; never show a date's
    # outcome or dispatch early. Between reports the camera does not jump.
    if j in (0,2,4):u=max(0,(u-.12)/.88)
    q=u*u*(3.-2.*u)
    return IND[j],min(MARKS[j+1]-1,MARKS[j]+int((MARKS[j+1]-MARKS[j])*q)),int((TRUE[j]+(TRUE[j+1]-TRUE[j])*q)*cut.FPS)

class Film:
    def __init__(self,a):
        self.a=a;self.original_clock=cut.source_frame
        # Reuse the release's composition function. Only the map inputs and
        # the excerpt clock are substituted, never the panel or its draw order.
        cut.source_frame=lambda i,k:self.src
        bs.theater=lambda beat,src:self.big
        cut.inset=lambda index,frame,src,base:self.small
        at=self.original_clock(bisect_right(cut.STARTS,45*cut.FPS)-1,45*cut.FPS)
        self.orig=film.screen_control(bisect_right(FACES,at)-1,at)
        self.w=DF._window(a); self.region=bs.geography('don')[0]
        # Transferred land inherits local relief from the original wartime frame.
        pal=np.asarray(war_entry.WARTIME_PALETTE,dtype='i2')
        roi=np.zeros((HEIGHT,WIDTH),'u1')
        for _,lon,lat,_,_ in e.CITIES.values():
            x,y=map(round,a.project(lon,lat))
            cv2.rectangle(roi,(x-144,y-32),(x+144,y+32),255,-1)
        p=a.war
        letters=roi & (np.uint8((p[:,:,1]>121)&(p[:,:,2]>107)&(p[:,:,0]>126))*255)
        letters=cv2.dilate(letters,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
        self.clean=cv2.inpaint(p,letters,4,cv2.INPAINT_TELEA)
        residue=np.median(self.clean.astype('i2')-pal[self.orig],axis=2)
        a.shade=np.clip(cv2.medianBlur(residue.astype('float32'),3),-23,26).astype('i2')
        pre=cv2.medianBlur(self.clean,7).astype('i2')
        self.cold=(pre[:,:,0]<pre[:,:,1]+4)&(pre[:,:,0]>=24)&(a.land>115)&a.domains['rus']&(a.lon>30)&(a.lon<55)
    @lru_cache(6)
    def vertex(self,k):
        _,src,_=clock(k)
        own=bs.ownership(src)
        xy=tuple(round(z) for z in self.a.project(*DF.FROLOVO)[::-1])
        state=bs.fields('don',src)
        return own,state,own[xy]
    @lru_cache(3)
    def overview(self,k):
        i,src,_=clock(k);own=self.vertex(k)[0];a=self.a
        date=film.BEATS[bisect_right(FACES,src)-1].date
        assist=self.cold&(own==e.FREE)
        target=own.copy();target[assist]=e.MIL
        native=a._paint(target,date,palette=war_entry.WARTIME_PALETTE)
        changed=(self.orig!=own)&(a.land>=115)
        mask=cv2.dilate((changed|assist).astype('u1')*255,np.ones((7,7),'u1'))
        main=Image.composite(native,Image.fromarray(self.clean),Image.fromarray(cv2.GaussianBlur(mask,(5,5),.85)))
        a._map_markers(main,target,date,cities_only=True)
        x,y=map(round,a.project(*DF.FROLOVO))
        d=ImageDraw.Draw(main);clr=(244,172,148) if own[y,x] in e.WAR_IDS else (200,205,187)
        d.ellipse((x-2,y-2,x+2,y+2),fill=clr,outline=(20,35,34))
        d.text((x-5,y+3),'弗罗洛沃',font=a.font[14],anchor='rt',fill=(222,224,205),stroke_width=1,stroke_fill=(20,35,34))
        return main
    @lru_cache(3)
    def localpair(self,k,upper):
        a,b=self.vertex(k)[1],self.vertex(upper)[1]
        different=not(np.array_equal(a[0],b[0]) and np.array_equal(a[1],b[1]))
        return a,b,different,bs.local_chart('don',a,a,0.)
    def frame(self,k):
        idx,self.src,g=clock(k);first=k-k%STEP
        last=min(first+STEP,EDITS[-1]*RATE-1)
        # No interpolated colour may announce the meeting or transfer before
        # the dated bulletin, even for a single frame.
        for mark in (EDITS[2]*RATE,EDITS[4]*RATE):
            if first<mark<=last:last=mark-1
        a,b,moving,still=self.localpair(first,last)
        self.small=bs.local_chart('don',a,b,(k-first)/max(1,last-first)) if moving and k>first else still
        self.big=self.overview(first)
        return cut.composition(idx,g)
    def verify(self):
        a=self.a;s=self.w.crop;town=DF.local_pixel(a,s,DF.FROLOVO);rear=DF.local_pixel(a,s,DF.REAR)
        observed=[]
        for k in (0,8*RATE,16*RATE-1,16*RATE,21*RATE,28*RATE-1,28*RATE,35*RATE-1):
            owner=self.vertex(k)[0][s];lab=cv2.connectedComponents(np.isin(owner,e.GERMAN_IDS).astype('u1'),connectivity=8)[1]
            town_id=lab[town];linked=bool(town_id and town_id==lab[rear]);area=int((lab==town_id).sum()) if town_id else 0
            print('map check',k,linked,area,flush=True);observed.append((linked,area))
        assert [x for x,_ in observed]==[True,True,True,False,False,False,False,False]
        assert observed[3][1]>observed[4][1]>=observed[5][1]>0 and observed[6][1]==observed[7][1]==0

def encode(movie,out,score):
    if out.exists():raise FileExistsError(out)
    ff=imageio_ffmpeg.get_ffmpeg_exe()
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest=Path(tmp)/'preview.mp4'
        # Piece together the five corresponding passages of the full score;
        # short audio ramps conceal seams without shifting a visual milestone.
        filters=[]
        for n,i in enumerate(IND):
            a,b=cut.CUES[i].start/cut.FPS,cut.CUES[i].end/cut.FPS
            filters.append(f'[1:a]atrim=start={a}:end={b},asetpts=PTS-STARTPTS,afade=t=in:d=0.06,afade=t=out:st={b-a-.12:.3f}:d=0.12[a{n}]')
        filters.append(''.join(f'[a{i}]' for i in range(len(IND)))+f'concat=n={len(IND)}:v=0:a=1[a]')
        cmd=[ff,'-v','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r',str(RATE),'-i','pipe:0','-i',str(score),'-filter_complex',';'.join(filters),'-map','0:v','-map','[a]','-vf','scale=out_color_matrix=bt709,format=yuv420p','-c:v','h264_nvenc','-preset','p5','-rc','vbr','-cq','16','-b:v','0','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:a','aac','-b:a','192k','-movflags','+faststart',str(dest)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
            for k in range(EDITS[-1]*RATE):
                if k%(5*RATE)==0:print('render',k/RATE,flush=True)
                p.stdin.write(movie.frame(k).tobytes())
            p.stdin.close()
            if p.wait():raise RuntimeError('编码失败')
        dest.rename(out)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--reference',type=Path,required=True);ap.add_argument('--font',type=Path,required=True)
    ap.add_argument('--score',type=Path);ap.add_argument('--output',type=Path);ap.add_argument('--stills',type=Path)
    ar=ap.parse_args();m=Film(init(ar.reference,ar.font));m.verify()
    if ar.stills:
        ar.stills.mkdir(exist_ok=True)
        for t in (0,8,15.9,16,21,27.9,28,34):
            m.frame(round(t*RATE)).save(ar.stills/f'{t}.png')
    if ar.output:encode(m,ar.output,ar.score)
if __name__=='__main__':main()
