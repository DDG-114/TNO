"""Keep the same original Romanian border plate across chapter composites."""
import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image

from 渲染 import BEGIN, CUT, SAMPLE, cut, clock, film, bs, e, ref, shared, finish, atlas_with_polish_outline
from 前线余辉 import MAIN, INSET, W, H, decode, encoder, window, opening

HANDOVER=next(CUT[i] for i,c in enumerate(cut.CUES) if c.date==e.ROMANIAN_HANDOVER)
TALKS=next(CUT[i] for i,c in enumerate(cut.CUES) if c.date=='1977.10.16')

def ellipse(n):return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))

class NeutralPlate:
    def __init__(self,original,font,outline):
        a=ref.init(original,font,atlas_with_polish_outline(outline,True))
        self.a=a
        scope=(a.lon>18.5)&(a.lon<33.2)&(a.lat>43.35)&(a.lat<50.35)
        def beige(image):
            r,g,b=np.moveaxis(image.astype('i2'),2,0)
            return (r-g>5)&(g-b>8)&(g>52)
        signal=scope&beige(a.war)&beige(a.pre)
        clean=cv2.medianBlur(np.uint8(signal)*255,3)
        clean=cv2.morphologyEx(clean,cv2.MORPH_CLOSE,ellipse(7))
        outlines=cv2.findContours(clean,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        if not outlines:raise ValueError('原片的罗马尼亚色块未找到')
        matte=np.zeros_like(clean)
        cv2.drawContours(matte,[max(outlines,key=cv2.contourArea)],-1,255,cv2.FILLED)
        x,y,w,h=cv2.boundingRect(matte);pad=38
        self.box=(x-pad,y-pad,x+w+pad,y+h+pad)
        self.reference=window(a.war,self.box).copy()
        r,g,b=np.moveaxis(self.reference.astype('i2'),2,0)
        ink=(g>169)&(r>169)&(r-g<28)&(g-b<37)
        labels=np.zeros(ink.shape,'u1')
        x,y=map(round,a.project(*e.CITIES['odessa'][1:3]))
        x-=self.box[0];y-=self.box[1]
        cv2.rectangle(labels,(x-54,y-10),(x+54,y+28),1,-1)
        self.original_labels=cv2.dilate(np.uint8(ink&(labels>0)),ellipse(5))!=0
        inner=window(matte,self.box).copy()
        self.inside=cv2.dilate(inner,ellipse(3))!=0
        self.border=cv2.GaussianBlur(cv2.dilate(inner,ellipse(59)),(0,0),2.4).astype('f4')/255.
        # After the agreement, remove the original edge only where it belonged
        # to the administered districts that really transferred.
        transfer=window(np.uint8(a.domains['rom']),self.box).copy()
        self.transfer=cv2.dilate(transfer,ellipse(13))!=0
        self.regional_cache={}
    def before_after(self,map_image,k):
        patch=window(map_image,self.box)
        r,g,b=np.moveaxis(patch.astype('i2'),2,0)
        moving=(r-g>=30)&(r-b>=27)&(r>=85)
        neutral=(r-g>4)&(r-g<30)&(g-b>9)&(g>48)
        letters=(g>153)&(r>157)&(r-g<32)
        alpha=self.border.copy()
        # A synthesized matte can spill farther than the thin edge band.
        # Remove its stray tan outside the photographed footprint as well.
        alpha[neutral]=1.
        alpha[moving&~self.inside]=0.
        alpha[self.inside]=1.
        alpha[letters]=0.
        if TALKS<=k<HANDOVER:alpha[self.original_labels]=0.
        if k>=HANDOVER:alpha[self.transfer]=0.
        return patch,np.rint(patch+(self.reference.astype('i2')-patch)*alpha[...,None]).astype('u1')
    def local_crop(self,i,old,k):
        cue=cut.CUES[i];mode=opening(k)
        if isinstance(mode,str) or cue.view!='auto' or cue.key in shared.atl.CUES:
            return None
        if cue.key in film.UKRAINE_BULLETINS or cue.key in {('1977.09.18',1),('1977.09.23',1)}:
            return None
        if i not in self.regional_cache:
            pick=film.EXACT_CROP.get(cue.date,film.CROPS[bisect_right(film.CROP_DATES,cue.date)-1][1])
            lon,lat,w=film.SECTOR_CROPS.get(cue.key,pick)
            x,y=self.a.project(lon,lat);h=round(w*303/420)
            left=round(min(max(0,x-w/2),1436-w));top=round(min(max(0,y-h/2),968-h))
            self.regional_cache[i]=(left,top,left+w,top+h)
        return self.regional_cache[i]
    def apply(self,frame,k):
        main=window(frame,MAIN);i,old=clock(k)
        patch,after=self.before_after(main,k)
        cam=self.local_crop(i,old,k)
        if cam:
            x0,y0,x1,y1=self.box;left,top,right,bottom=cam
            x=max(x0,left);y=max(y0,top);r=min(x1,right);b=min(y1,bottom)
            if r>x and b>y:
                diff=np.zeros((bottom-top,right-left,3),'f4')
                diff[y-top:b-top,x-left:r-left]=after[y-y0:b-y0,x-x0:r-x0].astype('i2')-patch[y-y0:b-y0,x-x0:r-x0]
                inset=window(frame,INSET)
                inset[:]=np.clip(inset+cv2.resize(diff,(420,303),interpolation=cv2.INTER_CUBIC),0,255).astype('u1')
        patch[:]=after
        return frame

def chapter(args):
    stage,source,original,font,outline,ch=args
    cv2.setNumThreads(1)
    plate=NeutralPlate(original,font,outline)
    a,b=(CUT[j] for j in BEGIN[ch:ch+2])
    out=stage/f'{ch}.mp4';temporary=out.with_name(out.stem+'.working.mp4')
    raw=decode(source/f'{ch}.mp4')
    encoded=encoder(temporary)
    try:
        for k in range(a,b):
            data=raw.stdout.read(W*H*3)
            if len(data)!=W*H*3:raise ValueError(f'第{ch+1}章缺帧: {k/SAMPLE}')
            frame=np.frombuffer(data,'u1').reshape(H,W,3).copy()
            encoded.stdin.write(plate.apply(frame,k).tobytes())
            if (k-a+1)%(30*SAMPLE)==0:print('chapter',ch+1,'seconds',(k-a+1)/SAMPLE,flush=True)
        if raw.stdout.read(1) or raw.wait():raise ValueError('片源长度不符')
        encoded.stdin.close()
        if encoded.wait():raise ValueError('NVENC 编码失败')
    finally:
        for process in (raw,encoded):
            if process.poll() is None:process.kill();process.wait()
    temporary.rename(out)
    return ch+1

def main():
    p=argparse.ArgumentParser()
    for key in ('source','stage','reference','font','outline','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--jobs',type=int,default=3)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    args.stage.mkdir(exist_ok=True,parents=True)
    for name in ('0.mp4','score.m4a'):shutil.copy2(args.source/name,args.stage/name)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs=[pool.submit(chapter,(args.stage,args.source,args.reference,args.font,args.outline,ch))
              for ch in range(1,7) if not (args.stage/f'{ch}.mp4').exists()]
        for future in as_completed(jobs):print('done',future.result(),flush=True)
    finish(args.stage,args.output.resolve())

if __name__=='__main__':main()
