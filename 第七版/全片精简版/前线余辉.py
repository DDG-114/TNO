"""Apply a brief red leading-edge glow to actual control changes in the existing edit."""
import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor, as_completed
import shutil
from pathlib import Path
import subprocess
import tempfile
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from 渲染 import FF, HERE, cut, BEGIN, CUT, FPS, SAMPLE, finish, film, DF, clock, ref

W,H=1920,1080
MAIN=(16,77,1452,1045)
INSET=(1477,708,1897,1011)
START=next(CUT[i] for i,c in enumerate(cut.CUES) if c.key==('1975.07.14',0))
STOP=CUT[BEGIN[6]]
STEP=FPS//SAMPLE

def opening(k):
    i,old=clock(k)
    cue=cut.CUES[i]
    if DF.OPEN<=cut.source_frame(i,old)<cut.CUES[ref.IND[-1]+1].original:
        return 'don'
    if cue.chapter==2 and cue.date>='1975.11.03':return 'moscow'
    if cue.view in ('zubtsov','west','kyiv','kuban','belarus','volhynia'):return cue.view
    return i

def window(frame,r):
    x,y,xx,yy=r
    return frame[y:yy,x:xx]

class LeadingEdge:
    def __init__(self,emphasis=False):
        self.rgb=np.array([255.,36.,27.],dtype='float32')
        self.emphasis=emphasis
        self.reset()
    def reset(self):
        self.prev=self.tail=self.signature=self.view=None
    def masks(self,img):
        r,g,b=cv2.split(np.ascontiguousarray(img))
        # Opposing bases have blue/grey chroma; water, ivory labels and the
        # orange-gold civil administration cannot register as a gain.
        hot=(cv2.subtract(r,g)>=36)&(cv2.subtract(r,b)>=31)&(r>=93)&(g<119)
        grey=(r>=27)&(r<108)&(g>=31)&(cv2.absdiff(r,g)<=19)&(cv2.subtract(b,g)<=11)&(cv2.subtract(g,b)<=13)
        return cv2.medianBlur(hot.astype('u1')*255,3),cv2.medianBlur(grey.astype('u1')*255,3)
    def points_of_emphasis(self,moved,local):
        """Leave breathing room along the front: nearby movement shares one bright patch."""
        radius,slots=(18,3) if local else (24,7)
        density=cv2.GaussianBlur(moved,(0,0),5.5 if local else 7.5)
        field=np.zeros_like(moved)
        peak=cv2.minMaxLoc(density)[1]
        for _ in range(slots):
            _,value,_,pos=cv2.minMaxLoc(density)
            if value<max(4,peak*.21):break
            cv2.circle(field,pos,radius,255,-1)
            cv2.circle(density,pos,round(radius*2.25),0,-1)
        return cv2.GaussianBlur(field,(0,0),radius*.31)
    def paint(self,img,view,exclude=None):
        red,grey=self.masks(img)
        sig=cv2.resize(cv2.cvtColor(img,cv2.COLOR_RGB2GRAY),(48,32),interpolation=cv2.INTER_AREA)
        blank=None
        if self.prev is not None and self.view==view:
            pr,pg=self.prev
            switched=cv2.absdiff(red,pr)
            if cv2.countNonZero(switched)<red.size*.045 and cv2.mean(cv2.absdiff(sig,self.signature))[0]<8:
                if self.tail is not None:
                    self.tail=cv2.multiply(self.tail,.72 if self.emphasis else .67)
                    if cv2.minMaxLoc(self.tail)[1]<2.:self.tail=None
                if cv2.countNonZero(switched):
                    gains=cv2.bitwise_and(cv2.bitwise_and(red,switched),cv2.dilate(pg,K3))
                    losses=cv2.bitwise_and(cv2.bitwise_and(pr,switched),cv2.dilate(grey,K3))
                    changed=cv2.bitwise_or(gains,losses)
                    if exclude is not None:changed[exclude]=0
                    if cv2.countNonZero(changed)>=3:
                        # Text/compression specks are dropped. The broad red
                        # layer is a glow around the new edge, not a new owner.
                        joined=cv2.dilate(changed,K3)
                        num,labels,stats,_=cv2.connectedComponentsWithStats(joined,8)
                        keep=np.uint8(stats[:,cv2.CC_STAT_AREA]>=16)*255
                        keep[0]=0
                        moved=cv2.bitwise_and(changed,keep[labels])
                        if cv2.countNonZero(moved):
                            x,y,w,h=cv2.boundingRect(moved)
                            margin=32 if self.emphasis else 15
                            x0=max(0,x-margin);y0=max(0,y-margin)
                            y1=min(moved.shape[0],y+h+margin);x1=min(moved.shape[1],x+w+margin)
                            q=np.s_[y0:y1,x0:x1]
                            edge=cv2.morphologyEx(red[q],cv2.MORPH_GRADIENT,K3)
                            near=cv2.dilate(moved[q],K9)
                            core=cv2.bitwise_and(edge,near)
                            if self.emphasis:
                                local=img.shape[1]<=420
                                focus=self.points_of_emphasis(moved[q],local)
                                # The outer edge remains legible, while the
                                # thick saturated part occupies short sectors.
                                line=cv2.dilate(core,K5 if local else K7)
                                wide=cv2.GaussianBlur(line,(0,0),3.2 if local else 4.2)
                                belt=cv2.GaussianBlur(cv2.dilate(moved[q],K5),(0,0),1.45)
                                dim=cv2.addWeighted(wide,.38,core,.28,0)
                                bright=cv2.addWeighted(wide,.60,cv2.max(line,belt),.69,0)
                                glow=cv2.add(dim,cv2.multiply(bright,focus,scale=1/255))
                            else:
                                soft=cv2.GaussianBlur(cv2.dilate(core,K3),(0,0),2.8)
                                medium=cv2.GaussianBlur(cv2.dilate(moved[q],K3),(0,0),1.05)
                                glow=cv2.addWeighted(soft,.74,medium,.71,0)
                                glow=cv2.max(glow,cv2.multiply(core,.74))
                            if self.tail is None:self.tail=np.zeros_like(red)
                            cv2.max(self.tail[q],glow,self.tail[q])
                            blank=cv2.countNonZero(moved)
            else:
                self.tail=None
        else:
            self.tail=None
        self.prev,self.signature,self.view=(red,grey),sig,view
        if self.tail is not None:
            keep=self.tail>=4
            if exclude is not None:keep&=~exclude
            a=(self.tail[keep].astype('float32')/255*.95)[:,None]
            ink=img[keep].astype('float32')
            img[keep]=np.rint(ink+(self.rgb-ink)*a).astype('u1')
        return blank or 0

K3=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
K5=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
K7=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
K9=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))

class FrontPass:
    def __init__(self,emphasis=False,protected=None):
        self.layers=LeadingEdge(emphasis),LeadingEdge(emphasis)
        self.protected=protected
    def apply(self,frame,k):
        if START<=k<STOP:
            inset=window(frame,INSET)
            neutral=None
            if self.protected is not None:
                r,g,b=cv2.split(np.ascontiguousarray(inset))
                neutral=(cv2.subtract(g,b)>=13)&(cv2.subtract(r,g)<28)&(r>=64)
            return (self.layers[0].paint(window(frame,MAIN),'main',self.protected),
                    self.layers[1].paint(inset,opening(k),neutral))
        for layer in self.layers:layer.reset()
        return 0,0

def verify_effect():
    e=LeadingEdge()
    img=np.zeros((96,160,3),dtype='u1');img[:]=(56,63,67);img[:,:78]=(148,67,63)
    assert not e.paint(img.copy(),'a')
    blank=img.copy()
    assert not e.paint(blank,'a') and np.array_equal(blank,img)
    advance=img.copy();advance[32:61,78:83]=(148,67,63)
    shown=advance.copy()
    assert e.paint(shown,'a') and shown[44,81,0]>210 and np.array_equal(shown[:,0],advance[:,0])
    for _ in range(18):
        settled=advance.copy();e.paint(settled,'a')
    assert np.array_equal(advance,settled)
    switched=img.copy()
    assert not e.paint(switched,'b') and np.array_equal(switched,img)

def decode(path,start=None,amount=None):
    cmd=[FF,'-hide_banner','-v','error','-nostdin','-threads','3']
    if start is not None:cmd+=['-ss',str(start)]
    cmd+=['-i',str(path)]
    if amount is not None:cmd+=['-t',str(amount)]
    cmd+=['-an','-vf',r'select=not(mod(n\,3)),scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb24',
          '-fps_mode','passthrough','-f','rawvideo','pipe:1']
    return subprocess.Popen(cmd,stdout=subprocess.PIPE,bufsize=W*H*3*3)

def encoder(path):
    return subprocess.Popen([FF,'-hide_banner','-v','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
        '-framerate',str(SAMPLE),'-i','pipe:0','-vf',f'scale=out_color_matrix=bt709,format=yuv420p,fps={FPS}',
        '-c:v','h264_nvenc','-preset','p5','-rc','vbr','-cq','16','-b:v','0','-g',str(FPS*4),
        '-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-an','-y',str(path)],stdin=subprocess.PIPE)

def apply_clip(source,dest,first,last,chapter=None,preview_start=None,preview_dir=None):
    cv2.setNumThreads(1)
    layers=LeadingEdge(),LeadingEdge()
    counts=Counter()
    amount=(last-first)/SAMPLE if preview_start is not None else None
    raw=decode(source,preview_start,amount)
    stage=dest.with_name(dest.stem+'.working.mp4')
    enc=encoder(stage)
    select={'main':(0,None,None,None),'inset':(0,None,None,None)}
    try:
        for k in range(first,last):
            chunk=raw.stdout.read(W*H*3)
            if len(chunk)!=W*H*3:raise IOError(f'片源在第 {k/SAMPLE:.1f} 秒提前结束')
            frame=np.frombuffer(chunk,dtype='u1').reshape(H,W,3).copy()
            old=frame.copy() if preview_dir is not None else None
            if START<=k<STOP:
                i,_=clock(k)
                a=layers[0].paint(window(frame,MAIN),'main')
                b=layers[1].paint(window(frame,INSET),opening(k))
                for n,v,r in (('main',a,MAIN),('inset',b,INSET)):
                    counts[n]+=bool(v)
                    if v and preview_dir is not None:
                        av,bv=window(old,r),window(frame,r)
                        score=int(np.count_nonzero(cv2.absdiff(av,bv)[:,:,0]>=44))
                        if score>select[n][0]:select[n]=(score,av.copy(),bv.copy(),k)
            else:
                for layer in layers:layer.reset()
            enc.stdin.write(frame.tobytes())
            if chapter is not None and (k-first+1)%(SAMPLE*30)==0:
                print('chapter',chapter+1,'rendered',(k-first+1)/SAMPLE,flush=True)
        if raw.stdout.read(1):raise AssertionError('片源长度与剪辑表不符')
        if raw.wait():raise RuntimeError('读取片源失败')
        enc.stdin.close()
        if enc.wait():raise RuntimeError('写入发光帧失败')
    finally:
        for process in (raw,enc):
            if process.poll() is None:
                process.kill();process.wait()
    stage.rename(dest)
    if preview_dir is not None:
        preview_dir.mkdir(exist_ok=True,parents=True)
        font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',21)
        for n,(score,a,b,k) in select.items():
            if not score:continue
            # Crop around the changed pixels in main to show the effect at the
            # same scale as the reference; keep the entire local map.
            if n=='main':
                mask=np.uint8(cv2.absdiff(a,b)[:,:,0]>=44)
                x,y,w,h=cv2.boundingRect(mask);mx=x+w//2;my=y+h//2
                x=max(0,min(mx-250,a.shape[1]-500));y=max(0,min(my-150,a.shape[0]-300))
                a,b=a[y:y+300,x:x+500],b[y:y+300,x:x+500]
            h,w=a.shape[:2];im=Image.new('RGB',(2*w+36,h+57),'#0b191d');d=ImageDraw.Draw(im)
            for j,p in enumerate((a,b)):
                x=12+j*(w+12)
                d.text((x,12),('原推进','交战前缘红色余辉')[j],fill='#c5e5d8',font=font,anchor='lt')
                im.paste(Image.fromarray(p),(x,44))
            im.save(preview_dir/f'{n}.jpg',quality=95)
            print('strongest sample',n,k/SAMPLE,score,flush=True)
    print('glow samples',chapter,dict(counts),flush=True)
    return counts

def task(source,stage,ch):
    a,b=[CUT[i] for i in BEGIN[ch:ch+2]]
    return ch,apply_clip(source/f'{ch}.mp4',stage/f'{ch}.mp4',a,b,ch)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True);p.add_argument('--stage',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--preview-at',type=float);p.add_argument('--preview-dir',type=Path)
    p.add_argument('--preview-length',type=float,default=12);p.add_argument('--jobs',type=int,default=3)
    a=p.parse_args();verify_effect()
    if a.output.exists():raise FileExistsError(a.output)
    if a.preview_at is not None:
        num=round(a.preview_at*SAMPLE);last=num+round(a.preview_length*SAMPLE)
        apply_clip(a.source,a.output,num,last,None,a.preview_at,a.preview_dir);return
    if not a.stage:raise ValueError('请指定新成片的暂存目录')
    a.stage.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        shutil.copy2(a.source/'score.m4a',a.stage/'score.m4a')
        shutil.copy2(a.source/'6.mp4',a.stage/'6.mp4')
        jobs=[pool.submit(task,a.source,a.stage,ch) for ch in range(6) if not (a.stage/f'{ch}.mp4').exists()]
        for job in as_completed(jobs):print('done',job.result(),flush=True)
    finish(a.stage,a.output.resolve())

if __name__=='__main__':main()
