"""Check the assembled MP4 against its edit clock and produce a viewing contact sheet."""
import argparse
import os
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from 渲染 import FF, CUT, BEGIN, SAMPLE, FPS, TOTAL, cut, e, ref

def main():
    p=argparse.ArgumentParser()
    p.add_argument('movie',type=Path);p.add_argument('preview',type=Path)
    p.add_argument('--samples',type=Path)
    p.add_argument('--fps',type=int,choices=(30,60),default=FPS)
    a=p.parse_args()
    expected_frames=round(TOTAL*a.fps)
    decoded=subprocess.run([FF,'-hide_banner','-v','info','-xerror','-i',str(a.movie),
        '-map','0:v','-map','0:a','-f','null',os.devnull],check=True,capture_output=True,encoding='utf8',errors='replace').stderr
    boundaries=re.findall(r'Chapter #0:\d+: start (\d+\.\d+), end (\d+\.\d+)',decoded.split('Stream mapping:',1)[0])
    assert [(float(a0),float(b0)) for a0,b0 in boundaries]==[(CUT[i]/SAMPLE,CUT[j]/SAMPLE) for i,j in zip(BEGIN,BEGIN[1:])]
    assert '48000 Hz, stereo' in decoded and 'bt709' in decoded
    assert int(re.findall(r'frame=\s*(\d+)',decoded)[-1])==expected_frames
    assert not any(s in decoded.lower() for s in ('corrupt decoded','invalid nal','non-monoton'))

    image=Image.new('RGB',(1320,1221),(8,16,20));d=ImageDraw.Draw(image)
    font_path=Path(os.environ['WINDIR'])/'Fonts/msyh.ttc' if os.name=='nt' else e.CJK
    font=ImageFont.truetype(str(font_path),22)
    points=[(cut.CUES.index(next(c for c in cut.CUES if c.date=='1975.11.18')),'莫斯科'),
            (cut.CUES.index(next(c for c in cut.CUES if c.date=='1976.06.17')),'祖布佐夫'),
            (ref.IND[2],'弗罗洛沃合围'),(ref.IND[4],'弗罗洛沃投降'),
            (cut.CUES.index(next(c for c in cut.CUES if c.view=='kuban')),'黑海登陆'),
            (BEGIN[6],'全线停火')]
    cap=cv2.VideoCapture(str(a.movie))
    assert (int(cap.get(3)),int(cap.get(4)),round(cap.get(5)),int(cap.get(7)))==(1920,1080,a.fps,expected_frames)
    for j,(i,label) in enumerate(points):
        t=CUT[i]/SAMPLE
        cap.set(cv2.CAP_PROP_POS_FRAMES,round(t*a.fps))
        ok,bgr=cap.read();assert ok,(i,t)
        im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        if a.samples and (a.samples/f'{i:03d}.jpg').is_file():
            expected=np.asarray(Image.open(a.samples/f'{i:03d}.jpg'),dtype='i2')
            observed=np.asarray(im.resize((960,540),Image.Resampling.LANCZOS),dtype='i2')
            err=float(np.abs(observed-expected).mean())
            print(f'{t:6.1f}s {label}: preview/render RGB MAE {err:.2f}')
            assert err<7,(label,t,err)
        x=12+654*(j%2);y=7+404*(j//2)
        m,s=divmod(int(t),60)
        d.text((x,y+8),f'{m:02d}:{s:02d}   {label}',fill=(185,238,221),font=font,anchor='lt')
        image.paste(im.resize((642,361),Image.Resampling.LANCZOS),(x,y+37))
    cap.set(cv2.CAP_PROP_POS_FRAMES,expected_frames-1)
    ok,bgr=cap.read();assert ok and np.std(bgr)>10
    cap.release()
    image.save(a.preview,quality=92)
    for t in (4.,CUT[ref.IND[2]]/SAMPLE,TOTAL-8.):
        r=subprocess.run([FF,'-hide_banner','-ss',str(t),'-i',str(a.movie),'-t','3','-vn','-af','volumedetect','-f','null',os.devnull],
                         check=True,capture_output=True,encoding='utf8',errors='replace')
        level=float(re.search(r'mean_volume: (-?\d+(?:\.\d+)?) dB',r.stderr)[1])
        assert -60<level<0,(t,level)
    print(f'Confirmed: {expected_frames} frames, {len(boundaries)} MP4 chapters, {TOTAL:g}s, stereo AAC')

if __name__=='__main__':main()
