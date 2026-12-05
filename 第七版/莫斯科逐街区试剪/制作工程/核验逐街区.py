"""逐帧核验成片的街块归属和电讯，提取两处交接的相邻帧。"""
import subprocess,json
import numpy as np
from PIL import Image,ImageDraw
import cv2
import 街区镜头 as s
from 城图 import neighbours
out=s.OUTPUT
meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(out)]))
v=next(st for st in meta['streams'] if st['codec_type']=='video')
a=next(st for st in meta['streams'] if st['codec_type']=='audio')
assert (v['width'],v['height'],v['r_frame_rate'],v['avg_frame_rate'],int(v['nb_frames']),float(v['duration']))==(1920,1080,'60/1','60/1',s.TOTAL,64.)
assert (a['codec_name'],int(a['sample_rate']),a['channels'],float(meta['format']['duration']))==('aac',48000,2,64.)
m=s.atlas();arr,order=s.timeline();n=int(m.cells.max())
assert (v['color_primaries'],v['color_transfer'],v['color_space'])==('bt709','bt709','bt709')
g=neighbours(m.cells);rim=set(np.concatenate((m.cells[0],m.cells[-1],m.cells[:,0],m.cells[:,-1])))
for k in order:
    assert cv2.connectedComponents((m.cells==k).astype('u1'),connectivity=8)[0]==2,k
    assert k in rim or any(arr[j]<arr[k] and w>1 for j,w in g[k].items()),('sudden isolated block',k)
# 从 60 fps 编码画面每一帧读取每个街坊各 21 个内部像素，避开水、注记与边线。
ids=cv2.resize(m.cells,s.SIZE,interpolation=cv2.INTER_NEAREST_EXACT)
gray=np.asarray(s.map_state(-1)).astype('i2');red=np.asarray(s.map_state(s.TOTAL-1)).astype('i2')
start_score=gray[:,:,0]-gray[:,:,1];stop_score=red[:,:,0]-red[:,:,1]
clear=(start_score<-4)&(stop_score>38)
px=[];py=[];threshold=[]
for k in range(1,n+1):
    interior=cv2.erode((ids==k).astype('u1'),np.ones((7,7),'u1'))
    yy,xx=np.nonzero(clear&(interior>0))
    assert len(xx)>=21,k
    sel=np.linspace(0,len(yy)-1,21).astype(int)
    yy,xx=yy[sel],xx[sel]
    threshold.append(float(np.median((start_score[yy,xx]+stop_score[yy,xx])*.5)))
    px.append(xx+s.MAPXY[0]);py.append(yy+s.MAPXY[1])
px,py=np.array(px),np.array(py)
check_at=sorted(set([0,239,240,381,659,660,1019,1020,1140,1320,1619,1620,2099,2100,2241,2699,2700,2939,2940,2999,3000,3359,3599,3600,3839]))
expect={}
for f in check_at:
    expect[f]=cv2.cvtColor(np.asarray(s.composition(f)),cv2.COLOR_RGB2BGR)
chosen=cv2.cvtColor(np.asarray(Image.open(s.HERE/'11月26日选定样帧.png').convert('RGB')),cv2.COLOR_RGB2BGR)
assert np.array_equal(chosen,expect[2100]),'00:35 的原始画面与选定样帧有差异'
checks=[];decoded_times=[];mismatches=[];kept={};previous=np.zeros(n,bool)
pause_first=None;pause_worst=0
cap=cv2.VideoCapture(str(out))
frame=0
while True:
    ok,bgr=cap.read()
    if not ok:break
    vals=bgr[py,px].astype('i2')
    observed=np.median(vals[:,:,2]-vals[:,:,1],axis=1)>threshold
    expected=arr[1:]<=frame
    if (expected!=observed).any():
        mismatches.append((frame,np.where(expected!=observed)[0].tolist()))
    changed=np.flatnonzero(observed!=previous)
    if len(changed):decoded_times.append((frame,changed.tolist()))
    previous=observed
    if frame in expect:
        base=expect.pop(frame)
        rois=((16,77,1452,1045),(24,23,199,56),(1480,94,1895,699),(1480,731,1895,1015))
        errs=[]
        for x,y,r,b in rois:
            errs.append(float(np.abs(bgr[y:b,x:r].astype('i2')-base[y:b,x:r]).mean()))
        checks.append((frame,errs))
        if frame in (2099,2100,3599,3600):kept[frame]=bgr.copy()
    if 1140<=frame<1620 and (frame==1140 or frame%30==0 or frame==1619):
        city=cv2.resize(bgr[77:1045,16:1452],(360,242),interpolation=cv2.INTER_AREA).astype('i2')
        if pause_first is None:pause_first=city
        else:pause_worst=max(pause_worst,float(np.abs(city-pause_first).mean()))
    frame+=1
cap.release()
print('影片',v['width'],v['height'],v['avg_frame_rate'],frame,a['codec_name'],a['sample_rate'],a['channels'],flush=True)
print('实际逐帧读出',len(decoded_times),'次换色，错位',len(mismatches), '停火图面最高平均差',pause_worst,flush=True)
print('抽查数',len(checks),'各区域平均误差最大值',np.max(np.array([e for _,e in checks]),axis=0),flush=True)
print('00:35 成片与选定截图的整幅 RGB 平均绝对差',float(np.abs(kept[2100].astype('i2')-chosen).mean()),flush=True)
if mismatches:print('首批',mismatches[:6])
assert frame==s.TOTAL and not mismatches and len(decoded_times)==n
assert all(len(kk)==1 for _,kk in decoded_times)
assert all(s.calendar(t)==d for t,d,_ in s.SHEET[:-1])
assert len(checks)==len(check_at) and max(max(e) for _,e in checks)<4.5 and pause_worst<1.5
assert decoded_times[-1][0]==3600
# 输出图取自成片的相邻两帧；一行全用同一摄影视角和同一裁切。
sheet=Image.new('RGB',(1440,886),(9,21,25))
pen=ImageDraw.Draw(sheet)
pen.text((33,34),'莫斯科  /  街区易手',font=s.film.font(s.film.FONT,32),fill=(187,229,212),anchor='lm')
pen.line((32,61,1408,61),fill=(61,105,102))
snapshots=[(2099,'11 月 25 日  ·  克里姆林宫仍由德军控制',(495,449,1206,820)),
           (2100,'11 月 26 日  ·  克里姆林宫易手',(495,449,1206,820)),
           (3599,'12 月 11 日  ·  城西最后一个街区',(17,455,617,768)),
           (3600,'12 月 12 日  ·  斯摩棱斯克广场守军缴械',(17,455,617,768))]
for j,(f,label,box) in enumerate(snapshots):
    tile=Image.fromarray(cv2.cvtColor(kept[f],cv2.COLOR_BGR2RGB)).crop(box).resize((680,354),Image.Resampling.LANCZOS)
    col,row=j%2,j//2; x,y=32+col*696,75+row*399
    pen.text((x,y),label,font=s.film.font(s.film.SANS,23),fill=(204,222,204),anchor='lt')
    sheet.paste(tile,(x,y+34));pen.rectangle((x-1,y+33,x+680,y+388),outline=(65,108,105))
dest=out.parent/'莫斯科巷战_旧街图版_交接前后四帧.jpg'
sheet.save(dest,quality=93,subsampling=0)
print(dest)
