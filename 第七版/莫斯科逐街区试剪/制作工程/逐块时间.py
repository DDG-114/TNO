"""把手绘分期草图吸附到街坊，输出可由正片和审阅片共用的唯一换色帧表。"""
from bisect import bisect_right
import csv
from datetime import date
from functools import lru_cache

import cv2
import numpy as np
from 城图 import HERE, W, H, X0, Y0, atlas, neighbours

FPS = 60
with (HERE/'巷战电讯.tsv').open(encoding='utf-8',newline='') as stream:
    SHEET = [(int(r['秒'])*FPS, date.fromisoformat(r['剧情日期'].replace('.','-')),r['战地电讯'])
             for r in csv.DictReader(stream,delimiter='\t')]
TICKS = [r[0] for r in SHEET]
TOTAL = TICKS[-1]
DAY_FRAMES = {d:t for t,d,_ in SHEET}
NEWS = [(t,d,s) for t,d,s in SHEET if s]
NEWS_TICKS = [r[0] for r in NEWS]


def calendar(frame):
    i = bisect_right(TICKS,frame)-1
    t,day,_ = SHEET[i]
    end,later,_ = SHEET[i+1]
    return date.fromordinal(day.toordinal()+(later-day).days*(frame-t)//(end-t))


def front(xs):
    heights = (70,153,222,298,353,417,469,531,601,742)
    return [(80,70),*zip(xs,heights),(80,742)]


# 只描述这个镜头几个已剪定的画面：每个轮廓是仍呈灰色的城内面积。
# 最后一段用闭合面把西城留在画面内。真正放映的边缘始终取自街坊图层。
KEYS = [
    (4,front((1120,1140,1120,1068,1037,1079,1122,1141,1113,1125))),
    (11,front((992,1002,999,978,946,956,989,977,933,979))),
    (17,front((913,884,878,895,850,845,858,879,873,823))),
    (19,front((855,807,834,867,837,802,788,818,821,774))),
    (27,front((855,807,834,867,837,802,788,818,821,774))),
    (31,front((718,694,746,758,736,712,721,727,691,614))),
    (35,front((466,491,516,546,575,616,575,508,456,361))),
    (40,[(118,119),(285,121),(397,174),(458,233),(493,281),(500,325),(553,395),
         (547,442),(510,497),(470,522),(429,559),(382,583),(312,605),(227,608),(101,583)]),
    (45,[(140,258),(230,239),(307,251),(386,289),(421,328),(471,362),(496,408),
         (474,458),(441,487),(401,516),(359,550),(291,577),(205,570),(117,516)]),
    (50,[(185,370),(263,345),(313,356),(356,376),(388,402),(415,438),
         (417,458),(385,486),(354,507),(330,526),(283,550),(232,538),(205,508),(175,462)]),
    (56,[(249,451),(275,436),(304,439),(332,453),(343,475),(337,492),
         (316,506),(286,518),(262,507),(247,481)]),
    (59,[(288,483),(295,476),(302,482),(301,489),(296,494),(290,491)]),
]
MILESTONES = {'station':11,'taganka':17,'kremlin':35,'arbat':50,'west':60}


@lru_cache(maxsize=1)
def timeline():
    m=atlas()
    ids=m.cells
    n=int(ids.max())+1
    areas=np.maximum(1,np.bincount(ids.ravel(),minlength=n))
    history=[]
    for _,region in KEYS:
        mask=np.zeros((H,W),np.uint8)
        coords=np.array(region,np.int32)-[X0,Y0]
        cv2.fillPoly(mask,[coords.astype(np.int32)],1)
        signed = (cv2.distanceTransform(mask,cv2.DIST_L2,5)
                  - cv2.distanceTransform(1-mask,cv2.DIST_L2,5))
        history.append(np.bincount(ids.ravel(),weights=signed.ravel(),minlength=n)/areas)
    sides=np.minimum.accumulate(np.stack(history),axis=0)
    moments=np.array([t*FPS for t,_ in KEYS],dtype=float)
    desired=np.zeros(n)
    for k in range(1,n):
        hits=np.flatnonzero(sides[:,k]<=0)
        if not len(hits):
            desired[k]=moments[-1]
            continue
        j=int(hits[0])
        if j==0:
            desired[k]=moments[0]
        else:
            a,b=sides[j-1:j+1,k]
            desired[k]=moments[j-1]+(moments[j]-moments[j-1])*a/(a-b)
    # 电讯帧享有独立位置，前一帧保持原色。其余街坊每次只交接一个。
    locked={m.places[key]:s*FPS for key,s in MILESTONES.items()}
    loose=[k for k in range(1,n) if k not in locked]
    # 沿图幅东缘显出第一个街区。恢复交火时同样给首块一个完整画面。
    first=int(ids[257-Y0,1005-X0])
    locked[first]=4*FPS
    loose.remove(first)
    resume=min((k for k in loose if desired[k]>=27*FPS),key=desired.__getitem__)
    locked[resume]=27*FPS
    loose.remove(resume)
    # 相邻的两块若落在同一分期轮廓内，先画已有同色邻街的一块。
    # 视野外伸入图框的街坊可以自行起笔。
    adjacent=neighbours(ids)
    rim=set(np.concatenate((ids[0],ids[-1],ids[:,0],ids[:,-1])))
    for k,t in locked.items():
        desired[k]=t
    for k in sorted(loose,key=desired.__getitem__):
        if k in rim or not adjacent[k]:
            continue
        prior=min(desired[j] for j in adjacent[k])
        if prior>=desired[k]:
            desired[k]=prior+16
    arrivals = np.full(n,TOTAL+1,dtype=np.int32)
    for k,t in locked.items():
        arrivals[k]=t
    # 将相近的美术关键帧摊开，保证每块独占一帧。暂停区间两端均留观察时间。
    bounds=(4,11,17,19,27,35,45,50,56,59)
    for start,stop in zip(bounds,bounds[1:]):
        if start==19:
            continue
        a,b=start*FPS,stop*FPS
        group=sorted((k for k in loose if a<=desired[k]<b or (stop==59 and desired[k]>=b)),key=desired.__getitem__)
        if not group:
            continue
        gutter=10
        spacing=min(12,(b-a-2*gutter)//max(1,len(group)))
        last=a+gutter-spacing
        for i,k in enumerate(group):
            natural=(i+1)/(len(group)+1)
            slot=round(.52*desired[k]+.48*(a+natural*(b-a)))
            upper=b-gutter-spacing*(len(group)-i-1)
            arrivals[k]=max(last+spacing,min(slot,upper))
            last=arrivals[k]
    assert (arrivals[1:]<TOTAL).all() and len(np.unique(arrivals[1:]))==n-1
    assert np.all((arrivals[1:]<19*FPS)|(arrivals[1:]>=27*FPS))
    order=np.argsort(arrivals)[:-1]
    return arrivals,order
