"""从工程收藏的 1974 年莫斯科图幅提取闭合街块。坐标均为原图幅像素。"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import json

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
SERIES = HERE.parents[2]
SCAN = SERIES / '第三版/制作工程/地图制图/莫斯科'
DATA = SERIES / '第七版/制作工程/detail-legacy/map-data'
X0, Y0, W, H = 170, 108, 870, 587
CROP = np.s_[Y0:Y0+H, X0:X0+W]
SIZE = (1436, 968)

# 补描被旧图的街名、地铁符号和铁路站名遮住的印线。仅作历史街图分面。
RESTORED = (
    [(864,75),(888,114),(912,142),(945,149),(981,145),(1032,132),(1072,137)],
    [(838,70),(863,121),(889,166),(897,198),(908,231),(917,265),(926,309),(934,343),(941,377),(941,400)],
    [(797,145),(829,162),(851,181),(866,208),(878,236),(890,271),(902,304),(908,338)],
    [(769,198),(799,207),(842,205),(890,191),(929,177),(968,161),(1006,145),(1056,125)],
    [(817,243),(845,232),(874,222),(909,208),(941,199),(968,185),(1006,163),(1047,145)],
    [(848,275),(881,259),(913,242),(940,231),(966,226),(1006,219),(1055,209)],
    [(877,295),(912,285),(944,274),(965,255),(988,230),(1023,195),(1051,178)],
    [(907,321),(944,308),(977,302),(1006,299),(1037,293),(1060,292)],
    [(969,113),(985,141),(991,167),(1006,194),(1015,223),(1026,254),(1042,279)],
    [(943,179),(953,202),(961,224),(966,249),(974,273),(976,300),(981,322)],
    [(967,324),(960,345),(961,375),(970,399),(988,420),(1012,437),(1046,454)],
    [(915,376),(936,378),(957,391),(977,412),(996,436),(1007,454),(1014,478)],
    [(908,406),(936,411),(949,422),(966,453),(978,476),(997,495)],
    [(164,193),(217,202),(251,211),(282,230),(315,251),(340,261)],
    [(176,167),(215,175),(253,182),(294,199),(324,212),(349,223)],
    [(171,255),(206,261),(238,269),(271,282),(292,291),(320,304)],
    [(186,119),(183,152),(179,181),(170,218),(162,247)],
    [(279,119),(275,151),(265,189),(257,223),(247,258),(239,300)],
    [(203,377),(221,365),(247,354),(267,345),(292,337),(314,333)],
    [(333,557),(367,533),(403,514),(436,500)],
    [(367,593),(398,567),(421,550),(454,528)],
    [(366,675),(383,646),(402,622),(423,599),(448,576)],
    [(190,616),(225,603),(257,592),(282,583),(299,577)],
    [(454,366),(481,354),(511,339),(531,325)],
    [(473,377),(494,368),(512,359),(541,347)],
    [(515,477),(489,466),(467,456),(443,445)],
    [(396,480),(413,455),(429,430),(441,414)],
    [(585,368),(600,356),(628,341),(647,330),(677,315)],
    [(636,366),(649,352),(664,341),(680,326),(691,310)],
    [(673,403),(702,417),(727,432),(748,447),(770,464)],
    [(708,372),(729,385),(751,397),(784,414),(811,429)],
    [(723,508),(714,538),(705,577),(703,610),(708,647)],
    [(759,531),(776,561),(785,592),(793,626),(799,665)],
)
# 三个易手电讯，以及西城最后一处街块，均落在独立的陆地面上。
PLACES = {
    'station': ('库尔斯克车站', (949,349)), 'taganka': ('塔甘卡广场',(874,602)),
    'kremlin': ('克里姆林宫',(582,446)), 'arbat': ('阿尔巴特街',(416,449)),
    'west': ('斯摩棱斯克广场',(295,486)),
}
MIN_FACE = 1370


def neighbours(ids):
    """共边像素数。不把只在角点接触的街块合并，水面没有街块编号。"""
    count = int(ids.max())+1
    joined = []
    for a,b in ((ids[:,:-1],ids[:,1:]),(ids[:-1],ids[1:])):
        touch = (a!=b)&(a>0)&(b>0)
        lo, hi = np.minimum(a[touch],b[touch]), np.maximum(a[touch],b[touch])
        joined.append(lo.astype(np.int64)*count+hi)
    keys, lengths = np.unique(np.concatenate(joined),return_counts=True)
    graph = {k:{} for k in np.unique(ids) if k}
    for key,n in zip(keys,lengths):
        a,b = divmod(int(key),count)
        graph[a][b] = graph[b][a] = int(n)
    return graph


def simplify_cells(ids, fixed):
    labels = np.arange(ids.max()+1)
    areas = np.bincount(ids.ravel())
    graph = neighbours(ids)
    for cell in sorted(graph, key=areas.__getitem__):
        if areas[cell]>=MIN_FACE or cell in fixed or cell not in graph:
            continue
        choices = [k for k in graph[cell] if k not in fixed]
        if not choices:
            continue
        other = max(choices,key=graph[cell].get)
        labels[labels==cell] = other
        areas[other] += areas[cell]
        for k,n in graph.pop(cell).items():
            graph[k].pop(cell)
            if k!=other:
                graph[k][other] = graph[other][k] = graph[k].get(other,0)+n
    _,small = np.unique(labels[ids],return_inverse=True)
    return small.reshape(ids.shape).astype(np.uint16)


def close_streets(mask):
    repair = mask.copy()
    for angle in np.arange(0,180,15):
        ink = np.zeros((13,13),np.uint8)
        v = 5.7*np.array([np.cos(np.radians(angle)),np.sin(np.radians(angle))])
        cv2.line(ink,np.rint(6-v).astype(int),np.rint(6+v).astype(int),1)
        repair = np.maximum(repair,cv2.morphologyEx(mask,cv2.MORPH_CLOSE,ink))
    return repair


def river_banks(points, blue, half_width, limits):
    """沿旧街图河心读两岸蓝墨边，平滑掉桥名的断口，返回闭合的水面。"""
    dist=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
    steps=np.linspace(0,dist[-1],max(4,round(dist[-1]/2.5)+1))
    mid=np.column_stack([np.interp(steps,dist,axis) for axis in points.T])
    tangent=np.gradient(mid,axis=0)
    normal=np.column_stack((-tangent[:,1],tangent[:,0]))
    normal/=np.maximum(.001,np.linalg.norm(normal,axis=1))[:,None]
    across=np.arange(-21,22)
    samples=mid[:,None,:]+normal[:,None,:]*across[None,:,None]
    x,y=samples.astype('f4').transpose(2,0,1)
    strip=cv2.remap(blue,x,y,cv2.INTER_NEAREST)>0
    widths=[]
    for side in (-1,1):
        match=strip & (side*across>=0)
        reach=np.max(np.where(match,side*across,-1),axis=1)
        reach=np.where(reach<1,half_width,reach)
        smooth=ndimage.gaussian_filter1d(ndimage.median_filter(np.clip(reach,*limits),size=11),3)
        widths.append(mid+side*normal*smooth[:,None])
    return np.rint(np.vstack((widths[0],widths[1][::-1]))*16).astype('i4')


@dataclass
class Atlas:
    cells: np.ndarray
    road: np.ndarray
    avenues: np.ndarray
    water: np.ndarray
    parks: np.ndarray
    palace: np.ndarray
    places: dict


@lru_cache(maxsize=1)
def atlas():
    original = np.asarray(Image.open(SCAN/'1974-central.jpg').convert('RGB'),dtype='f4')
    r,g,b = original.transpose(2,0,1)
    ink = (np.clip((b-124)/69,0,1)*np.clip((93-r+b)/55,0,1)*
           np.clip((r+15-b)/19,0,1)*np.clip((r-158)/38,0,1))
    blocked = close_streets((ink>.25).astype('u1'))
    thin = np.zeros(blocked.shape,np.uint8)
    avenues = np.zeros_like(thin)
    water_ink = np.zeros_like(thin)
    blue = ((b>r+6)&(b>g)&(b>145)&(g>128)).astype('u1')
    blue = cv2.morphologyEx(blue,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    palace = np.zeros_like(thin)
    reg = np.load(SCAN/'registration.npy')
    data = json.loads((DATA/'moscow-v31.geojson').read_text())
    for f in data['features']:
        kind,key = (f['properties'][k] for k in ('kind','key'))
        if kind not in ('avenue','water','ring','landmark'):
            continue
        geom = f['geometry']
        paths = geom['coordinates'] if geom['type'] in ('Polygon','MultiLineString') else [geom['coordinates']]
        for path in paths:
            p = ((np.asarray(path)-[37.62,55.752])*[8500,-15000]) @ reg[2:].reshape(2,2).T + reg[:2]
            q = np.rint(p*16).astype(np.int32)
            if kind=='landmark':
                cv2.fillPoly(palace,[q],255,cv2.LINE_AA,shift=4)
            elif kind=='water':
                # 图幅里另有同名的排水运河分支，两端都在南岸。
                canal = key=='moskva' and p[:,0].min()>450 and p[:,1].min()>500
                width, limits = (2.6,(2.,4.5)) if key=='yauza' else (4.,(3.,6.)) if canal else (8.,(5.5,13.))
                banks=river_banks(p,blue,width,limits)
                cv2.fillPoly(water_ink,[banks],255,cv2.LINE_AA,shift=4)
            else:
                cv2.polylines(avenues,[q],False,230 if kind=='ring' else 165,2,cv2.LINE_AA,shift=4)
    for path in RESTORED:
        cv2.polylines(thin,[np.array(path,np.int32)],False,200,1,cv2.LINE_AA)
    wet = (water_ink>127).astype('u1')
    # 市中心地标使用现有图层的宫墙外轮廓，每一帧只有一个归属。
    keep = (palace[CROP]>127) & ~wet[CROP].astype(bool)
    barriers = blocked | (thin>55) | (avenues>50) | wet
    barriers[CROP] |= keep
    _,parts,stats,_ = cv2.connectedComponentsWithStats((1-barriers[CROP]).astype('u1'),connectivity=4)
    retained = np.flatnonzero(stats[:,4]>65)
    seeds = np.where(np.isin(parts,retained) & (parts>0),parts,0)
    dry = (~wet[CROP].astype(bool)) & ~keep
    plates,banks = cv2.connectedComponents(dry.astype('u1'),connectivity=4)
    fill = np.zeros(dry.shape,np.int32)
    top = int(parts.max())+1
    for bank in range(1,plates):
        here = banks==bank
        if (seeds[here]>0).any():
            iy,ix = ndimage.distance_transform_edt(~(here&(seeds>0)),return_distances=False,return_indices=True)
            fill[here] = seeds[iy[here],ix[here]]
        else:
            fill[here] = top
            top+=1
    fill[keep] = top
    protected = {top}
    cells = simplify_cells(fill,protected)
    places = {k:int(cells[p[1]-Y0,p[0]-X0]) for k,(_,p) in PLACES.items()}
    assert len(set(places.values()))==len(places) and min(places.values())>0, places
    green = ((g>r-5)&(g>b+21)&(r>132)&(g>129)).astype('u1')
    green = cv2.morphologyEx(green,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    green = cv2.morphologyEx(green,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    # 街图采用选定样帧的旧图印墨。路名压过道路处留下的断笔也参与底纹。
    roads = np.maximum(ink,thin/330)
    return Atlas(cells,roads[CROP].astype('f4'),avenues[CROP]/255,wet[CROP],
                 green[CROP].astype('f4'),keep,places)
