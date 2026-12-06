"""For the review cut, reconstruct the absent political raster from the project's geographic outlines."""
import gzip,json,sys,os,csv
from pathlib import Path
import cv2,numpy as np
HERE=Path(__file__).resolve().parent
CORE=HERE.parent/'制作工程'
sys.path.insert(0,str(CORE))
import eastmap as e

class ReviewAtlas(e.EastMap):
    def _region_labels(self,d,owner,date,occupied):
        if date>=e.KAZAKH_ACCESSION:
            return super()._region_labels(d,owner,date,occupied)
        class BeforeAccession:
            def text(self,xy,s,**kwargs):
                d.text(xy,'哈萨克' if s=='哈萨克 SSR' else s,**kwargs)
        return super()._region_labels(BeforeAccession(),owner,date,occupied)

    def _terrain_shade(self):
        # Natural Earth relief registered to the production atlas, with no political colours.
        with np.load(HERE / '地形阴影.npz') as data:
            shade = data['shade'].astype('int16')
        ratio = self.metres / 2630
        x = (self.xx - self.width / 2) * ratio + shade.shape[1] / 2
        y = (self.yy - self.height / 2) * ratio + shade.shape[0] / 2
        return cv2.remap(shade, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _physical(self):
        with gzip.open(HERE.parent/'东欧全局推进试剪/自然地理.json.gz','rt',encoding='utf8') as f:
            geo=json.load(f)
        z=np.zeros((self.height,self.width),'u1');land=z.copy();lakes=z.copy();rivers=z.copy()
        self.iso={}
        for iso,g in geo['admin_0_countries']:
            dest=z.copy();self._fill(dest,e.geometry_parts(g,'Polygon'),255)
            land|=dest;self.iso[iso]=self.iso.get(iso,False)|(dest!=0)
        for _,g in geo['lakes']:self._fill(lakes,e.geometry_parts(g,'Polygon'),255)
        land[lakes!=0]=0
        for _,g in geo['rivers_lake_centerlines']:
            for line in e.geometry_parts(g,'LineString'):
                px=self._path(line)
                if px is not None:cv2.polylines(rivers,[px],False,130,1,cv2.LINE_AA,4)
        self.iso={k: v for k,v in self.iso.items()}
        relief=self._terrain_shade()
        shore=cv2.distanceTransform((land==0).astype('u1'),cv2.DIST_L2,3)
        grid=(np.minimum(np.abs((self.lon+2.5)%5-2.5)*.6,np.abs((self.lat+2.5)%5-2.5))<.023).astype('u1')*70
        shallow=(9*np.exp(-shore/12)).astype('u1')
        detailed = self.romanian_layers
        weight = detailed['display'].astype('float32') / 255
        inside = weight > .5
        land[inside] = detailed['land'][inside]
        for key, layer in (('shallow', shallow), ('rivers', rivers), ('shade', relief), ('grid', grid)):
            layer[:] = np.rint(layer * (1 - weight) + detailed[key] * weight)
        return land,shallow,rivers,relief,grid
    def _jurisdictions(self):
        co=self.iso;l=self.lon;a=self.lat;sh=self._shape
        t=np.full(a.shape,e.SWE,'u1')
        for iso,m in co.items():t[m]=e.COUNTRY.get(iso,e.SWE)
        rus=co['RUS'];uk=co['UKR'];blr=co['BLR']
        def eastline(points):
            p=sorted(points,key=lambda v:v[1]);return np.interp(a,[v[1] for v in p],[v[0] for v in p])
        east=eastline(e.MOS_EAST)+1.25*np.exp(-((a-51.65)/1.5)**2)
        t[rus&(l<east)]=e.MOS
        t[rus&(a<50.0)&(l<49.5)]=e.CAU
        t[rus&(a<49.9)&(l<41.1)]=e.UKR
        t[rus&(a>60.4)&(l<eastline(e.FIN_EAST))]=e.FIN
        t[rus&(a<60)&(l<eastline(e.OST_EAST))&(a>52.)]=e.OST
        t[co['ARM']]=e.ARM
        t[sh(e.CRIMEA)|sh(e.GOT_MAIN)]=e.GOT
        t[(sh(e.RO_TRANS)|sh(e.RO_N_BUK))&uk]=e.ROM
        t[sh(e.HU_CARPATHIA)&uk]=e.HUN
        t[co['POL']&((l<19.8)|((l<20.85)&(a>52.6))|((l<23.9)&(a>54.0)))]=e.REICH
        t[rus&(l<23.2)&(a<55.4)]=e.REICH
        t[sh(e.EAST_BELARUS)&blr]=e.OST
        # Local corrections from the same released geographic survey, with no cell-by-cell claim.
        survey=json.loads((CORE/'tno-prewar-provenance.json').read_text(encoding='utf8'))
        for p in survey['anchors']:
            role=p.get('raster_role',p['role']);role='POL0' if role=='GGN' else 'REICH' if role=='REICH_WEST' else role
            if not hasattr(e,role):continue
            x,y=map(round,self.project(p['lon'],p['lat']))
            if 0<=x<self.width and 0<=y<self.height and t[y,x]!=getattr(e,role):
                cv2.circle(t,(x,y),max(1,round(15e3/self.metres)),int(getattr(e,role)),-1)
        memel=sh([(20.75,55.8),(21.28,55.86),(21.63,55.28),(21.46,55.02),(20.8,55.03)])&co['LTU']
        t[memel]=e.REICH
        batum=self.apply_caucasus_borders(t)
        got=(t==e.GOT);crimea=sh(e.CRIMEA)&got
        uk = self.apply_romanian_borders(t, uk | got) & ~blr
        rom=(t==e.ROM)&uk;hun=(t==e.HUN)&uk
        est, lva, ltu = (co[key] & ~blr for key in ('EST','LVA','LTU'))
        baltic=est|lva|ltu
        return t,dict(ukr=uk,ukr_accession=uk&~rom&~hun,pol=t==e.POL0,mos=t==e.MOS,crimea=crimea,
            got=got,rom=rom,hun=hun,batum=batum,fin=t==e.FIN,rus=rus&~blr,blr=blr,est=est,lva=lva,
            ltu=ltu&~memel,ltu_handover=ltu,baltic=baltic,memel=memel,reich_1937=t==e.REICH)

def make():
    fonts=Path(os.environ['WINDIR'])/'Fonts';e.CJK=str(fonts/'msyh.ttc');e.LATIN=str(fonts/'consola.ttf')
    cv2.setNumThreads(1)
    return ReviewAtlas(858,578)

if __name__=='__main__':
    a=make()
    rows=list(csv.DictReader((HERE.parent/'突出部战局修订稿/制作工程/剪辑表.tsv').open(encoding='utf8'),delimiter='\t'))
    for d in dict.fromkeys(r['date'] for r in rows):
        b=a._state(d)
    print('verified through',d,b.shape)
