"""第七版原界面精简正片：只重新定时和绘制地图中的状态。"""
import argparse
import csv
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cached_property, lru_cache
from pathlib import Path
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import imageio_ffmpeg

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'弗罗洛沃局部试剪/原界面'))
import 原片段 as ref
from 原片段 import shared, film, cut, bs, war_entry, e, DF
from detail6 import ACCESSION, BATUMI, accession_card, batumi
from 替换电讯标题 import X as EVENTS_X, Y as EVENTS_Y, heading_patch

FF=imageio_ffmpeg.get_ffmpeg_exe()
SAMPLE=10
FPS=30
MAP_LEFT, MAP_Y = film.MAP_XY
MAP_WIDTH, MAP_HEIGHT = film.MAP_SIZE
MAP_RIGHT = MAP_LEFT + MAP_WIDTH
MAP_TOP = 17
NORTH_HEIGHT = MAP_Y - MAP_TOP
NORTH_BLEND = 48
NORTH_SEAM = Image.fromarray(np.linspace(255, 0, NORTH_BLEND, dtype='uint8')[:, None]).resize(
    (MAP_WIDTH, NORTH_BLEND), Image.Resampling.NEAREST)
CUR=tuple(cut.STARTS)+(cut.TOTAL,)
BEGIN=tuple(next(i for i,c in enumerate(cut.CUES) if c.chapter==ch) for ch in range(1,8))+(len(cut.CUES),)
DON_IND=frozenset(ref.IND)
KEY={
    '1975.05.01':6, '1975.07.14':5, '1975.10.24':7, '1975.11.03':7, '1975.11.07':10, '1975.11.18':8, '1975.11.26':7,
    '1976.04.22':7, '1976.06.17':7, '1976.08.25':6, '1976.09.04':7,
    '1977.03.18':7,'1977.03.28':9,'1977.08.26':5,'1977.08.31':6,'1977.09.05':6,'1977.09.18':4,
    '1977.11.15':7,'1978.10.01':11,
}
def seconds(i,c):
    if i in DON_IND:return (7,7,5,6,7)[ref.IND.index(i)]
    old=(c.end-c.start)//cut.FPS
    pace=.61 if c.view in ('rockall','white_house') or len(c.text)<29 else .65
    return max(3.25,round(old*pace*2)/2,KEY.get(c.date,0),
               6 if c.view=='kuban' else 0)

CUT=np.rint(np.cumsum([0]+[seconds(i,c) for i,c in enumerate(cut.CUES)])*SAMPLE).astype(int).tolist()
TOTAL=CUT[-1]/SAMPLE
def tsv():
    with (HERE/'放映时间表.tsv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n')
        w.writerow(['章节','起始秒','结束秒','剧情日期','电讯'])
        for i,c in enumerate(cut.CUES):
            w.writerow([c.chapter,f'{CUT[i]/SAMPLE:.1f}',f'{CUT[i+1]/SAMPLE:.1f}',c.date,c.text])

def clock(k):
    i=bisect_right(CUT,k)-1
    c=cut.CUES[i];frac=(k-CUT[i])/(CUT[i+1]-CUT[i])
    old=c.start+int(frac*(c.end-c.start))
    return i,old

def extend_main_map(image, north):
    # Replace the retired time strip and join the map at its original scale.
    image.paste(film.BG, (0, 0, MAP_RIGHT + 10, MAP_Y))
    image.paste(north.crop((0, 0, MAP_WIDTH, NORTH_HEIGHT)), (MAP_LEFT, MAP_TOP))
    overlap = north.crop((0, NORTH_HEIGHT, MAP_WIDTH, NORTH_HEIGHT + NORTH_BLEND))
    image.paste(overlap, (MAP_LEFT, MAP_Y), NORTH_SEAM)

    left, right, top = MAP_LEFT - 2, MAP_RIGHT + 1, MAP_TOP - 2
    join = MAP_Y + 6
    draw = ImageDraw.Draw(image)
    draw.rectangle((left, top, MAP_LEFT - 1, join), fill=film.BG)
    draw.rectangle((MAP_RIGHT, top, right, join), fill=film.BG)
    draw.polygon([(left, top), (left + 6, top), (left, top + 6)], fill=film.BG)
    draw.polygon([(right, top), (right - 6, top), (right, top + 6)], fill=film.BG)
    draw.line([(left, join), (left, top + 6), (left + 6, top),
               (right - 6, top), (right, top + 6), (right, join)], fill=film.EDGE)

def score(sf,out):
    import 剪辑配乐 as s
    from tinysoundfont import Synth
    old=s.bulletin_times(s.HERE/'剪辑表.tsv')
    groups=s.score_phrases(old)
    music=s.reorchestrate(json.loads(s.NOTES.read_text()),groups)
    # Keep a consistent tempo within each phrase and synchronize the next phrase
    # to the new narrative cue. Pitch and original dynamics are unchanged.
    anchors=np.array([a for a,b in groups]+[900.])
    mapped=np.interp(anchors,np.array(CUR)/cut.FPS,np.array(CUT)/SAMPLE)
    rate=44100;syn=Synth(gain=-5,samplerate=rate);bank=syn.sfload(str(sf))
    for ch,ins in enumerate(music['instruments']):
        drum=ins.get('percussion',False)
        syn.program_select(ch,bank,128 if drum else 0,0 if drum else ins['program'],is_drums=drum)
        syn.control_change(ch,10,round(64+60*ins['pan']))
        syn.control_change(ch,7,min(127,round(112*ins['gain']**.5)))
    af=f'highpass=f=28,loudnorm=I=-19:TP=-1.8:LRA=14,afade=t=in:d=.35,afade=t=out:st={TOTAL-2.4:.2f}:d=2.4'
    cmd=[FF,'-v','error','-f','f32le','-ar',str(rate),'-ac','2','-i','pipe:0','-af',af.replace('d=.35','d=0.35'),'-ar','48000','-c:a','aac','-b:a','192k',str(out)]
    times=np.interp([v['time'] for v in music['events']],anchors,mapped)
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        pos=0
        def emit(stop):
            nonlocal pos
            while pos<stop:
                b=min(8192,stop-pos);p.stdin.write(syn.generate_simple(b));pos+=b
        for ev,t in zip(music['events'],times):
            emit(round(rate*t));ch,key,vel=ev['track'],ev['key'],ev['velocity']
            if vel:syn.noteon(ch,key,vel)
            else:syn.noteoff(ch,key)
        emit(round(rate*TOTAL));p.stdin.close()
        if p.wait():raise RuntimeError('配乐导出失败')

class Player:
    def __init__(self,path):
        self.cap=cv2.VideoCapture(str(path))
        if not self.cap.isOpened():raise ValueError(path)
        self.n=-1;self.image=None
    def at(self,index):
        if index==self.n and self.image is not None:return self.image
        if index<self.n or index-self.n>80:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES,index);self.n=index-1
        while self.n<index:
            if not self.cap.grab():raise RuntimeError(f'短片素材缺帧: {index}')
            self.n+=1
        ok,bgr=self.cap.retrieve()
        if not ok:raise RuntimeError(f'短片素材无法解码: {index}')
        self.image=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        return self.image

def atlas_with_polish_outline(path):
    trace=json.loads(path.read_text(encoding='utf8')) if path else None
    points=np.asarray(trace['west_and_north']+trace['closure'],dtype='i4') if trace else None
    class RegisteredAtlas(ref.Atlas):
        def _jurisdictions(self):
            owner,domains=super()._jurisdictions()
            if points is not None:
                clip=cv2.fillPoly(np.zeros_like(owner),[points],1).astype(bool)
                german=np.isin(owner,(e.REICH,e.POL0))
                area=self.iso['POL'] & german & (self.xx<587) & (self.yy<549)
                owner[area&~clip]=e.REICH
                owner[area&clip&(self.xx<465)]=e.POL0
                domains['pol']=owner==e.POL0
                domains['reich_1937']=owner==e.REICH
            return owner,domains
    return RegisteredAtlas

class PaddedAtlas(ref.ReviewAtlas):
    def _jurisdictions(self):
        owner, domains = super()._jurisdictions()
        # The archived political map fixes the northern extent of Moskowien.
        # The review atlas's approximate eastern boundary extends beyond it.
        with np.load(e.HERE / 'tno-prewar-ownership.npz') as survey:
            moskowien = survey['roles'].tolist().index('MOS')
            first_row = np.flatnonzero(np.any(survey['owner'] == moskowien, axis=1))[0]
        registered_y = (self.yy - self.height / 2) * self.metres / 2630 + MAP_HEIGHT / 2
        north = domains['mos'] & (registered_y < first_row)
        owner[north] = e.FREE
        domains['mos'][north] = False
        return owner, domains

class Film:
    def __init__(self,source,font,outline=None):
        self.a=ref.init(source,font,atlas_with_polish_outline(outline) if outline else ref.Atlas)
        for cached in (bs.ownership,bs.geography,bs.fields,bs.local_key,
                       film.ukraine_settlement_view,film.polish_settlement_view):
            cached.cache_clear()
        self.original=Player(source)
        path=next((HERE.parent/'莫斯科逐街区试剪').glob('*1080p60.mp4'))
        self.moscow=Player(path)
        # The military chart and its recovered wartime plate are identical to
        # the standalone Frolovo preview, but driven by the whole film clock.
        self.maps=ref.Film(self.a)
        caucasus = np.uint8(self.a.caucasus_registration != 0) * 255
        coast = cv2.dilate(self.a.coastline,np.ones((7,7),'uint8'))
        regional = cv2.max(self.a.romanian_layers['display'],cv2.GaussianBlur(caucasus,(13,13),2.4))
        self.geography_opacity = cv2.max(regional,cv2.GaussianBlur(coast,(5,5),.85))
        self.geography_mask = Image.fromarray(self.geography_opacity)
        cut.source_frame=self.maps.original_clock
        bs.theater=lambda beat,src:self.big
        cut.inset=lambda index,frame,src,base:self.small
        war_entry.main=lambda beat,opts:self.big
        shared.atl.FUSION=font
        shared.atl.MONO=film.MONO
        self.main_key=self.main_image=self.main_terrain=None
        self.north_state = None

    @cached_property
    def padded_atlas(self):
        return PaddedAtlas(self.a.width, self.a.height + 2 * e.CAUCASUS_VIEW_PAD)

    @cached_property
    def north_box(self):
        offset = (self.padded_atlas.height - MAP_HEIGHT) // 2
        return (0, offset - NORTH_HEIGHT, MAP_WIDTH, offset + NORTH_BLEND)

    @lru_cache(maxsize=12)
    def opening_north(self, day, count):
        atlas = self.padded_atlas
        return atlas._paint(atlas.territory, day, **war_entry._paint_options(count)).crop(self.north_box)

    @lru_cache(maxsize=1)
    def north_overview(self, src):
        atlas = self.padded_atlas
        beat = bisect_right(DF.BEAT_STARTS, src) - 1
        day = film.BEATS[beat].date
        owner = film.screen_control(beat, src, campaign=atlas)
        # Include the neighboring pixels that contribute to the painted edges.
        nearby = owner[:self.north_box[3] + 4]
        if self.north_state is not None:
            previous_day, previous_owner, previous_image = self.north_state
            if previous_day == day and np.array_equal(previous_owner, nearby):
                return previous_image
        image = atlas._paint(owner, day, palette=war_entry.WARTIME_PALETTE).crop(self.north_box)
        self.north_state = day, nearby.copy(), image
        return image

    @lru_cache(maxsize=24)
    def opening_map(self, day, count):
        owner = self.a.territory
        plate = self.a._paint(owner, day, **war_entry._paint_options(count))
        return self.a._map_markers(plate, owner, day, cities_only=True)

    def opening(self, index, frame):
        # Retain the original title and inserts, with the surveyed geography in
        # the same part of the map that is redrawn in later chapters.
        original = self.original.at(frame).copy()
        phase = war_entry.state_at(cut.ENTRY_FRAMES, frame)
        cue = cut.CUES[index]
        plate = war_entry.render(self.opening_map, cue.date, phase)
        original.paste(plate, film.MAP_XY, self.geography_mask)
        if cue.key == war_entry.CAUCASUS_DECLARATION:
            count, progress = phase
            local = self.caucasus_inset(index, count)
            if progress < 1:
                local = Image.blend(self.caucasus_inset(index, count - 1), local, progress)
            original.paste(local, film.VIEW_XY)
        elif cue.date in ACCESSION:
            original.paste(accession_card(cue.date, cities_only=True), film.VIEW_XY)
        elif cue.key in film.SECTOR_CROPS:
            main, _ = self.overview(cut.source_frame(index,frame))
            original.paste(film.regional_view(main,cue.date,cue.report,cities_only=True),film.VIEW_XY)
        return original

    @lru_cache(16)
    def overview(self,src):
        a=self.a;own=bs.ownership(src)
        day=film.BEATS[bisect_right(DF.BEAT_STARTS,src)-1].date
        show_don=DF.OPEN<=src<bs.DON_LABEL_END
        sig=(day,show_don,hash(own.tobytes()))
        if sig==self.main_key:return self.main_image,self.main_terrain
        # Keep the original colour for the Soviet interior east of the
        # peacetime border and distinguish the recently changed control zones.
        target=own.copy()
        assist=self.maps.cold&(target==e.FREE)
        target[assist]=e.MIL
        native=a._paint(target,day,palette=war_entry.WARTIME_PALETTE)
        changed=((self.maps.orig!=own)|(assist))&(a.land>=115)
        mask=cv2.dilate(changed.astype('u1')*255,np.ones((7,7),'u1'))
        if day>='1977.09.05':
            # A single consistent source shows the treaty lines and hatching
            # with no flashback to the earlier military colour underneath.
            terrain=native
        else:
            opacity = cv2.max(cv2.GaussianBlur(mask,(5,5),.85), self.geography_opacity)
            terrain=Image.composite(native,Image.fromarray(self.maps.clean),Image.fromarray(opacity))
        main=terrain.copy()
        a._map_markers(main,target,day,cities_only=True)
        if show_don:
            x,y=map(round,a.project(*DF.FROLOVO));d=ImageDraw.Draw(main)
            ink=(244,172,148) if own[y,x] in e.WAR_IDS else (200,205,187)
            d.ellipse((x-2,y-2,x+2,y+2),fill=ink,outline=(20,35,34))
            d.text((x-5,y+3),'弗罗洛沃',font=a.font[14],anchor='rt',fill=(222,224,205),
                   stroke_width=1,stroke_fill=(20,35,34))
        self.main_key,self.main_image,self.main_terrain=sig,main,terrain
        return main,terrain
    @lru_cache(16)
    def message(self,i):
        c=cut.CUES[i];im=Image.new('RGB',film.VIEW_SIZE,(15,34,37));d=ImageDraw.Draw(im)
        d.line((18,65,400,65),fill=film.EDGE)
        d.text((18,22),'白 宫 电 讯',fill=film.INK,font=film.font(film.FONT,27),anchor='lt')
        for j,line in enumerate(film.wrap(c.text,film.font(film.FONT,21),374)):
            d.text((18,89+j*30),line,fill=film.PALE,font=film.font(film.FONT,21),anchor='lt')
        d.text((18,264),c.date,fill=film.MUTED,font=film.font(film.MONO,18),anchor='lt')
        return im
    @lru_cache(12)
    def zubtsov(self,src):
        import zubtsov_view
        return zubtsov_view.render(src)
    def city(self,i,old):
        c=cut.CUES[i];u=(old-c.start)/(c.end-c.start)
        ranges={'1975.11.03':(0,10),'1975.11.07':(10,35),'1975.11.18':(35,60),'1975.11.26':(60,63.8)}
        a,b=ranges[c.date]
        if c.date in ('1975.11.07','1975.11.18'):b-=.23
        im=self.moscow.at(round((a+(b-a)*u)*60)).crop((16,77,1452,1045))
        return im.resize(film.VIEW_SIZE,Image.Resampling.LANCZOS)

    @lru_cache(maxsize=6)
    def caucasus_inset(self, index, count=None):
        cue = cut.CUES[index]
        beat = bisect_right(DF.BEAT_STARTS, cue.original) - 1
        options = {'palette': war_entry.WARTIME_PALETTE} if count is None else war_entry._paint_options(count)
        return film.draw_caucasus_view(beat, cue.report, source=self.padded_atlas, **options)

    def inset(self,i,old,src,big,terrain):
        c=cut.CUES[i];key=c.key
        if DF.OPEN<=src<cut.CUES[ref.IND[-1]+1].original:
            return bs.inset('don',src)
        if c.chapter==2 and c.date>='1975.11.03':return self.city(i,old)
        if c.view=='white_house':return self.message(i)
        if key == (e.BELARUS_FINAL_HANDOVER, 0):
            return film.belarus_settlement_chart(self.a, terrain)
        if key in film.CAUCASUS_BULLETINS:
            return self.caucasus_inset(i)
        if c.date in BATUMI:
            return batumi(c.date, cities_only=True)
        if c.view=='rockall' or key in shared.atl.CUES:
            progress=(old-c.start)/min(c.end-c.start,3*cut.FPS)
            return shared.atl.render(*key,progress=progress,size=film.VIEW_SIZE)
        if c.view=='zubtsov':return self.zubtsov(src)
        if c.view in bs.BOUNDS:return bs.inset(c.view,src)
        if key in film.UKRAINE_BULLETINS:
            return film.ukraine_settlement_chart(self.a,terrain,c.date,c.report)
        if key in {('1977.09.18',1),('1977.09.23',1)}:
            return film.polish_settlement_view(bisect_right(DF.BEAT_STARTS,src)-1,c.report,war_entry.WARTIME_PALETTE)
        return film.regional_view(big,c.date,c.report,cities_only=True)
    def frame(self,k):
        i,old=clock(k);c=cut.CUES[i]
        if c.chapter==1:
            image = self.opening(i,old)
            phase = war_entry.state_at(cut.ENTRY_FRAMES, old)
            north = war_entry.render(self.opening_north, c.date, phase)
        else:
            src=cut.source_frame(i,old)
            # Refresh the overview at 5 Hz. Use exact samples at bulletin changes.
            k0=max(CUT[i],k-k%2)
            old0=clock(k0)[1]
            overview_frame = cut.source_frame(i, old0)
            self.big,terrain=self.overview(overview_frame)
            self.small=self.inset(i,old,src,self.big,terrain)
            image = cut.composition(i,old)
            north = self.north_overview(overview_frame)
        extend_main_map(image, north)
        return image
    def verify(self):
        for k,need in ((CUT[ref.IND[2]]-1,True),(CUT[ref.IND[2]],False),
                       (CUT[ref.IND[4]]-1,False),(CUT[ref.IND[4]],None)):
            i,old=clock(k);src=cut.source_frame(i,old)
            w=DF._window(self.a)
            labs=cv2.connectedComponents(np.isin(bs.ownership(src)[w.crop],e.GERMAN_IDS).astype('u1'),connectivity=8)[1]
            t,r=[labs[DF.local_pixel(self.a,w.crop,pt)] for pt in (DF.FROLOVO,DF.REAR)]
            result=bool(t and t==r) if t else None
            print('Frolovo', k/SAMPLE,'connected',result,flush=True)
            assert result is need

        handover = next(CUT[i] for i, cue in enumerate(cut.CUES) if cue.date == e.ROMANIAN_HANDOVER)
        before, after = (
            bs.ownership(cut.source_frame(*clock(k))) for k in (handover - 1, handover)
        )
        dry = self.a.land > 115
        treaty = self.a.domains['rom'] & dry
        assert np.array_equal((before != after) & dry, treaty)
        assert np.all(before[treaty] == e.ROM) and np.all(after[treaty] == e.UKSSR)
        for lon, lat in ((30.723, 46.4825), (30.302, 46.148)):
            x, y = map(round, self.a.project(lon, lat))
            assert treaty[y, x], (lon, lat)
        print('Romanian handover', handover / SAMPLE, flush=True)

        caucasus, batumi = (next(CUT[i] for i, cue in enumerate(cut.CUES) if cue.key == key)
                            for key in ((e.CAUCASUS_HANDOVER, 2), (e.BATUMI_HANDOVER, 0)))
        prior, transferred, port_before, port_after = (
            bs.ownership(cut.source_frame(*clock(k))) for k in (caucasus - 1, caucasus, batumi - 1, batumi)
        )
        territory = self.a.caucasus_registration
        district = (territory == e.CAU) & dry
        neighbors = np.isin(territory, (e.TUR, e.ARM, e.IRN)) & dry
        assert np.any(prior[district] == e.CAU) and np.all(np.isin(prior[district], (e.CAU, e.MIL)))
        assert np.all(transferred[district] == e.ANNEX)
        assert np.array_equal(transferred[neighbors], territory[neighbors])
        port = self.a.domains['batum'] & dry
        assert np.array_equal((port_before != port_after) & dry, port)
        assert np.all(port_before[port] == e.TUR) and np.all(port_after[port] == e.BATUM)
        for city in ('kobuleti', 'keda', 'nakhchivan'):
            x, y = map(round, self.a.project(*e.CITIES[city][1:3]))
            assert transferred[y,x] == port_after[y,x] == e.TUR, city
        print('Caucasus and Batumi handovers', caucasus / SAMPLE, batumi / SAMPLE, flush=True)

def render_chapter(params, *, fps=FPS, events=False):
    ch,source,font,dest,outline,hotspots=params
    movie=Film(source,font,outline)
    frame=movie.frame
    if hotspots:
        from 前线余辉 import FrontPass
        protected=(movie.a.territory==e.ROM)|(movie.a.land<=115)
        front_pass=FrontPass(emphasis=True,protected=protected)
        base=frame
        def frame(k):
            rgb=np.array(base(k),dtype='u1')
            front_pass.apply(rgb,k)
            return rgb
    a,b=map(CUT.__getitem__,BEGIN[ch:ch+2])
    pending=dest.with_name(dest.stem+'.working.mp4')
    encoder = (['-c:v','h264_videotoolbox','-q:v','76','-allow_sw','1','-bf','0']
               if sys.platform == 'darwin'
               else ['-c:v','h264_nvenc','-preset','p4','-rc','vbr','-cq','18','-b:v','0'])
    cmd=[FF,'-v','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-framerate',str(SAMPLE),'-i','pipe:0',
         '-vf',f'scale=out_color_matrix=bt709,format=yuv420p,fps={fps}',*encoder,
         '-g',str(fps*4),'-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709',
         '-bsf:v','h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1',
         '-video_track_timescale','60000','-an','-y',str(pending)]
    print('start',ch+1,a/SAMPLE,b/SAMPLE,flush=True)
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        try:
            for k in range(a,b):
                image = frame(k)
                if events:
                    if not isinstance(image, Image.Image):
                        image = Image.fromarray(image)
                    image.paste(heading_patch(font,image.getpixel((1730,46))), (EVENTS_X,EVENTS_Y))
                p.stdin.write(image.tobytes())
                if (k-a+1)%(SAMPLE*30)==0:print('render',ch+1,(k-a+1)/SAMPLE,flush=True)
            p.stdin.close()
            if p.wait():raise RuntimeError(f'章节 {ch+1} 编码失败')
        except BaseException:
            if p.poll() is None:p.kill()
            raise
    pending.rename(dest)
    return ch

def finish(stage,out):
    meta=stage/'chapter.txt'
    meta.write_text(';FFMETADATA1\n'+''.join(f'[CHAPTER]\nTIMEBASE=1/1000\nSTART={100*CUT[i]}\nEND={100*CUT[j]}\ntitle={title}\n'
            for i,j,(title,_) in zip(BEGIN,BEGIN[1:],cut.CHAPTERS)),encoding='utf8')
    concat=stage/'concat.txt'
    concat.write_text(''.join(f"file '{ch}.mp4'\n" for ch in range(7)),encoding='ascii')
    staged=stage/'master.mp4'
    subprocess.run([FF,'-v','error','-f','concat','-safe','1','-i',str(concat),'-i',str(stage/'score.m4a'),'-f','ffmetadata','-i',str(meta),
                    '-map','0:v','-map','1:a','-map_chapters','2','-c','copy','-metadata',
                    'title=伏尔加回声 · 第七版精简正片','-movflags','+faststart',str(staged)],check=True)
    staged.rename(out)

def main():
    p=argparse.ArgumentParser()
    for k in ('reference','font','sf','output','check','stage','poland-outline'):
        p.add_argument('--'+k,type=Path,required=k in ('reference','font'))
    p.add_argument('--romanian-outline',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--front-hotspots',action='store_true')
    p.add_argument('--events',action='store_true',help='直接以 EVENTS 标题合成画面')
    p.add_argument('--fps',type=int,choices=(30,60),default=FPS)
    p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args()
    print('runtime',TOTAL,'chapters',[CUT[x]/SAMPLE for x in BEGIN], 'dispatches',len(cut.CUES),flush=True)
    print('Frolovo',[(cut.CUES[i].date,CUT[i]/SAMPLE) for i in ref.IND],flush=True)
    if a.check:
        a.check.mkdir(exist_ok=True);m=Film(a.reference,a.font,a.poland_outline);m.verify()
        for i in range(len(cut.CUES)):
            im=m.frame(CUT[i])
            if a.events:
                im.paste(heading_patch(a.font,im.getpixel((1730,46))), (EVENTS_X,EVENTS_Y))
            if i in BEGIN or i in DON_IND or cut.CUES[i].view!='auto' or cut.CUES[i].chapter==2:
                im.resize((960,540),Image.Resampling.LANCZOS).save(a.check/f'{i:03d}.jpg',quality=88)
        print('checked 126 cues',flush=True)
    if not a.output:return
    if a.output.exists():raise FileExistsError(a.output)
    if not (HERE/'放映时间表.tsv').exists():tsv()
    stage=a.stage.resolve();stage.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        jobs=[pool.submit(render_chapter,(ch,a.reference,a.font,stage/f'{ch}.mp4',a.poland_outline,a.front_hotspots),
                          fps=a.fps,events=a.events) for ch in range(7) if not (stage/f'{ch}.mp4').exists()]
        if not (stage/'score.m4a').exists():score(a.sf,stage/'score.m4a')
        for future in as_completed(jobs):print('done',future.result()+1,flush=True)
    finish(stage,a.output.resolve())
    print(a.output.resolve(),flush=True)

if __name__=='__main__':main()
