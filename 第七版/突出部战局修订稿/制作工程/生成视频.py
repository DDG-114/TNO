"""按剪辑表重排连续战线、战地电讯及档案插镜。"""
import argparse
from bisect import bisect_left, bisect_right
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent.parent / '制作工程'
sys.path.insert(0, str(SOURCE))
import film6 as film
import north_atlantic_revision as north_atlantic
import battle_screen
import war_entry
import white_house

FPS = film.FPS
CHAPTERS = (
    ('哈萨克加盟与三线开战', 93), ('钟声行动与莫斯科围城', 60),
    ('圣彼得堡与祖布佐夫', 175), ('乌克兰战役与罗科尔对峙', 185),
    ('黑海登陆与波兰接防', 190), ('最后通牒', 65), ('停火与新国界', 132),
)
OUTPUT = HERE.parent / '伏尔加回声_全片战线修订版_1080p60.mp4'
BEAT_STARTS = tuple(b.start for b in film.BEATS)


@dataclass(frozen=True)
class Cue:
    chapter: int
    date: str
    report: int
    start: int
    end: int
    original: int
    view: str
    text: str

    @property
    def key(self):
        return self.date, self.report


def dispatch_frame(day, report):
    if day in film.REPORT_TIMES:
        return film.REPORT_TIMES[day][report]
    # 新增的6月29日前线电讯读取原地图时钟，正好处在6月27日和7月3日之间。
    if (day, report) == ('1977.06.29', 0):
        ordinal = date.fromisoformat(day.replace('.','-')).toordinal()
        return bisect_left(range(film.BEATS[-1].end), ordinal, key=film.CLOCK.day)
    raise ValueError(f'缺少战报日期对应的地图帧　{day} {report}')


def load_cues():
    cues = []
    elapsed = 0
    with (HERE / '剪辑表.tsv').open(encoding='utf-8', newline='') as source:
        for row in csv.DictReader(source, delimiter='\t'):
            day, report = row['date'], int(row['report'])
            end = elapsed + int(row['seconds']) * FPS
            cues.append(Cue(int(row['chapter']), day, report, elapsed, end,
                            dispatch_frame(day,report), row['view'], row['text']))
            elapsed = end
    if not cues or cues[0].original != 0 or not all(a.original < b.original and a.chapter <= b.chapter
                                                    for a,b in zip(cues,cues[1:])):
        raise ValueError('战报源时间须依次递增')
    for i,(_,seconds) in enumerate(CHAPTERS,1):
        if sum(c.end-c.start for c in cues if c.chapter==i) != seconds*FPS:
            raise ValueError(f'第{i}章时长与剪辑表不符')
    return tuple(cues)


CUES = load_cues()
STARTS = tuple(c.start for c in CUES)
TOTAL = CUES[-1].end
ENTRY_FRAMES = war_entry.schedule(
    next(cue.start for cue in CUES if cue.key == war_entry.DECLARATION),
    next(cue.start for cue in CUES if cue.key == war_entry.CAUCASUS_DECLARATION),
)


def source_frame(index, frame):
    cue = CUES[index]
    stop = CUES[index+1].original if index+1 < len(CUES) else film.BEATS[-1].end
    # 同日两项领土或战斗消息合并时，首报前的状态保留至新电讯上屏。
    if index+1 < len(CUES) and CUES[index+1].key in {
        ('1977.05.21',1), ('1977.09.28',1), ('1977.10.04',2),
    }:
        stop = film.REPORT_TIMES[CUES[index+1].date][0]
    hold = 3*FPS if cue.key == ('1977.09.05',0) else 0
    run = cue.end - cue.start - hold
    position = max(0, frame - cue.start - hold)
    if cue.view == 'final':
        return cue.original
    # 映射两端的实际帧，使接管电讯前一帧仍能看到原来的主权和战线。
    return cue.original + (stop - 1 - cue.original) * position // max(1,run-1)


@lru_cache(maxsize=8)
def panel(index, quiet=False):
    canvas = film.fixed_panel(0).copy()
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((1478,85,1897,679),fill=film.PANEL)
    face, day_face = film.font(film.FONT,24),film.font(film.MONO,17)
    y = 110
    rows = CUES[index:index+1] if quiet else CUES[max(0,index-2):index+1]
    for i,cue in enumerate(rows):
        lines = film.wrap(cue.text,face,356)
        date_top = y + 34*len(lines) + 8
        current = i == len(rows)-1
        if current:
            draw.rectangle((1480,y-13,1892,date_top+28),fill=(17,38,41))
            draw.line((1480,y-13,1480,date_top+28),fill=(94,168,154),width=1)
        else:
            draw.line((1488,date_top+34,1881,date_top+34),fill=film.FAINT)
        ink = film.INK if current else film.MUTED
        draw.line((1491,y+12,1502,y+12),fill=ink,width=2)
        for j,line in enumerate(lines):
            draw.text((1513,y+j*34),line,font=face,fill=ink,anchor='lt')
        draw.text((1513,date_top),f'[{cue.date}]',font=day_face,fill=(128,173,169),anchor='lt')
        y = date_top + 56
    if y >= 669:
        raise ValueError(f'电讯超出右窗 {CUES[index].key}')
    return canvas


# 放映时间以秒计。档案影像使用素材本身的帧率，让动作和政治地图的时间分别前进。
ARCHIVES = {
    ('1975.06.06',0): (1,4.2,'mobilization.mp4',.6,'动员'),
    ('1975.07.14',0): (.65,3.9,'declaration.mp4',.9,'宣战广播'),
    ('1975.11.07',0): (4.8,5.0,'八分钟战役版/smolensk_reel.mp4',.3,'战地影像'),
    ('1975.11.26',0): (2.6,3.2,'liberation.mp4',1.4,'部队进城'),
    ('1977.05.21',1): (2.1,3.5,'combat.mp4',.3,'黑海战地影像'),
    ('1977.09.18',0): (1.4,2.5,'armistice.mp4',.9,'签字仪式'),
}


@lru_cache(maxsize=1)
def final_coast():
    atlas = film.caucasus_atlas()
    owner = atlas.control('1978.10.01')
    left,top,right,bottom = 746,652,1402,1070
    w,h = film.VIEW_SIZE
    scale = w/(right-left)
    ph = round((bottom-top)*scale)
    result = Image.new('RGB',(w,h),film.PANEL)
    result.paste(atlas._paint(owner,'1978.10.01',palette=war_entry.WARTIME_PALETTE).crop((left,top,right,bottom)).resize(
        (w,ph),Image.Resampling.LANCZOS),(0,0))
    draw=ImageDraw.Draw(result)
    for key,dx,dy,anchor in (('batumi',-5,4,'rt'),('tbilisi',6,-4,'lb'),('baku',-6,5,'rt'),
                             ('sochi',-5,-4,'rb'),('yerevan',6,4,'lt'),('grozny',-4,-4,'rb')):
        label,lon,lat,*_ = film.CITIES[key]
        x,y = atlas.project(lon,lat)
        x,y = round((x-left)*scale),round((y-top)*scale)
        draw.ellipse((x-2,y-2,x+2,y+2),fill=film.PALE)
        draw.text((x+dx,y+dy),label,font=film.font(film.FONT,16),anchor=anchor,fill=film.PALE,
                  stroke_width=1,stroke_fill=film.BG)
    draw.line((0,ph,w,ph),fill=film.EDGE)
    draw.text((12,(ph+h)//2),'1978 年 10 月　黑海东岸与高加索',fill=film.INK,
              font=film.font(film.FONT,16),anchor='lm')
    return result


def closing_mix(cue, frame):
    if cue.view != 'final':
        return 0.
    return max(0.,min(1.,(frame-(cue.end-8*FPS-36))/36))


def inset(index, frame, src, base):
    cue = CUES[index]
    elapsed = frame - cue.start
    if cue.key == (film.BELARUS_FINAL_HANDOVER, 0):
        return film.belarus_settlement_view(war_entry.WARTIME_PALETTE)
    if cue.key in ARCHIVES:
        start,duration,file,offset,title = ARCHIVES[cue.key]
        offset_frames = elapsed-round(start*FPS)
        if 0 <= offset_frames < round(duration*FPS):
            return film.footage_view(film.Archive(0,round(duration*FPS),file,offset,title),offset_frames)
    if cue.key == war_entry.CAUCASUS_DECLARATION:
        beat = bisect_right(BEAT_STARTS, src) - 1
        return war_entry.caucasus(beat, war_entry.state_at(ENTRY_FRAMES, frame))
    if ((cue.key == ('1977.01.22', 1) and elapsed >= 3*FPS)
            or (cue.key == ('1977.02.03', 0) and elapsed < 4*FPS)):
        return battle_screen.inset('smolensk', src)
    if cue.view in battle_screen.BOUNDS:
        return battle_screen.inset(cue.view, src)
    if cue.view == 'zubtsov':
        import zubtsov_view
        return zubtsov_view.render(src)
    # 停火先给陆上停火线三个放映秒，再切白宫对局势降级的回应。
    if cue.view == 'white_house' or (cue.key == ('1977.09.05',0) and elapsed >= 3*FPS):
        return white_house.render(*cue.key)
    if cue.view == 'rockall' or cue.key in north_atlantic.CUES:
        return north_atlantic.render(*cue.key,progress=film.progress_ease(min(1,elapsed/(3*FPS))))
    closing = closing_mix(cue,frame)
    if closing == 1:
        return final_coast()
    anchor = film.SHOTS[bisect_right(film.SHOT_TIMES,cue.original)-1]
    # 每封电讯沿用它自己的镜位。主图和镜内地貌仍读取同一个战线时钟。
    if anchor.footage is not None:
        raise ValueError(f'电讯起点不应是档案插镜 {cue.key}')
    view = film.local_view(anchor,src,base,film.motion_at(src),palette=war_entry.WARTIME_PALETTE,
                           cities_only=True)
    return Image.blend(view,final_coast(),closing) if closing else view


def composition(index, frame):
    cue = CUES[index]
    src = source_frame(index,frame)
    beat = bisect_right(BEAT_STARTS,src)-1
    if src < film.OPENING_BATTLE:
        base = war_entry.main(beat, war_entry.state_at(ENTRY_FRAMES, frame))
    else:
        base = battle_screen.theater(beat, src)
    if cue.date in film.AIR or cue.date in ('1975.07.14','1977.05.21'):
        base=base.copy()
        film.action_alert(base,*cue.key,cities_only=True)
    closing=closing_mix(cue,frame)
    if 0 < closing < 1:
        canvas=Image.blend(panel(index),panel(index,True),closing)
    else:
        canvas=panel(index,closing==1).copy()
    canvas.paste(film.date_strip(film.date_at(beat,src)),(34,22))
    progress=1.0 if closing==1 else min(1,frame/(TOTAL-8*FPS-1))
    x=227+(1424-227)*progress
    draw=ImageDraw.Draw(canvas)
    draw.line((227,40,x,40),fill=(68,126,118),width=2)
    draw.rectangle((x-2,37,x+2,43),fill=(147,213,197))
    canvas.paste(base,film.MAP_XY)
    canvas.paste(inset(index,frame,src,base),film.VIEW_XY)
    return canvas


def encode_cue(job):
    index,directory=job
    cue=CUES[index]
    path=directory/f'{index:03d}.mp4'
    args=['ffmpeg','-nostdin','-v','error','-y','-threads','1','-f','rawvideo','-pix_fmt','rgb24',
          '-s','1920x1080','-framerate',str(FPS),'-i','-','-an','-filter_threads','1',
          '-vf','scale=out_color_matrix=bt709,format=yuv420p','-color_range','tv','-colorspace','bt709',
          '-color_primaries','bt709','-color_trc','bt709','-c:v','h264_videotoolbox','-q:v','75',
          '-allow_sw','1','-profile:v','high','-g','120','-bf','0','-video_track_timescale','60000',str(path)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as encoder:
        try:
            for frame in range(cue.start,cue.end):
                encoder.stdin.write(composition(index,frame).tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f'编码失败　{cue.key}')
        except BaseException:
            encoder.kill()
            raise
    print(f'{index+1}/{len(CUES)}　{cue.date}',flush=True)
    return path


def score_for_cut():
    import 剪辑配乐 as score
    previous = HERE.parent.parent / '15分钟剪辑版' / '制作工程'
    old_audio = previous / 'score15.m4a'
    old_sheet = previous / '剪辑表.tsv'
    if old_audio.is_file() and old_sheet.is_file():
        old_phrases = score.score_phrases(score.bulletin_times(old_sheet))
        new_phrases = score.score_phrases(score.bulletin_times(HERE/'剪辑表.tsv'))
        if old_phrases == new_phrases:
            return old_audio
    score.build()
    return HERE/'score15.m4a'


def make_film(output):
    music=score_for_cut()
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='volga-15min-') as temp:
        directory=Path(temp)
        with ProcessPoolExecutor(max_workers=4) as workers:
            clips=list(workers.map(encode_cue,((i,directory) for i in range(len(CUES)))))
        manifest=directory/'cuts.ffconcat'
        lines=['ffconcat version 1.0']
        for cue,clip in zip(CUES,clips,strict=True):
            lines.extend([f'file {clip.name}',f'duration {(cue.end-cue.start)/FPS:.9f}'])
        manifest.write_text('\n'.join(lines)+'\n')
        tags=[';FFMETADATA1','title=伏尔加回声 · 全片战线修订版']
        start=0
        for name,seconds in CHAPTERS:
            tags.extend(('[CHAPTER]','TIMEBASE=1/60',f'START={start}',f'END={start+seconds*FPS}',f'title={name}'))
            start+=seconds*FPS
        metadata=directory/'chapters.ffmetadata'
        metadata.write_text('\n'.join(tags)+'\n')
        partial=directory/'final.mp4'
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-f','concat','-safe','0','-i',str(manifest),
                        '-i',str(music),'-f','ffmetadata','-i',str(metadata),'-map','0:v:0','-map','1:a:0',
                        '-map_metadata','2','-map_chapters','2','-c:v','copy','-c:a','copy',
                        '-bsf:v','h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1,'
                                 'setts=pts=N*1000:dts=N*1000:duration=1000:time_base=1/60000',
                        '-video_track_timescale','60000','-color_primaries','bt709','-color_trc','bt709',
                        '-colorspace','bt709','-movflags','+faststart+write_colr',str(partial)],check=True)
        assert_media(partial)
        import shutil
        # 在输出所在卷内替换，亦支持自定义到外置硬盘的路径。
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(prefix='.伏尔加回声-',suffix='.mp4',dir=output.parent,delete=False) as staging:
            upload=Path(staging.name)
        try:
            shutil.copy2(partial,upload)
            upload.replace(output)
        finally:
            upload.unlink(missing_ok=True)
        print(output,flush=True)


def assert_media(path):
    import json
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_chapters','-of','json',str(path)]))
    video,audio=info['streams'][:2]
    assert (video['width'],video['height'],video['avg_frame_rate'],int(video['nb_frames']))==(1920,1080,'60/1',TOTAL)
    assert abs(float(audio['duration'])-TOTAL/FPS)<.022
    assert (audio['sample_rate'],audio['channels'])==('48000',2)
    assert [c['tags']['title'] for c in info['chapters']]==[ch[0] for ch in CHAPTERS]


def timecode(frame):
    seconds=frame//FPS
    return f'{seconds//60:02d}:{seconds%60:02d}'


def export_list():
    path=HERE.parent/'逐条战报时间表.md'
    lines=['# 《伏尔加回声》全片战线修订版','',f'全片 15:00，{len(CUES)} 封电讯，1080p60。']
    for i,(title,_) in enumerate(CHAPTERS,1):
        lines.extend(('',f'## {title}','','| 放映时间 | 剧情日期 | 上屏战报 |','| --- | --- | --- |'))
        for c in CUES:
            if c.chapter==i:
                lines.append(f'| {timecode(c.start)}–{timecode(c.end)} | {c.date} | {c.text} |')
    path.write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sample',type=float,metavar='秒数')
    ap.add_argument('--output',type=Path)
    ap.add_argument('--list', action='store_true', help='单独导出逐条战报时间表')
    args=ap.parse_args()
    if args.list:
        export_list()
    elif args.sample is None:
        make_film((args.output or OUTPUT).resolve())
    else:
        t=round(args.sample*FPS)
        if not 0<=t<TOTAL:
            ap.error('样帧时间范围为 0 至不足 900 秒')
        target=args.output or HERE/f'样帧_{t}.png'
        target.parent.mkdir(parents=True,exist_ok=True)
        composition(bisect_right(STARTS,t)-1,t).save(target)
