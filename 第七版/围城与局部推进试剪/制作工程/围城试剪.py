"""在第七版画面和音乐上试剪一段北线、加里宁和莫斯科的跨月战报。"""
import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import date
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / '地形与交通修订稿' / '制作工程'))
import 导出 as previous
from 导出 import cut
import battle_screen as screen
import detail6 as detail
import eastmap as geo
import moscow_v31 as streets
from war_entry import WARTIME_PALETTE

film = cut.film
FPS = cut.FPS
OUTPUT = HERE.parent / '伏尔加回声_前期围城与局部推进_审阅片_1080p60.mp4'


def day_number(stamp):
    return date.fromisoformat(stamp.replace('.', '-')).toordinal()


def source_at_day(day):
    return int(np.interp(day, film.CLOCK.days, film.CLOCK.frames))


def read_sheet():
    with (HERE / '试剪表.tsv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream, delimiter='\t'))
    cues, days, stop_days = [], [], []
    tick = 0
    for i, row in enumerate(rows):
        stamp, report = row['剧情日期'], row['原时间线电讯']
        start_day = day_number(stamp)
        source = film.REPORT_TIMES[stamp][int(report)] if report else source_at_day(start_day)
        end = tick + FPS * int(row['秒数'])
        cues.append(cut.Cue(1, stamp, int(report or 0), tick, end, source,
                            row['镜位'], row['战地电讯']))
        # 同日后续电讯有独立的源帧。用对应的小数日作为锚点，次日日期照常走。
        days.append(film.CLOCK.day(source) if report else float(start_day))
        stop_days.append(day_number(row['镜头末日期'] or rows[i+1]['剧情日期']))
        tick = end
    assert all(a < b for a, b in zip(days, days[1:]))
    return tuple(cues), tuple(days), tuple(stop_days)


CUES, DAYS, STOP_DAYS = read_sheet()
STARTS = tuple(c.start for c in CUES)
TOTAL = CUES[-1].end
ORIGINAL_GEOGRAPHY = screen.geography
OPEN = day_number('1975.11.03')
ENTRY = day_number('1975.11.07')
CENTER = day_number('1975.11.26')
SURRENDER = day_number('1975.12.12')
KALININ = day_number('1975.10.03')


def story_day(i, tick):
    cue = CUES[i]
    # 跨冬的两次回访使用硬切。前一个镜头只走完表中写明的日期。
    return DAYS[i] + (STOP_DAYS[i] - DAYS[i]) * (tick-cue.start) / (cue.end-cue.start)


def world_frame(i, tick):
    if tick == CUES[i].start:
        return CUES[i].original
    return max(CUES[i].original, source_at_day(story_day(i, tick)))


@lru_cache(maxsize=1)
def kalinin_transition():
    atlas = film.atlas()
    source, target = '1975.09.10', '1975.10.03'
    before = atlas.control(source, peripheries=False)
    region, groups = atlas._change(source, target, False)
    changes = []
    city_x, city_y = (round(j) for j in atlas.project(*geo.CITIES['kalinin'][1:3]))
    center_lat, center_lon = atlas.lat[city_y,city_x], atlas.lon[city_y,city_x]
    old_depth = cv2.distanceTransform(np.uint8(~np.isin(before,tuple(geo.WAR_IDS))), cv2.DIST_L2, 5)
    after = atlas.control(target, peripheries=False)
    new_depth = cv2.distanceTransform(np.uint8(np.isin(after,tuple(geo.WAR_IDS))), cv2.DIST_L2, 5)
    for yy, xx, clocks, new in groups:
        if new != geo.MIL:
            continue
        y, x = yy + region[0].start, xx + region[1].start
        valid = np.isin(before[y, x], geo.GERMAN_IDS) & (atlas.land[y, x] > 115)
        y, x, clocks = y[valid], x[valid], clocks[valid]
        # 用已经画定的九月和十月两幅图分配显色时刻。城点和两端归属
        # 沿用原稿；已有变化带较宽的部分先显出，两肩稍后接续。
        lead = np.exp(-((atlas.lat[y, x] - center_lat) / .64)**2)
        lat = atlas.lat[y,x]
        onset = (1-lead) * np.interp(lat, (52.,54.8,55.9,57.6,59.), (.58,.50,.41,.30,.24))
        relative = old_depth[y,x] / np.maximum(1.,old_depth[y,x]+new_depth[y,x])
        # 窄小的侧翼变化也走完自己的宽度，不挤在同一个日期集体换色。
        pace = clocks*lead + (1-lead)*(.15*clocks + .85*relative)
        advance = pace - .76 * lead * pace * (1-pace)
        arrivals = np.where(clocks >= .999, 1., onset + (1-onset)*advance)
        # 城区易手时接触线经过城点，城西边缘在接下来几天接续变化。
        # 这样地名不会因必须等到收复电讯，而被挂在一根细灰线上。
        lat, lon = atlas.lat[y,x], atlas.lon[y,x]
        radius = np.hypot((lon-center_lon)/1.12, (lat-center_lat)/.64)
        local = np.clip((1-radius)/.50, 0, 1)
        local = local*local*(3-2*local)
        offset = lat - center_lat
        edge_lon = center_lon + .19*offset + .075*np.sin(7*offset)
        bank = (lon-edge_lon)*np.cos(np.deg2rad(lat))*111320/atlas.metres
        to_edge = old_depth[y,x]/np.maximum(.01, old_depth[y,x] + np.maximum(0,bank))
        past_edge = 1 + .42*(-bank)/np.maximum(.01,new_depth[y,x]-np.minimum(0,bank))
        arrivals = arrivals*(1-local) + local*np.where(bank>=0,to_edge,past_edge)
        arrivals[(x==city_x)&(y==city_y)] = 1.
        changes.append((y, x, arrivals, before[y, x], new))
    return changes


@lru_cache(maxsize=1)
def city_changes():
    atlas = film.atlas()
    y, x = np.nonzero(atlas.campaign.moscow & (atlas.land > 115))
    transitions = []
    for source, target in [('1975.11.07', '1975.11.18'), ('1975.11.18', '1975.11.26')]:
        a = atlas.control(source, peripheries=False)[y, x]
        b = atlas.control(target, peripheries=False)[y, x]
        section, groups = atlas._change(source, target, False)
        arrival = np.ones(atlas.land.shape, np.float32)
        for iy, ix, clock, new in groups:
            arrival[section][iy, ix] = clock
        transitions.append((a, b, arrival[y, x]))
    return y, x, transitions


# 城内另有一只时钟。11 月 16–21 日的街区图保持原位，同时远处继续走日历。
PAUSE_START, PAUSE_END = day_number('1975.11.16'), day_number('1975.11.21')
WEST_SMALL = day_number('1975.12.09')
MOSCOW_DAYS = (ENTRY, PAUSE_START, PAUSE_END, CENTER, day_number('1975.12.03'), WEST_SMALL, SURRENDER)
MOSCOW_PHASES = (0., .36, .36, 1., 1.45, 1.84, 1.84)


def city_phase(day):
    return float(np.interp(day, MOSCOW_DAYS, MOSCOW_PHASES))


@lru_cache(maxsize=18)
def owner_at(tick):
    i = bisect_right(STARTS, tick) - 1
    day = story_day(i, tick)
    src = world_frame(i, tick)
    beat = bisect_right(cut.BEAT_STARTS, src) - 1
    owner = film.screen_control(beat, src)
    if DAYS[0] <= day < day_number('1975.10.14'):
        output = owner.copy()
        p = (day - DAYS[0]) / (KALININ - DAYS[0])
        for y,x,at,old,new in kalinin_transition():
            if p < 1:
                output[y,x] = np.where(p >= at, new, old)
            else:
                delayed = at > p
                output[y[delayed],x[delayed]] = old[delayed]
        return output
    if ENTRY <= day < SURRENDER:
        y, x, stages = city_changes()
        phase = city_phase(day)
        index = min(1, int(phase))
        old, new, at = stages[index]
        output = owner.copy()
        output[y, x] = np.where(phase-index >= at, new, old)
        return output
    return owner


def street_time(day):
    # 图层零值穿过克里姆林宫点位时，右窗点位与主图城中心同时换色。
    dates = detail.CITY_FIELD_TIMES
    x, y = (round(n) for n in streets.pixels(streets.CITY_POINT))
    fields = detail.moscow_fields()
    threshold = dates[6] + (dates[7] - dates[6]) * float(fields[6][y,x] /
                                                          (fields[6][y,x] - fields[7][y,x]))
    if day < OPEN:
        return np.interp(day, (day_number('1975.10.24'),OPEN), (134.,137.94))
    if day < ENTRY:
        return np.interp(day,(OPEN,ENTRY),(138.4,143.05))
    if day >= SURRENDER:
        return 164.
    phase = city_phase(day)
    # 当天电讯的第一帧锁定中心；11 月 18 日停火期间两个尺度都停在同一阶段。
    target = threshold + .00005 if phase >= 1 else threshold - .00005
    return np.interp(phase,(0.,.36,1.,1.45,1.84),(143.05,146.,target,158.0,163.35))


@lru_cache(maxsize=24)
def street_plate(time):
    return detail.moscow_street_view(time)


def moscow_panel(day, panel):
    chart = Image.new('RGB', film.VIEW_SIZE, detail.INK)
    chart.paste(panel, (0,0))
    draw = ImageDraw.Draw(chart)
    draw.line((0,detail.MAP_HEIGHT,chart.width,detail.MAP_HEIGHT), fill=detail.LINE)
    if day < OPEN:
        left, right = '外围交战', '城西陆路仍通'
    elif day < SURRENDER:
        left = f'合围第 {int(day)-OPEN+1} 天'
        right = ('城东短暂停火' if day_number('1975.11.18') <= day < day_number('1975.11.20')
                 else '城西守军仍在' if day >= CENTER
                 else '市中心仍由德军控制')
    else:
        left, right = '城西守军缴械', '全城战斗结束'
    y = (chart.height + detail.MAP_HEIGHT)//2
    draw.text((12,y), left, font=film.font(film.FONT,16), fill=film.INK, anchor='lm')
    draw.text((chart.width-12,y), right, font=film.font(film.FONT,16), fill=film.MUTED, anchor='rm')
    return chart


def sample_interval(i, frame):
    # 地图底色分段采样。电讯切换和镜头跳日的位置各自有单独的首尾帧。
    cue = CUES[i]
    left = cue.start + (frame-cue.start)//6*6
    return left, min(left+6, cue.end-1)


@lru_cache(maxsize=10)
def plate(tick):
    i = bisect_right(STARTS,tick)-1
    stamp = CUES[i].date
    atlas, owner = film.atlas(), owner_at(tick)
    return atlas._map_markers(atlas._paint(owner, stamp, palette=WARTIME_PALETTE, draw_battle=False),
                              owner, stamp, cities_only=True)


@lru_cache(maxsize=2)
def neva_geography(sector):
    region, shade, water, rivers, towns, native = ORIGINAL_GEOGRAPHY(sector)
    # 旧固定窗只读取南于 59° 的河流。北方镜头也用同一矢量库绘制涅瓦河。
    mask = np.zeros(rivers.shape, np.uint8)
    left, top, w, h = screen.window(sector)
    atlas = film.atlas()
    for feature in geo.features(geo.GEODATA / 'rivers10.json'):
        if feature['properties'].get('name_en') != 'Neva':
            continue
        for line in geo.geometry_parts(feature['geometry'], 'LineString'):
            x, y = atlas.project(*np.array(line).T)
            xy = np.column_stack((((x-left+.5)*screen.DRAW_SIZE[0]/w-.5),
                                  ((y-top+.5)*screen.DRAW_SIZE[1]/h-.5)))
            cv2.polylines(mask, [np.rint(xy*16).astype(np.int32)], False, 210, 3, cv2.LINE_AA, 4)
    return region, shade, water, np.maximum(rivers,mask.astype(np.float32)/255), towns, native


def geography(sector):
    return neva_geography(sector) if sector.startswith('neva_') else ORIGINAL_GEOGRAPHY(sector)


@lru_cache(maxsize=8)
def shore_indices(sector):
    region = ORIGINAL_GEOGRAPHY(sector)[0]
    dry = film.atlas().land[region] > 115
    nearest = distance_transform_edt(~dry, return_distances=False, return_indices=True)
    return region, ~dry, nearest


def screen_owner(tick):
    # 城区右图在矢量海岸上着色。母图水格只用最近陆格外插底色，
    # 湾岸和湖岸仍由高分辨率水域遮罩完整裁出。
    cue = CUES[bisect_right(STARTS,tick)-1]
    if cue.view == 'neva':
        sector = 'neva_after' if cue.date == '1976.04.22' else 'neva_before'
    elif cue.date == '1975.12.03':
        sector = 'volga_delta'
    elif cue.view == 'kalinin':
        sector = 'kalinin_early'
    else:
        return owner_at(tick)
    original = owner_at(tick)
    region, wet, nearest = shore_indices(sector)
    output = original.copy()
    tile = original[region]
    output[region][wet] = tile[nearest[0][wet],nearest[1][wet]]
    return output


def local_map(sector, left, right, mix):
    a = screen.fields(sector,left)
    b = screen.fields(sector,right) if mix else a
    return screen.local_chart(sector,a,b,mix)


def compose(i, tick):
    cue, day = CUES[i], story_day(i,tick)
    left, right = sample_interval(i,tick)
    mix = 0 if left == right else (tick-left)/(right-left)
    base = plate(left) if not mix else Image.blend(plate(left),plate(right),mix)
    base = film.atlas().battle_stroke(base, owner_at(tick))
    if cue.date == '1975.12.03' and tick-cue.start < 4*FPS:
        small = local_map('volga_delta', left, right, mix)
    elif cue.view == 'moscow':
        if day < ENTRY:
            # 合围发生在全城外缘。进城之后才切入有实绘街网的历史市中心底图。
            region = local_map('moscow_outer', left, right, mix)
            inset = region.crop((0,29,region.width,29+detail.MAP_HEIGHT))
        else:
            inset = street_plate(round(float(street_time(day)), 5))
        small = moscow_panel(day, inset)
    else:
        sector = ('neva_after' if cue.date == '1976.04.22' else 'neva_before') if cue.view == 'neva' else 'kalinin_early'
        small = local_map(sector, left, right, mix)
    canvas = cut.panel(i).copy()
    canvas.paste(film.date_strip(date.fromordinal(int(day))), (34,22))
    x = 227 + round((1424-227)*tick/(TOTAL-1))
    d = ImageDraw.Draw(canvas)
    d.line((227,40,x,40),fill=(68,126,118),width=2)
    d.rectangle((x-2,37,x+2,43),fill=(147,213,197))
    canvas.paste(base,film.MAP_XY)
    canvas.paste(small,film.VIEW_XY)
    return canvas


def install():
    previous.install()
    cut.CUES = CUES
    cut.panel.cache_clear()
    cut.composition = compose
    screen.ownership = screen_owner
    screen.geography = geography
    screen.BOUNDS['volga_delta'] = (47.35,45.38,48.84,46.57)
    screen.VIEW_CITIES['volga_delta'] = ('astrakhan',)
    screen.BOUNDS['moscow_outer'] = (36.45,55.18,38.78,56.28)
    screen.VIEW_CITIES['moscow_outer'] = ('moscow',)
    screen.BOUNDS['kalinin_early'] = (35.1,55.42,40.57,57.57)
    screen.VIEW_CITIES['kalinin_early'] = ('kalinin','moscow','vladimir','rzhev')
    for key, name in (('neva_before','圣彼得堡'),('neva_after','列宁格勒')):
        screen.BOUNDS[key] = (29.48,59.30,33.58,60.50)
        screen.EXTRA_CITIES[key] = (name,*geo.CITIES['leningrad'][1:])
        screen.VIEW_CITIES[key] = (key,'tikhvin')


def render(output):
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.volga-siege-', dir=output.parent) as tmp:
        folder = Path(tmp)
        with ProcessPoolExecutor(max_workers=3, initializer=install) as workers:
            clips = list(workers.map(cut.encode_cue, ((i,folder) for i in range(len(CUES)))))
        manifest = folder/'shots.ffconcat'
        lines = ['ffconcat version 1.0']
        for cue,clip in zip(CUES,clips,strict=True):
            lines.extend((f'file {clip.name}', f'duration {(cue.end-cue.start)/FPS:.9f}'))
        manifest.write_text('\n'.join(lines)+'\n')
        # 原创配乐取自同一版的三个相应乐段；不加旁白。
        spans = ((73,97,'加里宁与涅瓦河'),(93,147,'莫斯科'),(195,207,'回到圣彼得堡'))
        assert sum(b-a for a,b,_ in spans)*FPS == TOTAL
        music = previous.soundtrack(folder,spans,True)
        metadata = folder/'chapters.txt'
        tags = [';FFMETADATA1','title=伏尔加回声 · 前期围城与局部推进']
        start = 0
        for a,b,title in spans:
            end = start+(b-a)*FPS
            tags.extend(('[CHAPTER]','TIMEBASE=1/60',f'START={start}',f'END={end}',f'title={title}'))
            start = end
        metadata.write_text('\n'.join(tags)+'\n')
        staging = folder/'review.mp4'
        subprocess.run(['ffmpeg','-v','error','-nostdin','-f','concat','-safe','0','-i',str(manifest),
                        '-i',str(music),'-f','ffmetadata','-i',str(metadata),'-map','0:v:0','-map','1:a:0',
                        '-map_chapters','2','-map_metadata','2','-c','copy','-bsf:v',
                        'h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1,'
                        'setts=pts=N*1000:dts=N*1000:duration=1000:time_base=1/60000',
                        '-video_track_timescale','60000','-movflags','+faststart+write_colr',str(staging)],check=True)
        staging.replace(output)
    print(output,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample',type=float,metavar='片段秒数')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.sample is None:
        render((args.output or OUTPUT).resolve())
    else:
        tick = round(args.sample*FPS)
        if not 0 <= tick < TOTAL:
            parser.error('样帧超出试剪范围')
        install()
        path = args.output or HERE.parent/f'样帧_{tick}.png'
        path.parent.mkdir(exist_ok=True,parents=True)
        compose(bisect_right(STARTS,tick)-1,tick).save(path)
