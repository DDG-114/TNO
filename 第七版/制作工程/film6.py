"""Frame-accurate assembly of the approved East Europe and Black Sea chronicle."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from eastmap import BELARUS_FINAL_HANDOVER, CAUCASUS_HANDOVER, CAUCASUS_VIEW_PAD, CONTROL_DATES, PERIPHERAL_DATES
from front_motion import Motion, campaign_clock, plan, plan_peripheral
from dispatch_edit import dispatch_frames, track_cues
from peripheral_south import BLACK_SEA_LINK
from film_ui import BG, PANEL, EDGE, FAINT, INK, MUTED, MAP_XY, FONT, SANS, MONO, font, wrap, plaque, date_strip

HERE = Path(__file__).resolve().parent
GAME = next((p for p in HERE.parents if (p / '素材库/档案影像/伏尔加回声').is_dir()), HERE.parents[2])
MANUSCRIPT = HERE / 'screenplay-full-front.md'
SEGMENTS = HERE / 'segments-ukraine-treaty'
ARCHIVES = GAME / '素材库/档案影像/伏尔加回声'
FPS = 60
WIDTH, HEIGHT = 1920, 1080
MAP_SIZE = (1436, 968)
VIEW_XY, VIEW_SIZE = (1477, 708), (420, 303)
PALE = (206, 228, 218)
cv2.setNumThreads(1)


def timestamp(value: str) -> int:
    minute, second = value.split(':')
    return round((int(minute) * 60 + Decimal(second)) * FPS)


@dataclass(frozen=True)
class Beat:
    start: int
    end: int
    date: str
    reports: tuple[str, ...]


@dataclass(frozen=True)
class Archive:
    start: int
    frames: int
    file: str
    offset: float
    label: str


@dataclass(frozen=True)
class Shot:
    index: int
    start: int
    end: int
    beat: int
    report: int
    footage: Archive | None


def load_beats() -> list[Beat]:
    text = MANUSCRIPT.read_text().split('## 拟上屏短战报', 1)[1].split('## 画面与结算落图', 1)[0]
    pattern = r'^\| ([\d:.]+)–([\d:.]+) \| (\d{4}\.\d{2}\.\d{2}) \| ([^|]+?) \|$'
    beats = [
        Beat(timestamp(start), timestamp(end), date, tuple(reports.split('<br>')))
        for start, end, date, reports in re.findall(pattern, text, re.MULTILINE)
    ]
    assert beats and beats[0].start == 0 and beats[-1].end > beats[-1].start
    assert all(1 <= len(beat.reports) <= 3 for beat in beats)
    assert all(a.end == b.start and a.date < b.date for a, b in zip(beats, beats[1:]))
    return beats


BEATS = load_beats()
REPORT_TIMES = {b.date: dispatch_frames(b) for b in BEATS}
TRACK_CUES = track_cues(BEATS)
CLOCK = campaign_clock(BEATS, REPORT_TIMES)
MOTIONS = plan(BEATS, CONTROL_DATES, FPS, CLOCK, TRACK_CUES['central'])
NORTH_MOTIONS = plan_peripheral(BEATS, PERIPHERAL_DATES['north'], FPS, .30, CLOCK, TRACK_CUES['north'])
SOUTH_MOTIONS = plan_peripheral(BEATS, PERIPHERAL_DATES['south'], FPS, .60, CLOCK, TRACK_CUES['south'])
# The two Kuban advances share one on-screen interval. Other bulletins within
# it should not squeeze most of the geographic movement into their own cut.
SOUTH_MOTIONS = tuple(replace(motion, clock=None) if motion.target == BLACK_SEA_LINK else motion
                      for motion in SOUTH_MOTIONS)
VOLGA_MOTIONS = plan_peripheral(BEATS, PERIPHERAL_DATES['volga'], FPS, .0, CLOCK, TRACK_CUES['volga'])
MOTION_TRACKS = (MOTIONS, NORTH_MOTIONS, SOUTH_MOTIONS, VOLGA_MOTIONS)
TRACK_STARTS = tuple(tuple(motion.start for motion in track) for track in MOTION_TRACKS)
MOTION_CUTS = sorted({time for track in MOTION_TRACKS for motion in track for time in (motion.start,motion.end)}
                     | {tick for times in REPORT_TIMES.values() for tick in times} | {BEATS[-1].end})
OPENING_BATTLE = next(beat.start for beat in BEATS if beat.date=='1975.07.19')
def archive(day, report, offset_seconds, length, file, source_offset, title):
    start = REPORT_TIMES[day][report] + round(offset_seconds * FPS)
    beat = next(b for b in BEATS if b.date == day)
    end = (REPORT_TIMES[day] + (beat.end,))[report+1]
    return Archive(start, min(end-start,round(length*FPS)), file, source_offset, title)


FOOTAGE = [
    archive('1975.06.06', 0, 1, 6.4, 'mobilization.mp4', .6, '动员'),
    archive('1975.07.14', 0, 1, 4, 'declaration.mp4', .9, '宣战广播'),
    archive('1975.11.07', 0, 9, 6.4, '八分钟战役版/smolensk_reel.mp4', .3, '战地影像'),
    archive('1975.11.26', 0, 2, 6.6, 'liberation.mp4', 1.4, '部队进城'),
    archive('1977.05.21', 1, .5, 6.8, 'combat.mp4', .3, '黑海战地影像'),
    archive('1977.09.18', 0, 2, 2.5, 'armistice.mp4', .9, '签字仪式'),
]


def shoot_list() -> list[Shot]:
    shots = []
    for i, beat in enumerate(BEATS):
        report_times = REPORT_TIMES[beat.date]
        cuts = {beat.start, beat.end, *report_times}
        for insert in FOOTAGE:
            for point in (insert.start, insert.start + insert.frames):
                if beat.start < point < beat.end:
                    cuts.add(point)
        points = sorted(cuts)
        for start, end in zip(points, points[1:]):
            footage = next((clip for clip in FOOTAGE if clip.start <= start < clip.start + clip.frames), None)
            shots.append(Shot(len(shots), start, end, i, bisect_right(report_times, start) - 1, footage))
    return shots


SHOTS = shoot_list()
SHOT_TIMES = [shot.start for shot in SHOTS]
# City centers for the detailed crop when a custom panel is unavailable.
UPPER = (35.16, 56.23, 260)
LOWER_VOLGA = (45.90, 48.91, 355)
MOSCOW = (36.9, 55.80, 230)
KALININ = (36.88, 56.77, 233)
VLADIMIR = (40.3, 56.1, 270)
SMOLENSK = (32.28, 54.75, 278)
UKRAINE = (33.30, 49.41, 366)
KHARKIV = (37.00, 49.62, 263)
SOUTHERN_CONTACT = (37.15, 51.65, 350)
DONBAS = (37.83, 49.09, 300)
KYIV = (31.00, 50.38, 265)
ODESA = (29.82, 46.53, 216)
CRIMEA = (33.89, 45.49, 266)
LUTSK = (24.47, 50.11, 277)
POLAND = (21.21, 51.43, 303)
SILESIA = (18.80, 50.26, 222)
BALTIC = (27.84, 57.90, 346)
BELARUS = (27.82, 53.70, 310)
BLACK_SEA = (35.03, 43.68, 355)
BATUMI = (41.56, 41.60, 190)
TIKHVIN = (34.15, 59.50, 250)
LENINGRAD = (31.65, 59.68, 250)
PSKOV = (29.0, 58.15, 205)
ESTONIA = (26.4, 58.94, 205)
VOLGA_DELTA = (47.95, 46.43, 230)
KALMYKIA = (46.42, 46.48, 274)
SARATOV = (46.5, 51.47, 255)
VOLGA_CAMPAIGN = (46.25, 49.45, 390)
DON_VOLGA = (43.24, 49.60, 390)
SECTOR_CROPS = {
    ('1976.02.12',1):LENINGRAD, ('1976.07.10',0):UPPER, ('1976.07.27',0):UPPER,
    ('1977.01.22',1):(39.20,51.66,265), ('1977.03.08',1):ESTONIA,
    ('1977.06.07',1):(28.5,49.75,210),
    ('1975.07.19',1):TIKHVIN, ('1975.07.19',2):VOLGA_DELTA,
    ('1975.07.25',0):VOLGA_CAMPAIGN, ('1976.03.15',0):SARATOV,
    ('1976.09.28',0):SARATOV, ('1977.02.16',0):VOLGA_CAMPAIGN,
    ('1977.06.14',0):VOLGA_CAMPAIGN, ('1977.07.13',0):DON_VOLGA,
    ('1975.09.01',0):VOLGA_DELTA, ('1975.10.14',1):LENINGRAD,
    ('1975.12.03',0):VOLGA_DELTA, ('1976.04.22',0):LENINGRAD,
    ('1976.07.03',0):KALMYKIA, ('1976.10.16',0):PSKOV,
    ('1977.05.30',0):KALMYKIA, ('1977.08.04',0):ESTONIA,
    ('1977.08.19',0):ESTONIA, ('1977.09.28',2):ESTONIA, 
}
# Featured localities follow each bulletin. Some dates carry three different fronts.
from eastmap import CITIES
from peripheral_north import NORTH_CITIES
from peripheral_south import SOUTHERN_CITY_OUTCOMES


def city_crop(city, width=175):
    _, lon, lat, *_ = CITIES[city]
    return lon, lat, width


for name, outcome in (('north', NORTH_CITIES), ('south', SOUTHERN_CITY_OUTCOMES)):
    for day, cities in outcome.items():
        if day < '1976.12.15':
            continue
        index = REPORT_TIMES[day].index(TRACK_CUES[name][day])
        SECTOR_CROPS[day,index] = city_crop(cities[0])

SECTOR_CROPS.update({
    ('1976.12.15',0):(27.8,43.2,260), ('1977.06.14',1):(44.4,44.8,235),
    ('1977.06.27',1):city_crop('sevastopol',190), ('1977.07.13',1):(37.75,44.66,100),
    ('1977.07.19',0):UKRAINE, ('1977.07.19',1):(37.75,44.72,110),
    ('1977.07.19',2):city_crop('siedlce'), ('1977.07.21',0):city_crop('vilnius'),
    ('1977.07.25',0):city_crop('warsaw'), ('1977.08.02',0):city_crop('krakow'),
    ('1977.08.02',1):(39.15,45.64,365), ('1977.08.12',0):city_crop('olkusz'),
    ('1977.08.12',2):(38.55,44.9,162), ('1977.08.16',0):city_crop('lowicz'),
    ('1977.08.19',1):(42.25,43.65,365), ('1977.08.21',0):SILESIA,
    ('1977.08.24',0):SILESIA, ('1977.08.29',0):city_crop('brest'),
    ('1977.08.30',0):(44.65,43.1,265), ('1977.09.23',0):SILESIA,
    ('1977.09.28',0):SMOLENSK,
    ('1977.09.28',1):(23.75,58.7,220), ('1977.09.30',0):(24.0,56.9,246),
    ('1977.10.02',0):UKRAINE, ('1977.10.02',1):(22.35,55.6,225),
    ('1977.10.04',0):(31.5,56.15,200), ('1977.10.04',1):(30.3,55.0,180),
})
SECTOR_CROPS.pop(('1977.09.28',2), None)

CROPS = (
    ('1975.02.18', (49.9, 53.0, 390)), ('1975.05.19', (44.0, 56.3, 270)),
    ('1975.06.02', VLADIMIR), ('1975.08.23', KALININ), ('1975.10.14', MOSCOW),
    ('1975.12.08', UPPER), ('1976.10.07', UPPER), ('1976.11.03', SMOLENSK),
    ('1976.12.15', BLACK_SEA), ('1977.01.10', SOUTHERN_CONTACT), ('1977.02.03', SMOLENSK),
    ('1977.02.12', KHARKIV), ('1977.02.27', DONBAS), ('1977.03.08', BALTIC), ('1977.03.18', KYIV),
    ('1977.04.12', BLACK_SEA), ('1977.04.24', UKRAINE), ('1977.05.14', ODESA),
    ('1977.05.21', CRIMEA), ('1977.06.20', LUTSK), ('1977.07.08', POLAND),
    ('1977.07.15', ODESA), ('1977.07.19', UKRAINE), ('1977.07.21', BALTIC),
    ('1977.07.25', POLAND), ('1977.08.02', SILESIA), ('1977.09.28', SMOLENSK),
    ('1977.10.02', UKRAINE), ('1977.10.04', SMOLENSK), ('1977.10.12', BATUMI),
)
CROP_DATES = tuple(item[0] for item in CROPS)
EXACT_CROP = {
    '1976.05.12': ODESA,
    '1976.10.16': (20.01, 47.60, 292),
    '1976.10.24': (36.8, 53.65, 280),
    '1976.11.20': (36.25, 52.65, 255),
    '1976.12.22': (36.3, 51.6, 255),
    '1977.02.03': SMOLENSK,
    '1977.05.02': CRIMEA,
    '1977.06.27': (22.43, 48.72, 212),
    '1977.08.31': SILESIA,
    '1977.09.28': (33.25, 55.0, 390),
    '1977.10.04': (31.05, 55.35, 330),
}
AIR = {
    '1975.09.10': (36.6, 56.95, 1),
    '1975.10.14': (37.6, 56.00, 0),
    '1976.06.26': (35.23, 56.32, 0),
    '1976.09.19': (34.47, 56.39, 0),
    '1977.03.18': (31.2, 50.55, 0),
}




@lru_cache(maxsize=3)
def atlas():
    from eastmap import EastMap
    return EastMap(*MAP_SIZE)


@lru_cache(maxsize=8)
def map_end(beat: int, palette=None, *, cities_only=False) -> Image.Image:
    date = BEATS[beat].date
    previous = BEATS[max(0, beat - 1)].date
    return atlas().render(date, 1.0, previous, palette=palette, cities_only=cities_only).convert('RGB')


def motion_at(frame: int, track: int = 0) -> Motion | None:
    schedule, starts = MOTION_TRACKS[track], TRACK_STARTS[track]
    index = bisect_right(starts, frame) - 1
    if index >= 0 and frame < schedule[index].end:
        return schedule[index]
    if track and schedule[0].target == '1975.07.19' and OPENING_BATTLE <= frame < starts[0]:
        # After the first dispatch, each other front holds until its own bulletin.
        return schedule[0]
    return None


def peripheral_phase(motion, frame):
    if motion is None:
        return None
    return motion.source, motion.target, motion.progress(frame)


SETTLEMENTS = {
    '1977.09.23': ((1,'pol'),), '1977.09.28': ((1,'est'),),
    '1977.10.02': ((1,'ltu_handover'),), '1977.10.04': ((1,'belarus'),(2,'caucasus')),
}


def screen_control(beat: int, frame: int, *, campaign=None) -> np.ndarray:
    if campaign is None:
        campaign = atlas()
    stamp = BEATS[beat].date
    center, north, south, volga = (motion_at(frame,track) for track in range(len(MOTION_TRACKS)))
    if center:
        owner = campaign.control(center.target, center.progress(frame), center.source, peripheries=False)
    else:
        owner = campaign.control(stamp, peripheries=False)
    stages = tuple(peripheral_phase(motion,frame) for motion in (north,south,volga))
    owner = campaign.layer_peripheries(owner, stamp, *stages)
    if stamp in SETTLEMENTS and frame < REPORT_TIMES[stamp][-1]:
        previous = campaign.control(BEATS[beat-1].date)
        owner = owner.copy()
        for report, key in SETTLEMENTS[stamp]:
            if frame >= REPORT_TIMES[stamp][report]:
                continue
            if key == 'caucasus':
                tile = campaign.caucasus_handover()
            elif key == 'belarus':
                tile = campaign._battle_domains()[key]
            else:
                tile = campaign.domains[key]
            owner[tile] = previous[tile]
    return owner


@lru_cache(maxsize=12)
def map_sample(beat: int, frame: int, palette=None, *, cities_only=False, draw_battle=True) -> Image.Image:
    campaign = atlas()
    stamp = BEATS[beat].date
    owner = screen_control(beat, frame)
    plate = campaign._paint(owner, stamp, palette=palette, draw_battle=draw_battle)
    return campaign._map_markers(plate, owner, stamp, cities_only=cities_only)


def progress_ease(t: float) -> float:
    t = max(0, min(1, t))
    return t * t * (3 - 2 * t)


def theater(beat: int, frame: int, motion: Motion | None, *, palette=None, cities_only=False) -> Image.Image:
    stamp = BEATS[beat].date
    if motion is None and all(motion_at(frame,track) is None for track in range(1,len(MOTION_TRACKS))):
        if stamp in SETTLEMENTS and frame < REPORT_TIMES[stamp][-1]:
            cue = max(t for t in REPORT_TIMES[stamp] if t <= frame)
            return map_sample(beat, cue, palette, cities_only=cities_only)
        return map_end(beat, palette, cities_only=cities_only)
    partition = bisect_right(MOTION_CUTS,frame)-1
    start, end = MOTION_CUTS[partition:partition+2]
    step = 8
    left = start + (frame-start)//step*step
    right = min(end-1,left+step)
    if right <= left or frame == left:
        return map_sample(beat,left,palette,cities_only=cities_only)
    moving_front = '1975.07.14'<=stamp<'1977.09.05'
    a = map_sample(beat,left,palette,cities_only=cities_only, draw_battle=not moving_front)
    b = map_sample(beat,right,palette,cities_only=cities_only, draw_battle=not moving_front)
    plate = Image.blend(a,b,(frame-left)/(right-left))
    if moving_front:
        # 地形和填色仍在相邻采样间过渡，接触线只按当前控制区画一遍。
        return atlas().battle_stroke(plate, screen_control(beat,frame))
    return plate


def declaration_alert(canvas: Image.Image, report: int, *, cities_only=False):
    draw = ImageDraw.Draw(canvas)
    dark, gold = (18, 27, 30), (237, 188, 118)
    if report == 0:
        x, y = atlas().project(41.22, 56.11)
        for sign in (-1, 1):
            line = (x - 6, y - 6 * sign, x + 6, y + 6 * sign)
            draw.line(line, fill=dark, width=5)
            draw.line(line, fill=gold, width=2)
        if not cities_only:
            draw.text((x + 11, y - 3), '交战', font=font(SANS, 14), fill=gold,
                      anchor='lm', stroke_width=1, stroke_fill=dark)
        return
    if cities_only:
        return
    x, y = atlas().project(43.0, 43.8)
    for dx in (-1, 1):
        for dy in (-1, 1):
            corner = (x + dx * 58, y + dy * 16)
            tick = [(x + dx * 48, corner[1]), corner, (corner[0], y + dy * 10)]
            draw.line(tick, fill=dark, width=4)
            draw.line(tick, fill=gold, width=2)


def action_alert(canvas: Image.Image, date: str, report: int, *, cities_only=False):
    if date == '1975.07.14':
        declaration_alert(canvas, report, cities_only=cities_only)
        return
    if date not in AIR and not (date == '1977.05.21' and report == 1):
        return
    draw = ImageDraw.Draw(canvas)
    lookup = AIR.get(date)
    if lookup:
        lon, lat, report_id = lookup
        if report != report_id:
            return
        x, y = atlas().project(lon, lat)
        # Two outlined wings indicating a contested airspace.
        for mirror, off, color in ((1, -13, (233, 183, 133)), (-1, 12, (174, 218, 205))):
            x1, y1 = x + off, y - mirror * 5
            shape = [(x1 - mirror * 9, y1 + 8), (x1, y1 - 7), (x1 + mirror * 10, y1 + 4), (x1, y1 + 1), (x1 - mirror * 9, y1 + 8)]
            draw.line(shape, fill=(15, 25, 27), width=6, joint='curve')
            draw.line(shape, fill=color, width=2, joint='curve')
    else:
        box = ((32.78, 44.18), (33.71, 44.04))
        x, y = atlas().project(*box[0])
        ship = [(x-7,y-3), (x+6,y-3), (x+9,y), (x+5,y+3), (x-8,y+3), (x-7,y-3)]
        draw.line(ship, fill=BG, width=6, joint='curve')
        draw.line(ship, fill=(225,173,131), width=2, joint='curve')
        draw.line((x-12,y+7,x+10,y+7), fill=(225,173,131))
        x, y = atlas().project(*box[1])
        wing = [(x-9,y+6), (x,y-8), (x+9,y+6), (x,y+2), (x-9,y+6)]
        draw.line(wing, fill=BG, width=6, joint='curve')
        draw.line(wing, fill=(168,216,204), width=2, joint='curve')


# The declaration and treaty views share the production map's political registration.
CAUCASUS_BULLETINS = {
    ('1975.07.14', 1): '苏联向高加索专员辖区宣战',
    ('1977.09.18', 2): '德国签署全辖移交协议',
    ('1977.09.23', 2): '第比利斯成立交接委员会',
    ('1977.10.04', 2): '苏方接管原辖区全境',
}


@lru_cache(maxsize=1)
def caucasus_atlas():
    from eastmap import EastMap
    # Fixed scale with a taller canvas exposes the registered southern border.
    return EastMap(MAP_SIZE[0], MAP_SIZE[1] + 2 * CAUCASUS_VIEW_PAD)


@lru_cache(maxsize=4)
def caucasus_view(beat_index: int, report: int, palette=None) -> Image.Image:
    return draw_caucasus_view(beat_index, report, palette=palette)


def draw_caucasus_view(beat_index: int, report: int, *, source=None, **paint_options) -> Image.Image:
    day = BEATS[beat_index].date
    if source is None:
        source = caucasus_atlas()
    frame = REPORT_TIMES[day][report]
    owner = source.control(day).copy()
    offset = (source.height - MAP_SIZE[1]) // 2
    owner[offset:offset + MAP_SIZE[1]] = screen_control(beat_index, frame)
    if (day, report) in {('1977.09.18', 2), (CAUCASUS_HANDOVER, 2)}:
        tile = (1013, 868, 1359, 1082)
        places = (('batumi', -5, -4, 'rb'), ('tbilisi', 6, -4, 'lb'), ('baku', 5, -3, 'lb'),
                  ('yerevan', -6, 5, 'rt'), ('nakhchivan', 5, -4, 'lb'))
    else:
        tile = (746, 652, 1402, 1070)
        places = (('astrakhan', -6, -6, 'rb'), ('grozny', -5, -5, 'rb'),
                  ('sochi', -5, -5, 'rb'), ('batumi', -6, 4, 'rt'), ('tbilisi', 6, -4, 'lb'),
                  ('baku', -6, 5, 'rt'), ('yerevan', 6, 4, 'lt'))
    w, h = VIEW_SIZE
    map_height = round((tile[3] - tile[1]) * w / (tile[2] - tile[0]))
    map_image = source._paint(owner, day, **paint_options).crop(tile).resize(
        (w, map_height), Image.Resampling.LANCZOS)
    image = Image.new('RGB', VIEW_SIZE, PANEL)
    image.paste(map_image, (0, 0))
    draw = ImageDraw.Draw(image)
    for name, dx, dy, anchor in places:
        label, lon, lat, *_ = CITIES[name]
        x, y = source.project(lon, lat)
        x = round((x - tile[0]) * w / (tile[2] - tile[0]))
        y = round((y - tile[1]) * map_height / (tile[3] - tile[1]))
        focal = name in ('tbilisi', 'baku') and day != '1975.07.14'
        ink = INK if focal else (209, 210, 192)
        if focal:
            draw.ellipse((x-4,y-4,x+4,y+4), outline=ink)
        draw.ellipse((x-1,y-1,x+1,y+1), fill=ink)
        draw.text((x+dx,y+dy), label, font=font(FONT, 16), anchor=anchor,
                  fill=ink, stroke_width=1, stroke_fill=BG)
    draw.line((0, map_height, w, map_height), fill=EDGE)
    draw.text((12, (map_height+h)//2), CAUCASUS_BULLETINS[day, report], font=font(FONT,18),
              anchor='lm', fill=INK)
    return image


@lru_cache(maxsize=2)
def polish_settlement_view(beat_index: int, report: int, palette=None) -> Image.Image:
    source = atlas()
    day = BEATS[beat_index].date
    owner = screen_control(beat_index, REPORT_TIMES[day][report])
    left, top, right, bottom = 245, 321, 649, 586
    width, height = VIEW_SIZE
    chart_height = round((bottom-top) * width / (right-left))
    tile = (left, top, right, bottom)
    plate = source._paint(owner, day, palette=palette).crop(tile)
    plate.paste((210, 202, 162), (0, 0, plate.width, plate.height), district_border_marks(tile))
    image = Image.new('RGB', VIEW_SIZE, PANEL)
    image.paste(plate.resize((width, chart_height), Image.Resampling.LANCZOS), (0, 0))
    draw = ImageDraw.Draw(image)
    for key, dx, dy, anchor in (
        ('warsaw', 7, -3, 'lb'), ('krakow', 3, 5, 'lt'), ('lviv', 5, 2, 'lt'),
        ('gdansk', 7, -1, 'lm'), ('poznan', -6, -2, 'rm'), ('lodz', -7, 5, 'rt'),
        ('ratibor', -6, 4, 'rt'), ('brest', 6, -2, 'lm'),
    ):
        label, lon, lat, *_ = CITIES[key]
        x, y = source.project(lon, lat)
        x = round((x-left)*width/(right-left))
        y = round((y-top)*chart_height/(bottom-top))
        draw.ellipse((x-2, y-2, x+2, y+2), fill=PALE, outline=BG)
        draw.text((x+dx, y+dy), label, font=font(FONT, 16), fill=PALE,
                  anchor=anchor, stroke_width=1, stroke_fill=BG)
    draw.line((0, chart_height, width, chart_height), fill=EDGE)
    y = (chart_height + height)//2
    for x in (12, 19, 26):
        draw.line((x, y, x+3, y), fill=(210, 202, 162), width=2)
    draw.text((35,y), '战前总督府辖界', font=font(FONT,16), fill=PALE, anchor='lm')
    state = '苏德签署议定书' if day == '1977.09.18' else '波兰民政接防'
    draw.text((width-12,y), state, font=font(FONT,16), fill=INK, anchor='rm')
    return image


UKRAINE_BULLETINS = {
    ('1977.06.27', 0): '外喀尔巴阡口岸只放行民货',
    ('1977.07.15', 0): '罗方继续驻守三地',
    ('1977.07.19', 0): '基辅宣布德占区全部解放',
    ('1977.10.02', 0): '基辅以现辖地区加盟',
    ('1977.10.16', 0): '布加勒斯特会谈开幕',
    ('1977.11.01', 0): '罗方商船靠港、货物铁路联运',
    ('1977.11.15', 0): '罗方移交港区及内陆诸县',
}


@lru_cache(maxsize=len(UKRAINE_BULLETINS))
def ukraine_settlement_view(beat_index: int, report: int, palette=None) -> Image.Image:
    day = BEATS[beat_index].date
    source = atlas()
    tick = REPORT_TIMES[day][report]
    owner = screen_control(beat_index, tick)
    return ukraine_settlement_chart(source, source._paint(owner, day, palette=palette), day, report)


def ukraine_settlement_chart(source, plate: Image.Image, day: str, report: int) -> Image.Image:
    """Crop the eastern treaty view from the same plate as the overview."""
    left, top, right, bottom = 418, 514, 825, 782
    places = (
        ('kyiv', 5, 0, 'lm'), ('uzhhorod', 5, -4, 'lb'),
        ('chernivtsi', 5, 0, 'lm'), ('odessa', 5, -3, 'lb'),
        ('izmail', 6, 2, 'lt'),
    )
    if day == '1977.06.27':
        left, top, right, bottom = 355, 512, 605, 677
        places = (('budapest', 6, -4, 'lb'), ('uzhhorod', 6, -4, 'lb'),
                  ('lviv', 6, -3, 'lb'), ('chernivtsi', -6, 5, 'rt'))
    elif day >= '1977.10.16':
        places += (('bucharest', 5, -3, 'lb'),)
    width, height = VIEW_SIZE
    scale = width / (right-left)
    chart_height = round((bottom-top) * scale)
    plate = plate.crop((left,top,right,bottom))
    image = Image.new('RGB', VIEW_SIZE, PANEL)
    image.paste(plate.resize((width,chart_height), Image.Resampling.LANCZOS))
    draw = ImageDraw.Draw(image)
    for key, dx, dy, anchor in places:
        label, lon, lat, *_ = CITIES[key]
        x, y = source.project(lon,lat)
        x, y = round((x-left)*scale), round((y-top)*scale)
        draw.ellipse((x-3,y-3,x+3,y+3),fill=PALE,outline=BG)
        draw.text((x+dx,y+dy),label,font=font(FONT,16),fill=PALE,anchor=anchor,
                  stroke_width=1,stroke_fill=BG)
    draw.line((0,chart_height,width,chart_height),fill=EDGE)
    draw.text((12,(chart_height+height)//2),UKRAINE_BULLETINS[day,report],
              font=font(FONT,16),fill=INK,anchor='lm')
    return image


def belarus_settlement_chart(source, plate: Image.Image) -> Image.Image:
    lon, lat, width = BELARUS
    x, y = source.project(lon, lat)
    height = round(width * VIEW_SIZE[1] / VIEW_SIZE[0])
    left, top = round(x - width / 2), round(y - height / 2)
    image = plate.crop((left, top, left + width, top + height)).resize(
        VIEW_SIZE, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    for key, dx, dy, anchor in (
        ('grodno', 6, -5, 'lb'), ('brest', 7, 3, 'lt'), ('minsk', -7, -3, 'rb'),
        ('vitebsk', -6, -5, 'rb'), ('orsha', -6, 5, 'rt'),
    ):
        name, lon, lat, *_ = CITIES[key]
        x, y = source.project(lon, lat)
        x = round((x - left) * VIEW_SIZE[0] / width)
        y = round((y - top) * VIEW_SIZE[1] / height)
        draw.ellipse((x-3, y-3, x+3, y+3), fill=PALE, outline=BG)
        draw.text((x+dx, y+dy), name, font=font(FONT, 16), fill=PALE, anchor=anchor,
                  stroke_width=1, stroke_fill=BG)
    return image


@lru_cache(maxsize=2)
def belarus_settlement_view(palette=None) -> Image.Image:
    source = atlas()
    day = BELARUS_FINAL_HANDOVER
    plate = source._paint(source.control(day), day, palette=palette)
    return belarus_settlement_chart(source, plate)


def regional_view(main_map: Image.Image, date: str, report: int, *, cities_only=False) -> Image.Image:
    general = EXACT_CROP.get(date, CROPS[bisect_right(CROP_DATES, date) - 1][1])
    crop = SECTOR_CROPS.get((date,report),general)
    lon, lat, width = crop
    x, y = atlas().project(lon, lat)
    height = round(width * VIEW_SIZE[1] / VIEW_SIZE[0])
    left = round(min(max(0, x - width / 2), main_map.width - width))
    top = round(min(max(0, y - height / 2), main_map.height - height))
    tile = (left, top, left + width, top + height)
    detail = main_map.crop(tile).resize(VIEW_SIZE, Image.Resampling.BICUBIC)
    if crop == SILESIA and '1977.08.02' <= date <= '1977.09.23':
        detail = show_district_border(detail, tile, cities_only=cities_only)
    return detail


@lru_cache(maxsize=8)
def district_border_marks(tile: tuple[int, int, int, int]) -> Image.Image:
    from eastmap import POL0
    left, top, right, bottom = tile
    source = atlas()
    region = np.s_[top:bottom, left:right]
    district = np.uint8(source.territory[region] == POL0)
    border = cv2.morphologyEx(district, cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8))
    dots = (source.xx[region] + source.yy[region]) % 7 < 4
    return Image.fromarray(np.uint8((border > 0) & dots & (source.land[region] > 115)) * 200)


def show_district_border(detail: Image.Image, tile: tuple[int, int, int, int], *, cities_only=False) -> Image.Image:
    mask = district_border_marks(tile).resize(VIEW_SIZE, Image.Resampling.BILINEAR)
    detail.paste((210, 202, 162), (0, 0, *VIEW_SIZE), mask)
    if not cities_only:
        draw = ImageDraw.Draw(detail)
        plaque(draw, (12, 265, 157, 291), (16, 27, 29), (111, 110, 85))
        draw.text((25, 279), '战前总督府辖界', font=font(FONT, 16),
                  anchor='lm', fill=(210, 202, 162))
    return detail


class ArchiveReader:
    def __init__(self, name: str):
        path = ARCHIVES / name
        self.video = cv2.VideoCapture(str(path))
        if not self.video.isOpened():
            raise RuntimeError(f'Cannot open archive {path}')
        self.rate = self.video.get(cv2.CAP_PROP_FPS)
        self.last = None
        self.index = -1

    def at(self, seconds: float) -> Image.Image:
        index = int(seconds * self.rate + .001)
        if index != self.index:
            if index != self.index + 1:
                self.video.set(cv2.CAP_PROP_POS_FRAMES, index)
            success, picture = self.video.read()
            if not success:
                raise RuntimeError(f'Archive out of range at {seconds:.2f}s')
            self.last = Image.fromarray(cv2.cvtColor(picture, cv2.COLOR_BGR2RGB))
            self.index = index
        return self.last


@lru_cache(maxsize=2)
def reader(name: str) -> ArchiveReader:
    return ArchiveReader(name)


def footage_view(footage: Archive, frame: int) -> Image.Image:
    picture = reader(footage.file).at(footage.offset + (frame - footage.start) / FPS)
    view = Image.new('RGB', VIEW_SIZE, (6, 11, 14))
    fit = ImageOps.contain(picture, (420, 266), Image.Resampling.BICUBIC)
    view.paste(fit, ((420 - fit.width) // 2, (266 - fit.height) // 2))
    d = ImageDraw.Draw(view)
    d.rectangle((0, 267, 419, 302), fill=(13, 30, 34))
    d.line((0, 267, 419, 267), fill=EDGE)
    d.text((12, 274), footage.label, font=font(FONT, 18), fill=INK, anchor='lt')
    return view


def phase_fraction(shot: Shot, frame: int) -> float:
    beat = BEATS[shot.beat]
    count = len(beat.reports)
    lo, hi = shot.report / count, (shot.report + 1) / count
    if count > 1:
        return lo + (hi - lo) * .55
    return 1.0


@lru_cache(maxsize=18)
def detail_for(date: str, fraction: float, *, cities_only=False) -> Image.Image | None:
    from detail6 import detail
    return detail(date, fraction, cities_only=cities_only)


def local_view(shot: Shot, frame: int, base: Image.Image, motion: Motion | None, *, palette=None,
               cities_only=False) -> Image.Image:
    from detail6 import BATUMI, CRISIS_DIPLOMACY, DIPLOMACY, HARBORS, detail_during, diplomatic
    from north_atlantic import CUES, render
    if shot.footage:
        return footage_view(shot.footage, frame)
    beat = BEATS[shot.beat]
    fraction = phase_fraction(shot, frame)
    stamp = beat.date
    key = (stamp, shot.report)
    if key in UKRAINE_BULLETINS:
        return ukraine_settlement_view(shot.beat, shot.report, palette)
    if key in {('1977.09.18', 1), ('1977.09.23', 1)}:
        return polish_settlement_view(shot.beat, shot.report, palette)
    if key in CAUCASUS_BULLETINS:
        return caucasus_view(shot.beat, shot.report, palette)
    if key == (BELARUS_FINAL_HANDOVER, 0):
        return belarus_settlement_view(palette)
    if key in CUES:
        cues = (*REPORT_TIMES[stamp], beat.end)
        start, end = cues[shot.report:shot.report + 2]
        progress = progress_ease((frame - start) / max(1, min(5 * FPS, end - start - 1)))
        return render(stamp, shot.report, progress, size=VIEW_SIZE)
    if key in CRISIS_DIPLOMACY:
        return diplomatic(stamp, shot.report, cities_only=cities_only)
    if key in SECTOR_CROPS:
        return regional_view(base, stamp, shot.report, cities_only=cities_only)
    cutaway = stamp in DIPLOMACY or stamp in HARBORS or stamp in BATUMI
    cutaway |= stamp == '1977.04.12' or (stamp == '1975.07.14' and shot.report == 1)
    result = None if cutaway else detail_during(
        stamp, motion.target if motion else stamp, motion.progress(frame) if motion else 1.0, fraction,
        main_plate=base, project=atlas().project,
    )
    if result is None:
        result = detail_for(stamp, round(fraction, 3), cities_only=cities_only)
    if result is None:
        return regional_view(base, stamp, shot.report, cities_only=cities_only)
    if result.size != VIEW_SIZE:
        return result.resize(VIEW_SIZE, Image.Resampling.LANCZOS)
    return result


def report_history(shot: Shot) -> list[tuple[str, str]]:
    recent = [(body, BEATS[shot.beat].date) for body in BEATS[shot.beat].reports[:shot.report + 1]]
    i = shot.beat - 1
    while len(recent) < 3 and i >= 0:
        recent[0:0] = [(body, BEATS[i].date) for body in BEATS[i].reports]
        i -= 1
    return recent[-3:]


@lru_cache(maxsize=3)
def fixed_panel(shot_index: int) -> Image.Image:
    shot = SHOTS[shot_index]
    beat = BEATS[shot.beat]
    base = Image.new('RGB', (WIDTH, HEIGHT), BG)
    d = ImageDraw.Draw(base)
    plaque(d, (14, 15, 1454, 65), (12, 27, 32))
    plaque(d, (14, 75, 1453, 1046))
    plaque(d, (1466, 15, 1906, 1053), PANEL)
    d.rectangle((1468, 17, 1904, 81), fill=(15, 34, 37))
    d.rectangle((1487, 33, 1490, 65), fill=(129, 211, 199))
    d.text((1501, 32), '战地电讯', font=font(FONT, 36), fill=INK, anchor='lt')
    d.line((1468, 82, 1904, 82), fill=EDGE)
    d.line((210, 31, 210, 49), fill=FAINT)
    # One unobtrusive progress rail for the full chronicle, with no step count.
    d.line((227, 40, 1424, 40), fill=FAINT, width=2)
    for m in range(1, 11):
        x = 227 + (1424 - 227) * m / 11
        d.line((x, 37, x, 43), fill=(43, 73, 75))

    history = report_history(shot)
    body_face, date_face = font(FONT, 24), font(MONO, 17)
    y = 110
    for position, (body, date) in enumerate(history):
        latest = position == len(history) - 1
        lines = wrap(body, body_face, 356)
        date_top = y + len(lines) * 34 + 8
        if latest:
            d.rectangle((1480, y-13, 1892, date_top+28), fill=(17, 38, 41))
            d.line((1480, y-13, 1480, date_top+28), fill=(94, 168, 154), width=1)
        else:
            d.line((1488, date_top+34, 1881, date_top+34), fill=FAINT)
        color = INK if latest else MUTED
        d.line((1491, y+12, 1502, y+12), fill=color, width=2)
        for index, line in enumerate(lines):
            d.text((1513, y + index * 34), line, font=body_face, fill=color, anchor='lt')
        d.text((1513, date_top), '[' + date + ']', font=date_face, fill=(128, 173, 169), anchor='lt')
        y = date_top + 56
    assert y < 669, (beat.date, y)
    d.line((1480, 687, 1892, 687), fill=FAINT)
    plaque(d, (1476, 707, 1897, 1011), (6, 13, 16))
    for x, bottom in ((1480, 1028), (1892, 1028)):
        d.line((x-3, bottom, x+3, bottom), fill=EDGE, width=1)
    return base




def date_at(beat: int, frame: int) -> date:
    return date.fromordinal(int(CLOCK.day(frame)))


def timeline(image: Image.Image, shot: Shot, frame: int):
    image.paste(date_strip(date_at(shot.beat, frame)), (34, 22))
    d = ImageDraw.Draw(image)
    x = 227 + (1424 - 227) * frame / (BEATS[-1].end - 1)
    d.line((227, 40, x, 40), fill=(68, 126, 118), width=2)
    d.rectangle((x-2, 37, x+2, 43), fill=(147, 213, 197))


def composition(shot: Shot, frame: int) -> Image.Image:
    beat = BEATS[shot.beat]
    motion = motion_at(frame)
    base = theater(shot.beat, frame, motion).copy()
    action_alert(base, beat.date, shot.report)
    image = fixed_panel(shot.index).copy()
    timeline(image, shot, frame)
    image.paste(base, MAP_XY)
    image.paste(local_view(shot, frame, base, motion), VIEW_XY)
    return image


def sample_at(value: str, path: Path):
    frame = min(BEATS[-1].end - 1, timestamp(value))
    shot = SHOTS[bisect_right(SHOT_TIMES, frame) - 1]
    composition(shot, frame).save(path)
    print(path, BEATS[shot.beat].date, shot.report, flush=True)


def encode_beat(index: int, encoder: str, directory: Path) -> tuple[int, int]:
    directory.mkdir(parents=True, exist_ok=True)
    beat = BEATS[index]
    current = [shot for shot in SHOTS if shot.beat == index]
    for shot in current:
        target = directory / f'{shot.index:03}.mp4'
        if target.exists() and target.stat().st_size > 500:
            continue
        temporary = target.with_suffix('.partial.mp4')
        count = shot.end - shot.start
        args = [
            'ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
            '-threads', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1920x1080',
            '-framerate', str(FPS), '-i', 'pipe:0', '-an', '-filter_threads', '1',
            '-vf', 'scale=out_color_matrix=bt709,format=yuv420p',
            '-frames:v', str(count), '-color_range', 'tv', '-color_primaries', 'bt709', '-color_trc', 'bt709',
            '-colorspace', 'bt709', '-video_track_timescale', '60000', '-pix_fmt', 'yuv420p',
        ]
        if encoder == 'hardware':
            args.extend(['-c:v', 'h264_videotoolbox', '-q:v', '75', '-allow_sw', '0',
                         '-realtime', '0', '-profile:v', 'high', '-g', '120', '-bf', '0'])
        else:
            args.extend(['-c:v', 'libx264', '-preset', 'veryfast', '-tune', 'stillimage',
                         '-crf', '18', '-threads', '2', '-g', '120', '-bf', '0'])
        with temporary.with_suffix('.stderr').open('w') as log:
            process = subprocess.Popen(args + [str(temporary)], stdin=subprocess.PIPE, stderr=log)
            try:
                for frame in range(shot.start, shot.end):
                    process.stdin.write(composition(shot, frame).tobytes())
                process.stdin.close()
                if process.wait():
                    raise RuntimeError(temporary.with_suffix('.stderr').read_text())
            except BaseException:
                process.kill()
                process.wait()
                raise
        temporary.replace(target)
    return index, len(current)


def encode(indices: list[int], workers: int, encoder: str, directory: Path):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(encode_beat, i, encoder, directory): i for i in indices}
        for result in as_completed(futures):
            index, count = result.result()
            print(f'{index + 1:02}/{len(BEATS)} {BEATS[index].date} · {count} shots', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sample', nargs='*', metavar='MM:SS')
    parser.add_argument('--beats', nargs='*', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--encoder', choices=('hardware', 'software'), default='hardware')
    parser.add_argument('--directory', type=Path, default=SEGMENTS)
    args = parser.parse_args()
    if args.sample is not None:
        for time in args.sample:
            sample_at(time, HERE / ('sample-' + time.replace(':', '-') + '.png'))
    else:
        encode(args.beats or list(range(len(BEATS))), args.workers, args.encoder, args.directory)
