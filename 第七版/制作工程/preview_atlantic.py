"""Export the northeast Atlantic chapter from the same dispatches and chart used by the feature."""
from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

import film6 as film
import north_atlantic as chart
from dispatch_edit import reading_seconds


FPS = film.FPS
WIDTH, HEIGHT = film.WIDTH, film.HEIGHT
MAP_SIZE = (1232, 889)
MAP_XY = (34, 84)
CONTEXT = {
    ('1977.02.20', 0), ('1977.03.04', 0), ('1977.03.04', 1),
    ('1977.03.12', 0), ('1977.06.12', 0), ('1977.06.12', 1),
    ('1977.08.26', 0), ('1977.08.28', 0), ('1977.08.28', 1),
    ('1977.08.31', 0), ('1977.08.31', 1), ('1977.09.05', 0),
}
CHAPTERS = {
    ('1977.02.12', 0): '爱尔兰以西的接触',
    ('1977.06.12', 0): '第二次核警告',
    ('1977.08.26', 0): '德国发出核通牒',
    ('1977.08.31', 0): '停火与复航',
}


@dataclass(frozen=True)
class Dispatch:
    key: tuple[str, int]
    text: str
    map_key: tuple[str, int]
    frames: int


def timeline():
    selected = set(chart.CUES) | CONTEXT
    reports = []
    last_map = None
    for beat in film.BEATS:
        for index, text in enumerate(beat.reports):
            key = (beat.date, index)
            if key not in selected:
                continue
            if key in chart.CUES:
                last_map = key
            if last_map is None:
                raise ValueError(f'Missing an earlier chart for {key}')
            frames = round(FPS * max(5.0, reading_seconds(text) + .8))
            reports.append(Dispatch(key, text, last_map, frames))
    if selected != {r.key for r in reports}:
        raise ValueError(f'Missing screenplay cues: {selected - {r.key for r in reports}}')
    return reports


def civil_date(value):
    return date.fromisoformat(value.replace('.', '-'))


def report_body(draw, text, y, size, ink):
    face = film.font(film.FONT, size)
    x, available = 1352, 483
    for line in film.wrap(text, face, available-18):
        if face.getlength(line) > available:
            raise ValueError(f'Report line does not fit: {line}')
        draw.text((x, y), line, font=face, fill=ink, anchor='lt')
        y += size * 1.45
    return y


def report_panel(reports, index):
    current = reports[index]
    page = Image.new('RGB', (WIDTH, HEIGHT), film.BG)
    draw = ImageDraw.Draw(page)
    chapter_title = next(CHAPTERS[r.key] for r in reversed(reports[:index+1]) if r.key in CHAPTERS)
    draw.text((36, 39), chapter_title, font=film.font(film.FONT, 36),
              fill=film.INK, anchor='lm')
    draw.text((1881, 39), current.key[0], font=film.font(film.MONO, 31),
              fill=film.INK, anchor='rm')
    draw.line((34, 69, 1886, 69), fill=film.EDGE)
    film.plaque(draw, (1291, 84, 1886, 973), film.PANEL)
    draw.rectangle((1323, 123, 1327, 161), fill=film.INK)
    draw.text((1352, 125), '战地电讯', font=film.font(film.FONT, 36),
              fill=film.INK, anchor='lt')
    draw.line((1324, 188, 1851, 188), fill=film.EDGE)
    y = report_body(draw, current.text, 233, 36, film.INK)
    if y > 606:
        raise ValueError(f'Current dispatch overlaps the history: {current.key}')
    if index:
        prev = reports[index-1]
        draw.line((1324, 625, 1851, 625), fill=film.FAINT)
        draw.text((1352, 658), '上一封', font=film.font(film.FONT, 24),
                  fill=film.MUTED, anchor='lt')
        draw.text((1849, 659), prev.key[0], font=film.font(film.MONO, 21),
                  fill=film.MUTED, anchor='rt')
        if report_body(draw, prev.text, 715, 24, film.MUTED) > 947:
            raise ValueError(f'Previous dispatch exceeds panel: {prev.key}')
    # Month spacing follows civil time, including the pauses from March to June and June to August.
    start = date(1977, 2, 1)
    end = date(1977, 10, 15)
    def month_x(day):
        return round(46+(1872-46)*(day-start).days/(end-start).days)
    current_x = month_x(civil_date(current.key[0]))
    draw.line((46, 1005, 1872, 1005), fill=film.FAINT, width=2)
    draw.line((46, 1005, current_x, 1005), fill=film.EDGE, width=3)
    for month in range(2, 11):
        x = month_x(date(1977, month, 1))
        draw.line((x, 999, x, 1011), fill=film.EDGE)
        draw.text((x, 1022), f'{month}月', font=film.font(film.FONT, 24),
                  fill=film.MUTED, anchor='mt')
    draw.ellipse((current_x-5, 1000, current_x+5, 1010), fill=film.INK)
    return page


def compose(panel, report, tile):
    page = panel.copy()
    page.paste(tile, MAP_XY)
    if report.key != report.map_key:
        # A political or land dispatch changes the wire first. Date the last sea observation.
        draw = ImageDraw.Draw(page)
        x, y = MAP_XY
        footer = y + round(MAP_SIZE[1] * chart.BASE / chart.H)
        draw.rectangle((x, footer+2, x+MAP_SIZE[0]-1, y+MAP_SIZE[1]-1), fill=(13, 26, 31))
        draw.text((x+44, footer+24), f'最近海况   {report.map_key[0]}',
                  font=film.font(film.FONT, 24), fill=film.MUTED, anchor='lt')
        draw.text((x+44, footer+76), chart.CUES[report.map_key].title,
                  font=film.font(film.FONT, 36), fill=film.PALE, anchor='lt')
    return page


def make_sequence(directory, reports):
    manifest = ['ffconcat version 1.0']
    last_name = ''
    for i, report in enumerate(reports):
        panel = report_panel(reports, i)
        previous = None
        start = 0
        for frame in range(report.frames):
            p = frame / max(1, report.frames-1) if report.key == report.map_key else 1.0
            tile = chart.render(*report.map_key, progress=p, size=MAP_SIZE)
            if tile is previous:
                continue
            if previous is not None:
                manifest.append(f'duration {(frame-start)/FPS:.9f}')
            last_name = f'dispatch-{i:03d}-{frame:04d}.png'
            compose(panel, report, tile).save(directory/last_name, compress_level=1)
            manifest.extend((f'file {last_name}', f'option framerate {FPS}'))
            previous, start = tile, frame
        manifest.append(f'duration {(report.frames-start)/FPS:.9f}')
    manifest.extend((f'file {last_name}', f'option framerate {FPS}'))
    listing = directory / 'stills.ffconcat'
    listing.write_text('\n'.join(manifest)+'\n', encoding='utf-8')
    return listing


def chapters(directory, reports):
    boundaries = []
    tick = 0
    for report in reports:
        if report.key in CHAPTERS:
            boundaries.append((tick, CHAPTERS[report.key]))
        tick += report.frames
    if len(boundaries) != len(CHAPTERS) or boundaries[0][0] != 0:
        raise ValueError('Missing Atlantic review chapter')
    lines = [';FFMETADATA1', 'title=伏尔加回声 · 东北大西洋对峙']
    for i, (start,title) in enumerate(boundaries):
        end = boundaries[i+1][0] if i+1<len(boundaries) else tick
        lines.extend(('[CHAPTER]', f'TIMEBASE=1/{FPS}', f'START={start}',
                      f'END={end}', f'title={title}'))
    metadata = directory / 'chapters.ffmetadata'
    metadata.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return metadata


def verify(target, frames):
    data = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-of', 'json', '-show_streams', '-show_chapters', str(target),
    ]))
    video = next(s for s in data['streams'] if s['codec_type']=='video')
    audio = next(s for s in data['streams'] if s['codec_type']=='audio')
    actual = video['width'],video['height'],video['avg_frame_rate'],int(video['nb_frames'])
    if actual != (WIDTH,HEIGHT,f'{FPS}/1',frames):
        raise RuntimeError(f'Encoded frame count or format differs: {actual}')
    if audio['channels'] != 2 or abs(float(audio['duration'])-frames/FPS) > .05:
        raise RuntimeError(f'Unexpected score timing: {audio["duration"]}')
    if [ch['tags']['title'] for ch in data['chapters']] != list(CHAPTERS.values()):
        raise RuntimeError('Encoded chapters differ from the dispatch table')


def export(target, encoder):
    target = target.resolve()
    reports = timeline()
    frames = sum(r.frames for r in reports)
    duration = frames/FPS
    with TemporaryDirectory(prefix='atlantic-cut-', dir=target.parent) as tmp:
        directory = Path(tmp)
        listing = make_sequence(directory, reports)
        meta = chapters(directory, reports)
        candidate = directory / 'review.mp4'
        codec = ['-c:v', encoder, '-allow_sw', '1', '-b:v', '10M'] if encoder=='h264_videotoolbox' else [
            '-c:v', encoder, '-preset', 'veryfast', '-crf', '18']
        subprocess.run([
            'ffmpeg','-nostdin','-v','error','-y','-safe','0','-f','concat','-i',str(listing),
            '-i',str(film.HERE/'score6.m4a'),'-f','ffmetadata','-i',str(meta),
            '-map','0:v:0','-map','1:a:0','-map_metadata','2','-map_chapters','2',
            '-vf',f'fps={FPS},scale=out_color_matrix=bt709,format=yuv420p',
            *codec,'-g','120','-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709',
            '-c:a','aac','-b:a','192k','-af',f'volume=0.65,afade=t=out:st={duration-2:.6f}:d=2',
            '-t',f'{duration:.9f}','-video_track_timescale','60000','-movflags','+faststart',str(candidate)
        ],check=True)
        verify(candidate, frames)
        candidate.replace(target)
    print(f'{len(reports)} dispatches; {len(chart.CUES)} chart cues; {frames} frames; {duration:.3f} s; {target}')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--encoder', choices=['h264_videotoolbox','libx264'], default='h264_videotoolbox')
    args = parser.parse_args()
    export(args.output, args.encoder)
