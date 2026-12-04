"""Render the short review cut using the production compositor."""
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import subprocess


import film6 as film


def cue(day, report=0, offset=0):
    return film.REPORT_TIMES[day][report] + round(offset*film.FPS)


INTERVALS = (
    (cue('1976.07.27'), cue('1976.08.16',0,4), 6),
    (cue('1977.03.18'), cue('1977.03.28',1,3), 7),
    (cue('1977.06.20',1), cue('1977.06.27'), 3),
    (cue('1977.06.27'), cue('1977.06.27',1), 5),
    (cue('1977.06.27',1), cue('1977.07.03',1,4), 3),
    (cue('1977.07.13',1,-2), cue('1977.07.19'), 6),
    (cue('1977.07.19'), cue('1977.07.19',1), 5),
    (cue('1977.07.19',1), cue('1977.07.19',1,4), 4),
    (cue('1977.08.02',1), cue('1977.08.12',2,5), 9),
    (cue('1977.08.16'), cue('1977.08.30',0,5), 8),
    (cue('1977.09.23'), cue('1977.09.23',2), 10),
    (cue('1977.10.02'), cue('1977.10.02',1), 6),
    (cue('1977.10.04',2), cue('1977.10.04',2,6), 6),
    (cue('1977.10.16'), cue('1977.11.01'), 6),
    (cue('1977.11.01'), cue('1977.11.15'), 6),
    (cue('1977.11.15'), cue('1977.11.15',0,7), 7),
)
CHAPTER_TITLES = (
    '祖布佐夫回撤与反攻', '基辅与拉脱维亚东部', '塔林易手',
    '匈牙利维持外喀尔巴阡口岸管制', '塞港复航与里加',
    '新罗西斯克近郊上岸', '基辅宣布乌克兰德占区解放', '新罗西斯克港易手',
    '登陆区与库班内陆会合', '上西里西亚临时军占', '苏军撤回与波兰接管原总督府',
    '乌克兰以现辖地区加盟', '高加索全境收复',
    '布加勒斯特会谈', '签署敖德萨协定', '罗方移交乌属地区',
)
WIDTH, HEIGHT = film.WIDTH, film.HEIGHT


def write_chapters(path):
    lines = [';FFMETADATA1', 'title=伏尔加回声 · 波罗的海至高加索 · 战线审阅片']
    start = 0
    for (_, _, seconds), title in zip(INTERVALS, CHAPTER_TITLES, strict=True):
        lines.extend(('[CHAPTER]', 'TIMEBASE=1/1000', f'START={start*1000}',
                      f'END={(start+seconds)*1000}', f'title={title}'))
        start += seconds
    path.write_text(chr(10).join(lines) + chr(10))


def feature_frame(interval, index):
    start, end, seconds = interval
    count = seconds * film.FPS
    return start + (end - start) * index // count


def render_interval(target, interval):
    start, end, seconds = interval
    count = seconds * film.FPS
    command = [
        'ffmpeg', '-nostdin', '-v', 'error', '-y',
        '-f', 'rawvideo', '-pixel_format', 'rgb24',
        '-video_size', f'{WIDTH}x{HEIGHT}', '-framerate', str(film.FPS), '-i', '-',
        '-an', '-c:v', 'h264_videotoolbox', '-allow_sw', '1', '-b:v', '12M',
        '-pix_fmt', 'yuv420p', '-video_track_timescale', '60000', str(target),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for index in range(count):
            tick = feature_frame(interval, index)
            shot = film.SHOTS[bisect_right(film.SHOT_TIMES, tick) - 1]
            frame = film.composition(shot, tick)
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError(f'Preview encode failed for {start}–{end}')
    print(f'{start}–{end}', flush=True)


def preview(path):
    duration = sum(seconds for _, _, seconds in INTERVALS)
    with TemporaryDirectory(prefix='volga-review-') as temporary:
        working = Path(temporary)
        videos = [working / f'cut-{i}.mp4' for i in range(len(INTERVALS))]
        with ProcessPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(render_interval, videos, INTERVALS):
                pass
        chapters = working / 'chapters.ffmetadata'
        write_chapters(chapters)
        manifest = working / 'preview.ffconcat'
        manifest.write_text('ffconcat version 1.0\n' + ''.join(f'file {v.name}\n' for v in videos))
        subprocess.run([
            'ffmpeg', '-nostdin', '-v', 'error', '-y',
            '-f', 'concat', '-i', str(manifest), '-i', str(film.HERE / 'score6.m4a'),
            '-i', str(chapters), '-map_metadata', '2', '-map_chapters', '2',
            '-map', '0:v:0', '-map', '1:a:0', '-t', str(duration),
            '-c:v', 'copy', '-c:a', 'aac', '-movflags', '+faststart',
            '-af', f'volume=0.65,afade=t=out:st={duration - 1.2}:d=1.2', str(path),
        ], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    preview(parser.parse_args().output)
