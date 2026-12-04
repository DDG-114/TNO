"""Validate the full shot queue and mux a seeking-friendly delivery MP4."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

from film6 import BEATS, FPS, HERE, SEGMENTS, SHOTS

VIDEO_DIR = HERE.parent
VIDEO_NAME = '伏尔加回声_敖德萨协定_1080p60.mp4'
CHAPTERS = (
    ('1975.02.18', '哈萨克加盟与宣战'), ('1975.10.24','莫斯科围城'),
    ('1975.12.03','列宁格勒、祖布佐夫与里海'), ('1976.08.08','八月反攻'),
    ('1977.02.12','罗科尔对峙与第一次核危机'), ('1977.05.02','克里米亚与波罗的海'),
    ('1977.07.13','黑海登陆与波兰接防'), ('1977.08.24','核最后通牒与高加索北麓'),
    ('1977.09.05','停火与各地交接'), ('1977.10.12','黑海港口谈判'),
    ('1977.10.16','敖德萨协定'), ('1978.02.15','巴统协议'),
)


def probe(path: Path) -> dict:
    return json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', str(path)
    ]))


def check_shot(shot):
    path = SEGMENTS / f'{shot.index:03}.mp4'
    stream = probe(path)['streams'][0]
    assert int(stream['nb_frames']) == shot.end - shot.start, (path, stream)
    assert (stream['width'], stream['height'], stream['avg_frame_rate'], stream['codec_name']) == (
        1920, 1080, '60/1', 'h264'
    ), (path, stream)
    return 'file ' + path.name + '\n' + f'duration {(shot.end-shot.start)/FPS:.9f}\n'


def package():
    with ThreadPoolExecutor(max_workers=5) as pool:
        files = list(pool.map(check_shot, SHOTS))
    concat = SEGMENTS / 'assembly.ffconcat'
    concat.write_text('ffconcat version 1.0\n' + ''.join(files))
    metadata = HERE / 'chapters.ffmetadata'
    starts = {b.date:b.start for b in BEATS}
    mark = [(starts[day], name) for day, name in CHAPTERS]
    duration = BEATS[-1].end / FPS
    score_duration = float(probe(HERE / 'score6.m4a')['streams'][0]['duration'])
    tags = ';FFMETADATA1\ntitle=伏尔加回声 · 从波罗的海到高加索\n'
    for i, (start, label) in enumerate(mark):
        end = mark[i+1][0] if i+1 < len(mark) else BEATS[-1].end
        tags += f'[CHAPTER]\nTIMEBASE=1/{FPS}\nSTART={start}\nEND={end}\ntitle={label}\n'
    metadata.write_text(tags)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    output = VIDEO_DIR / VIDEO_NAME
    partial = output.with_suffix('.partial.mp4')
    subprocess.run([
        'ffmpeg','-nostdin','-v','error','-y','-safe','0','-f','concat','-i',str(concat),
        '-i',str(HERE / 'score6.m4a'),'-i',str(metadata),'-map','0:v:0','-map','1:a:0',
        '-map_metadata','2','-map_chapters','2','-c:v','copy','-c:a','aac','-b:a','192k','-af',
        f'atempo={score_duration / duration:.9f},apad,atrim=duration={duration}', '-video_track_timescale','60000',
        '-bsf:v','h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1,'
                 'setts=pts=N*1000:dts=N*1000:duration=1000:time_base=1/60000',
        '-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709',
        '-movflags','+faststart+write_colr',str(partial),
    ], check=True)
    summary = probe(partial)
    picture, audio, *_ = summary['streams']
    assert int(picture['nb_frames']) == BEATS[-1].end, picture
    assert (picture['width'], picture['height'], picture['r_frame_rate']) == (1920, 1080, '60/1'), picture
    assert picture['avg_frame_rate'] == '60/1', picture
    assert all(picture.get(key) == 'bt709' for key in ('color_primaries', 'color_transfer', 'color_space')), picture
    assert abs(float(picture['duration']) - duration) <= .002 and abs(float(audio['duration']) - duration) <= .021
    assert (audio['sample_rate'], audio['channels'], audio['codec_name']) == ('48000', 2, 'aac'), audio
    partial.replace(output)
    (HERE / 'verified-media-ukraine-treaty.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(output, picture['nb_frames'], picture['avg_frame_rate'], summary['format']['duration'], flush=True)


if __name__ == '__main__':
    package()
