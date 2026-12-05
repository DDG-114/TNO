"""用同一条成片时间线导出地形修订版、审阅片或单帧。"""
import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1] / '突出部战局修订稿' / '制作工程'
# 各版都有同名入口。新开的编码进程也须首先找到这一版的剪辑表与构图。
sys.path.insert(0, str(PREVIOUS))
import 生成视频 as cut

# 每段完整保留原电讯、剪辑节奏与配乐。相邻时间段连续播放。
REVIEW = (
    (467, 490, '基辅与第聂伯河'),
    (576, 581, '塞瓦斯托波尔复航'),
    (591, 597, '里加与白俄罗斯北缘'),
    (603, 615, '新罗西斯克海岸'),
    (621, 646, '明斯克、港区与维尔纽斯'),
    (672, 680, '库班会合'),
    (752, 758, '捷列克河谷'),
)
NAME = '伏尔加回声_地形与交通修订'
LEGACY_INSET = cut.inset


def revised_inset(index, frame, src, base):
    import blacksea_revision
    import kyiv_revision
    cue = cut.CUES[index]
    chart = blacksea_revision.inset(cue.key, src)
    if chart is not None:
        return chart
    chart = LEGACY_INSET(index, frame, src, base)
    return kyiv_revision.annotate(chart, src) if cue.view == 'kyiv' else chart


def install():
    """子进程和单帧预览共用一套地图、镜位和放映时钟。"""
    if cut.inset is revised_inset:
        return
    import kyiv_revision
    import minsk_revision
    kyiv_revision.install()
    minsk_revision.install()
    cut.inset = revised_inset


def chapters(review):
    if review:
        return REVIEW
    cursor = 0
    result = []
    for title, seconds in cut.CHAPTERS:
        result.append((cursor, cursor + seconds, title))
        cursor += seconds
    return result


def soundtrack(directory, spans, review):
    music = PREVIOUS / 'score15.m4a'
    if not music.is_file():
        music = cut.score_for_cut()
    if not review:
        return music
    filters = []
    for i, (start, stop, _) in enumerate(spans):
        duration = stop - start
        filters.append(
            f'[0:a]atrim=start={start}:end={stop},asetpts=PTS-STARTPTS,'
            f'afade=t=in:d=0.025,afade=t=out:st={duration - .035}:d=0.035[a{i}]'
        )
    sources = ''.join(f'[a{i}]' for i in range(len(spans)))
    filters.append(f'{sources}concat=n={len(spans)}:v=0:a=1[out]')
    path = directory / 'music.m4a'
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', str(music),
                    '-filter_complex', ';'.join(filters), '-map', '[out]', '-c:a', 'aac',
                    '-b:a', '256k', str(path)], check=True)
    return path


def render(output, review):
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    spans = chapters(review)
    indices = [i for i, cue in enumerate(cut.CUES)
               if any(start * cut.FPS <= cue.start and cue.end <= stop * cut.FPS
                      for start, stop, _ in spans)]
    seconds = sum(stop - start for start, stop, _ in spans)
    frames = sum(cut.CUES[i].end - cut.CUES[i].start for i in indices)
    if frames != seconds * cut.FPS:
        raise ValueError('审阅时间段须和电讯起止帧对齐')
    with TemporaryDirectory(prefix='.volga-render-', dir=output.parent) as scratch:
        directory = Path(scratch)
        music = soundtrack(directory, spans, review)
        with ProcessPoolExecutor(max_workers=3, initializer=install) as workers:
            clips = list(workers.map(cut.encode_cue, ((i, directory) for i in indices)))
        manifest = directory / 'shots.ffconcat'
        lines = ['ffconcat version 1.0']
        for i, clip in zip(indices, clips, strict=True):
            nframes = cut.CUES[i].end - cut.CUES[i].start
            lines.extend((f'file {clip.name}', f'duration {nframes / cut.FPS:.9f}'))
        manifest.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        tags = [';FFMETADATA1', f'title=伏尔加回声 · 地形与交通修订{"审阅片" if review else "版"}']
        cursor = 0
        for start, stop, name in spans:
            end = cursor + (stop - start) * cut.FPS
            tags.extend(('[CHAPTER]', 'TIMEBASE=1/60', f'START={cursor}', f'END={end}', f'title={name}'))
            cursor = end
        metadata = directory / 'chapters.ffmetadata'
        metadata.write_text('\n'.join(tags) + '\n', encoding='utf-8')
        staged = directory / 'complete.mp4'
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 'concat', '-safe', '0',
                        '-i', str(manifest), '-i', str(music), '-f', 'ffmetadata', '-i', str(metadata),
                        '-map', '0:v:0', '-map', '1:a:0', '-map_metadata', '2', '-map_chapters', '2',
                        '-c', 'copy', '-bsf:v', 'h264_metadata=colour_primaries=1:transfer_characteristics=1:'
                        'matrix_coefficients=1,setts=pts=N*1000:dts=N*1000:duration=1000:time_base=1/60000',
                        '-video_track_timescale', '60000', '-color_primaries', 'bt709', '-color_trc', 'bt709',
                        '-colorspace', 'bt709', '-movflags', '+faststart+write_colr', str(staged)], check=True)
        info = json.loads(subprocess.check_output(
            ['ffprobe', '-v', 'error', '-show_streams', '-show_chapters', '-of', 'json', str(staged)]))
        video, audio = info['streams'][:2]
        assert (int(video['nb_frames']), video['avg_frame_rate'], video['width'], video['height']) == (
            frames, '60/1', 1920, 1080)
        assert abs(float(audio['duration']) - seconds) < .022 and audio['channels'] == 2
        assert [c['tags']['title'] for c in info['chapters']] == [s[2] for s in spans]
        staged.replace(output)
    print(output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--review', dest='review', action='store_true', default=True, help='导出修订片段（默认）')
    mode.add_argument('--full', dest='review', action='store_false', help='导出完整影片')
    mode.add_argument('--sample', type=float, metavar='秒数', help='按原片放映时间抽帧')
    parser.add_argument('--output', type=Path)
    opts = parser.parse_args()
    if opts.sample is not None:
        frame = round(opts.sample * cut.FPS)
        if not 0 <= frame < cut.TOTAL:
            parser.error('样帧时间须在 0 至不足 900 秒内')
        install()
        target = opts.output or HERE.parent / f'样帧_{frame}.png'
        target.parent.mkdir(parents=True, exist_ok=True)
        cut.composition(bisect_right(cut.STARTS, frame) - 1, frame).save(target)
    else:
        suffix = '审阅片' if opts.review else '版'
        render(opts.output or HERE.parent / f'{NAME}{suffix}_1080p60.mp4', opts.review)
