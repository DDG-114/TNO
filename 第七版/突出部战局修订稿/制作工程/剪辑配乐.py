"""按短版电讯时钟，重奏原配乐中选定的乐句；运行后生成 score15.m4a。"""
import csv
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
NOTES = PROJECT / '第六版/制作工程/score6_notes.json'
PLAYER = PROJECT / '第五版/制作工程/score5/render-score'
SECONDS = 900
RATE = 48000


def bulletin_times(path):
    clock = {}
    cursor = 0
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            clock[(row['date'], int(row['report']))] = cursor
            cursor += int(row['seconds'])
    if cursor != SECONDS:
        raise ValueError(f'时间表应为 {SECONDS} 秒，当前为 {cursor} 秒')
    return clock


def score_phrases(clock):
    # 每对数值为原始 21:08 乐谱中的乐句起止。按乐句长度分配本片各段的拍长。
    # 轻微的人奏偏移保留在分轨音符里。cut 表示从原乐段取整小节。
    def cut(start, end, bars, first, last):
        bar = (end - start) / bars
        return start + bar * first, start + bar * last

    def moment(day, report=0):
        return clock[day, report]

    return [
        # 入盟、宣战、由三个方向进入前线。
        (0, (cut(0, 28, 6, 0, 4), cut(28, 60, 9, 0, 5))),
        (moment('1975.07.14'), ((60, 92), (92, 120))),
        # 合围由低弦和短号推动；巷战时减为拨弦和独奏，再让木管领出解放主题。
        (93, (cut(120, 152, 9, 0, 5), cut(152, 180, 10, 0, 4))),
        (moment('1975.11.07'), (cut(383, 411, 5, 0, 3), cut(239, 284, 8, 4, 6))),
        (moment('1975.11.26'), (cut(180, 239, 8, 0, 1),)),
        # 新战线逐渐被封闭。《伏尔加船夫曲》呼号在保留的城区中继续，由低音木管应答。
        (153, (cut(239, 284, 8, 0, 5), cut(284, 350, 8, 0, 5))),
        (moment('1976.05.25'), ((350, 366), (366, 383), cut(383, 411, 5, 0, 2))),
        (moment('1976.07.10'), (cut(383, 411, 5, 2, 5), cut(411, 447, 8, 0, 4))),
        (moment('1976.08.08'), ((447, 461), (461, 475))),
        # 西进后半段完整引用副歌；这里在刚接通道路时让圆号先奏出首句。
        (moment('1976.09.04'), ((475, 475 + 46 * 16 / 65),)),
        # 斯摩棱斯克、进入乌克兰、爱尔兰外海和基辅。
        (328, (cut(521, 554, 12, 0, 8), (554, 579), cut(579, 606, 8, 0, 5))),
        (moment('1977.02.12'), (cut(606, 637, 9, 0, 3),)),
        (moment('1977.02.20'), ((652, 698),)),
        (moment('1977.03.18'), (cut(698, 713, 6, 0, 4),)),
        (moment('1977.03.28'), ((713, 744), cut(744, 775, 12, 0, 3))),
        # 克里米亚、海上增援和黑海登陆，登陆区与内陆接通后再回到大编制。
        (513, (cut(744, 775, 12, 0, 10),)),
        (moment('1977.06.12'), ((840, 858), (858, 891), cut(891, 941, 16, 0, 4))),
        (moment('1977.07.13', 1), ((809, 840), cut(891, 941, 16, 5, 16))),
        (moment('1977.08.12', 2), ((941, 980),)),
        # 抵达德境，海上对峙达到顶点，接触解除后收去铜管。
        (703, (cut(980, 1015, 12, 0, 4),)),
        (moment('1977.08.26'), ((1015, 1032), cut(1032, 1067, 12, 0, 7))),
        (moment('1977.08.28', 2), ((1067, 1085),)),
        # 768秒是全线停火。让上一句的厅堂混响自行消散，再让英国管和竖琴开口。
        (768, ()),
        (769.35, ((1085, 1120), (1120, 1168), cut(1168, 1204, 12, 0, 6))),
        (moment('1977.11.15'), (cut(1204, 1251, 14, 0, 7),)),
        (moment('1978.10.01'), ((1251, 1268),)),
    ]


def read_note_pairs(events):
    notes = []
    sounding = {}
    for e in events:
        part = (e['track'], e['key'])
        if e['velocity']:
            sounding[part] = (e['time'], e['velocity'])
        elif part in sounding:
            onset, velocity = sounding.pop(part)
            notes.append((onset, e['time'], *part, velocity))
    if sounding:
        raise ValueError('原谱存在未释放的音符')
    return sorted(notes)


def reorchestrate(source, groups):
    library = read_note_pairs(source['events'])
    voices = defaultdict(list)
    for i, (dest, intervals) in enumerate(groups):
        stop = groups[i + 1][0] if i + 1 < len(groups) else SECONDS
        if stop <= dest:
            raise ValueError(f'音乐转场次序错误 {dest}、{stop}')
        if not intervals:
            continue
        scale = (stop - dest) / sum(hi - lo for lo, hi in intervals)
        for lo, hi in intervals:
            for onset, release, tr, key, velocity in library:
                # 原谱的重拍有不到9毫秒的人奏提前。保留这些重拍，但不在新句补奏上一句的残音。
                if not lo - .009 <= onset < hi - .009:
                    continue
                start = dest + max(0, onset - lo) * scale
                end = dest + (min(release, hi) - lo) * scale
                if tr in (7, 11) and start >= 768:
                    continue
                if start < end:
                    voices[tr, key].append((start, end, velocity))
            dest += (hi - lo) * scale

    # 终止前由低音定音鼓稀疏应答。12:48起只留下弦乐、木管与厅堂余响。
    for onset, pitch, velocity in ((751, 45, 50), (755, 45, 46), (759, 45, 42),
                                   (763.2, 38, 38), (766.1, 38, 31)):
        voices[7, pitch].append((onset, onset + .45, velocity))

    events = []
    for (tr, key), phrases in voices.items():
        phrases.sort()
        for i, (onset, release, velocity) in enumerate(phrases):
            if i + 1 < len(phrases):
                release = min(release, phrases[i + 1][0] - .001)
            if release <= onset:
                continue
            for when, vel in ((onset, velocity), (release, 0)):
                events.append(dict(time=round(when, 5), track=tr, key=key, velocity=vel))
    events.sort(key=lambda e: (e['time'], e['velocity']))
    assert not any(e['track'] in (7, 11) and e['time'] >= 768 and e['velocity'] for e in events)
    return dict(duration=SECONDS, instruments=source['instruments'], events=events)


def build():
    clock = bulletin_times(HERE / '剪辑表.tsv')
    score = reorchestrate(json.loads(NOTES.read_text()), score_phrases(clock))
    with TemporaryDirectory(prefix='volga-15min-score-') as name:
        stage = Path(name)
        performance = stage / 'performance.json'
        raw = stage / 'instruments.wav'
        performance.write_text(json.dumps(score))
        subprocess.run([str(PLAYER), str(performance), str(raw)], check=True)
        # 双遍响度测量可保存原有强弱层次。尾部淡出仅作用于最后的残响。
        fades = 'afade=t=in:st=0:d=0.24,afade=t=out:st=897.6:d=2.4'
        norm = 'loudnorm=I=-18:TP=-1.9:LRA=18'
        common = ['ffmpeg', '-nostdin', '-hide_banner', '-nostats', '-i', str(raw)]
        measure = subprocess.run(common + ['-af', fades + ',' + norm + ':print_format=json',
                                '-f', 'null', '-'], capture_output=True, text=True, check=True)
        stats = json.loads(re.findall(r'\{\s*"input_i".*?\}', measure.stderr, flags=re.S)[-1])
        norm += (f":measured_I={stats['input_i']}:measured_TP={stats['input_tp']}"
                 f":measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}"
                 f":offset={stats['target_offset']}:linear=true")
        target = HERE / 'score15.m4a'
        partial = stage / target.name
        length = SECONDS * RATE
        filters = (f'{fades},{norm},aresample={RATE},apad=whole_len={length},'
                   f'atrim=end_sample={length}')
        subprocess.run(common + ['-v','error','-af', filters, '-ar', str(RATE), '-ac', '2',
                         '-map_metadata', '-1', '-c:a', 'aac', '-b:a', '256k',
                         '-movflags', '+faststart', str(partial)], check=True)
        info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams',
                    'a:0', '-show_streams','-of','json',str(partial)]))['streams'][0]
        assert (int(info['duration_ts']), info['time_base'], info['channels']) == (length, '1/48000', 2)
        partial.replace(target)
    print(f'已生成十五分钟器乐配乐，共 {len(score["events"]) // 2} 个音符。')


if __name__ == '__main__':
    build()
