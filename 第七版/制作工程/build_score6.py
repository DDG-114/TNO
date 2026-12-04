"""Create the continuous 21:08 instrumental score aligned to the revised film."""
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
import json
import math
import subprocess

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / '第四版/制作工程/score4/compose.py'
SYNTH = HERE.parents[1] / '第五版/制作工程/score5/render-score'
DURATION = 1268
RATE = 48000

# Reuse existing orchestrator definitions without invoking its original schedule.
common = BASE.read_text().split('for section in sections:', 1)[0]
common = common.replace('479.68', str(DURATION - 0.65))
orchestra = {'__file__': str(BASE)}
exec(compile(common, str(BASE), 'exec'), orchestra)
historical = json.loads((BASE.parent / 'performance.json').read_text())
notes = orchestra['notes']
add_note = orchestra['note']
add_line = orchestra['line']
add_bed = orchestra['bed']
add_anthem = orchestra['score_section']

# Long stretches in the new edit get new cue material at the original playing tempo.
# Held transitions preserve full phrasing near liberation and through the winter.
early_clock = (
    (0, 0), (24, 28), (52, 60), (86, 92), (108, 120), (130, 152),
    (154, 180), (178, 239), (200, 284), (226, 350), (246, 366),
    (263, 383), (282, 411), (312, 447), (324, 461), (340, 475),
    (386, 521),
)
source_times, cut_times = zip(*early_clock)

def remap_time(seconds):
    i = min(len(early_clock) - 2, bisect_right(source_times, seconds) - 1)
    return cut_times[i] + (seconds - source_times[i]) * (cut_times[i+1] - cut_times[i]) / (source_times[i+1] - source_times[i])

def load_early_performance():
    active = {}
    for event in historical['events']:
        start = event['time']
        if start >= 386:
            break
        key = (event['track'], event['key'])
        if event['velocity']:
            active[key] = (start, event['velocity'])
            continue
        if key in active:
            beginning, velocity = active.pop(key)
            a, b = remap_time(beginning), remap_time(start)
            notes[key].append((a, b, velocity))
    for key, (beginning, velocity) in active.items():
        notes[key].append((remap_time(beginning), 520.94, velocity))

def duration(melody):
    return sum(beats for _, beats in melody)

def line_at(start, stop, melody, track, velocity, trans, fit):
    span = stop - start
    beat = min(.88, span * fit / duration(melody))
    add_line(track, melody, start, beat, velocity, trans, .92)

def cue(start, stop, style, chord_names, level, themes=()):
    """A changing phrase pattern with room for sparse solo motifs."""
    q = (stop - start) / (4 * len(chord_names))
    for i, token in enumerate(chord_names):
        when = start + i * 4 * q
        target = level + math.sin(i * .8) * 4 + 3 * (i / len(chord_names))
        add_bed(when, q, token, style, i, len(chord_names), target)
    for bar, tune, track, velocity, transpose in themes:
        anchor = start + bar * q * 4
        line_at(anchor, stop, tune, track, velocity, transpose, .98)

wire, signal, descent, parley, fanfare, boat, boat_call, boat_reply, march, verse, closing = (
    orchestra[name] for name in (
        'wire', 'signal', 'descent', 'parley', 'fanfare', 'boat',
        'boat_call', 'boat_reply', 'march', 'verse', 'closing',
    )
)
crisis = [(50, 1.75), (53, .75), (51, 1.5), (57, 1.75), (56, .25), (50, 2)]
sea = [(62, 2), (65, 1), (69, 2), (67, 1), (64, 2), (62, 2), (57, 2)]
resolve = [(62, 2.25), (64, .75), (66, 1), (69, 2), (74, 2), (71, 1), (69, 2), (66, 1), (62, 4)]
load_early_performance()

# Add changing colour inside the three lengthened passages.
line_at(190, 212, wire + descent, 1, 53, 0, .74)
line_at(211, 225, signal, 3, 52, 0, .68)
line_at(228, 238, fanfare, 8, 67, 0, .88)
line_at(291, 320, parley + boat_call, 12, 55, -12, .8)
line_at(326, 348, wire + signal, 6, 57, 0, .76)

# Rzhev/spread south, diplomacy, Dnipro, the Black Sea, and first settlement.
cue(521, 554, 'arrival', 'DGdbVDdgBDVV', 62, [(0, fanfare, 3, 77, 0), (3.5, signal, 6, 67, 0), (7.0, closing, 12, 64, -12)])
cue(554, 579, 'wire', 'dBoegdgV', 56, [(0, wire, 13, 63, 0), (3.1, descent, 12, 62, -12), (5.5, signal, 6, 66, 0)])
cue(579, 606, 'drive', 'dVVgBCgdDdVV', 66, [(0, march[:21], 3, 76, 0), (5.6, signal, 1, 70, 12), (9, fanfare, 8, 76, 0)])
cue(606, 637, 'pocket', 'udBoausoV', 57, [(1.1, sea, 13, 64, -12), (3.9, crisis, 12, 70, 0), (6.7, crisis, 4, 57, 0)])
cue(637, 652, 'train', 'dBsVsd', 62, [(0, signal, 1, 68, 0), (2.5, wire, 4, 60, -12)])
cue(652, 698, 'table', 'uBdoVBaugDbe', 57, [(0.25, crisis, 12, 65, 0), (2.7, wire, 10, 63, 0), (5.1, sea, 13, 57, -12), (8.4, descent, 14, 60, 0), (10.1, signal, 6, 60, 0)])
cue(698, 713, 'drive', 'dBdgVV', 66, [(0, signal, 3, 72, 0), (2.9, fanfare, 8, 71, 0)])
cue(713, 744, 'bell', 'DGGVDDbGGDeV', 60, [(0, verse, 13, 69, 0), (5.2, closing, 15, 70, 0), (8.6, fanfare, 3, 72, 0)])
cue(744, 775, 'river', 'ugdBgsdBFCVV', 63, [(0.3, boat_call + boat_reply, 12, 68, 0), (3.8, signal, 6, 66, 0), (7.8, wire, 14, 67, 0)])
cue(775, 809, 'train', 'dBBFCgdVDGVV', 66, [(0, sea, 13, 69, 0), (4.4, descent, 12, 67, -12), (7.8, signal, 3, 74, 0)])
cue(809, 840, 'drive', 'ddgsdBooBgVd', 70, [(0, crisis, 3, 73, 0), (3.75, signal, 1, 73, 12), (7.1, fanfare, 8, 79, 0)])
cue(840, 858, 'pocket', 'uBouso', 58, [(0, crisis, 12, 69, 0), (2.4, sea, 4, 57, -12)])
cue(858, 891, 'arrival', 'DGbdgDGBFCdV', 65, [(0, fanfare, 3, 77, 0), (4.1, parley, 13, 61, 0), (8.7, wire, 6, 66, 0)])
cue(891, 941, 'wire', 'aBdGVDGbGddBDGDD', 60, [(0.2, descent, 12, 63, -12), (3.7, parley, 6, 66, 0), (8.2, signal, 13, 66, 0), (12.1, resolve, 3, 68, 0)])
add_anthem(941, 980, 16, 'anthem', 'DDGGVVDDDVDbEVVVDDGGVVDDGGDeVVDD', 70, 80)

# Advance to the German border and the third nuclear crisis.
cue(980, 1015, 'train', 'BdgVdVsBdoVVu', 66, [(0, march[8:21], 3, 73, 0), (4.1, descent, 6, 66, 0), (8.25, signal, 1, 70, 0)])
cue(1015, 1032, 'drive', 'udBoVdo', 62, [(0, crisis, 3, 70, 0), (3.0, descent, 12, 69, -12)])
cue(1032, 1067, 'pocket', 'uBosuBdBoVVu', 62, [(0.05, crisis, 12, 72, 0), (3.5, sea, 13, 64, -12), (7.2, crisis, 14, 65, 0), (9.9, wire, 10, 55, 0)])
cue(1067, 1085, 'table', 'ugbGoDu', 56, [(0.1, parley, 13, 59, 0), (3.4, descent, 12, 59, -12)])
cue(1085, 1120, 'peace', 'DGbGeDGVDbDb', 55, [(0.2, parley, 13, 64, 0), (4.8, boat_call + boat_reply, 12, 62, 0), (9.0, closing, 15, 59, 0)])
cue(1120, 1168, 'peace', 'DGbGGDbeDGVGGDeD', 55, [(0.0, resolve, 6, 68, 0), (4.4, closing, 12, 62, -12), (8.6, parley, 13, 66, 0), (12.4, wire, 10, 59, 0)])
cue(1168, 1204, 'table', 'aGdbGDeDDGDe', 53, [(0.6, sea, 13, 62, 0), (5.25, closing, 12, 61, -12), (8.45, resolve, 15, 62, 0)])
cue(1204, 1251, 'close', 'udBGdVdBGDGbeD', 52, [(0.2, boat, 12, 69, 0), (5.7, parley, 13, 63, 0), (10, boat_call + boat_reply, 14, 63, 12)])
cue(1251, 1268, 'close', 'DbuDD', 48, [(0.4, resolve, 13, 63, 0), (3.4, [(66, 1), (64, 1), (62, 2)], 15, 58, 0)])
for track, key, offset, velocity in [(12, 50, 0, 53), (13, 62, .12, 49), (5, 69, .21, 51), (10, 66, .31, 47)]:
    add_note(track, key, 1264.3 + offset, 2.6, velocity)

events = []
for (track, key), positions in notes.items():
    ordered = sorted(positions)
    for i, (begin, end, velocity) in enumerate(ordered):
        if i + 1 < len(ordered):
            end = min(end, ordered[i + 1][0] - .001)
        if end > begin:
            events.extend([
                dict(time=round(begin, 5), track=track, key=key, velocity=velocity),
                dict(time=round(end, 5), track=track, key=key, velocity=0),
            ])
events.sort(key=lambda event: (event['time'], event['velocity']))
performance = HERE / 'score6_notes.json'
raw = HERE / 'score6_raw.wav'
master = HERE / 'score6.flac'
deliver = HERE / 'score6.m4a'
performance.write_text(json.dumps(dict(duration=DURATION, instruments=historical['instruments'], events=events)))
subprocess.run([str(SYNTH), str(performance), str(raw)], check=True)
subprocess.run([
    'ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', str(raw),
    '-af', f'loudnorm=I=-18:TP=-1.8:LRA=12,aresample={RATE},afade=t=in:d=0.32,afade=t=out:st=1266.3:d=1.7,apad=whole_len={DURATION * RATE},atrim=end_sample={DURATION * RATE}',
    '-sample_fmt', 's16', '-ar', str(RATE), '-map_metadata', '-1', '-c:a', 'flac', str(master),
], check=True)
subprocess.run([
    'ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', str(master), '-c:a', 'aac',
    '-b:a', '256k', '-movflags', '+faststart', str(deliver),
], check=True)
raw.unlink()
print(f'{DURATION}s stereo score, {len(events) // 2} instrumental notes')
