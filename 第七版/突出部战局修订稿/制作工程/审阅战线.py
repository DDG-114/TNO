"""核对放映帧、城镇归属与陆路连通性，并从放映画面提取关键帧。"""
from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import 生成视频 as cut
import battle_screen as screen
import don_front as don
import eastmap as geo
import west_front as west

HERE = Path(__file__).resolve().parent
QUERIES = {cue.key: (i,cue) for i,cue in enumerate(cut.CUES)}
SERIES = {
    'west': (
        '勒热夫—维亚济马', '德军向西撤回，突出部始终留有出口',
        (('1976.09.19',0,'德军仍守勒热夫'), ('1976.10.07',0,'勒热夫易手'),
         ('1976.10.24',0,'突出部伸向东面，西口仍通'), ('1976.11.03',0,'德军撤出前沿'),
         ('1976.12.04',0,'维亚济马易手')), 2, '原有两翼推进幅度较小'),
    'don': (
        '中顿河 · 弗罗洛沃', '德军一部南撤，城内余部被围',
        (('1977.01.22',1,'德军突出部仍通向南方'), ('1977.02.03',0,'苏军从两侧逼近'),
         ('1977.02.16',0,'两翼会合，南口关闭'), ('1977.02.23',1,'围内德占区收缩'),
         ('1977.02.27',0,'守军投降')), 2, '弗罗洛沃仍连着南方德占区'),
    'volhynia': (
        '沃伦与东加利西亚', '利沃夫先易手，西部德军随后撤出',
        (('1977.06.20',0,'利沃夫易手，沃伦北部仍有德军'),
         ('1977.06.29',0,'外围阵地陆续撤空'), ('1977.07.03',0,'德军撤出当地最后阵地')),
        None, ''),
}
FILENAMES = {'west':'勒热夫撤退_关键帧.png','don':'中顿河合围_关键帧.png',
             'volhynia':'沃伦撤军_关键帧.png'}


def source_at(playback):
    i = bisect_right(cut.STARTS,playback)-1
    return cut.source_frame(i,playback)


def components(frame):
    atlas = cut.film.atlas()
    german = np.isin(screen.ownership(frame),geo.GERMAN_IDS) & (atlas.land>115)
    return cv2.connectedComponentsWithStats(german.astype('uint8'), connectivity=8)[1:3]


def sample(array,lonlat):
    x,y = map(round,cut.film.atlas().project(*lonlat))
    return array[y,x]


def assert_campaign():
    book = (HERE.parent/'战役剧本.md').read_text()
    for i,c in enumerate(cut.CUES):
        assert source_at(c.start) == c.original
        beat = bisect_right(screen.BEAT_STARTS,c.original)-1
        assert cut.film.date_at(beat,c.original).strftime('%Y.%m.%d') == c.date
        assert (f'| {cut.timecode(c.start)} | {c.date} | {c.text} |' in book), c.key
        cut.panel(i)
    assert cut.TOTAL == 900 * 60
    for day,point in (('1976.10.07', (34.327,56.263)),('1976.12.04',west.WITHDRAWAL_CITY)):
        _, cue = QUERIES[day,0]
        assert sample(screen.ownership(source_at(cue.start-1)),point) in geo.GERMAN_IDS
        assert sample(screen.ownership(source_at(cue.start)),point) in geo.WAR_IDS
    for frame in range(west.FRAMES[0],west.FRAMES[-1],131):
        labels,_ = components(frame)
        assert sample(labels,west.WITHDRAWAL_CITY) == sample(labels,west.REAR_CITY) != 0
    smolensk = geo.CITIES['smolensk'][1:3]
    minsk = geo.CITIES['minsk'][1:3]
    fall = QUERIES['1977.02.03',0][1].start
    enclosed_area = []
    for tick in (fall-4*cut.FPS, fall-2*cut.FPS, fall-1, fall):
        labels, stats = components(source_at(tick))
        city, rear = sample(labels,smolensk), sample(labels,minsk)
        assert rear != 0
        if tick == fall-4*cut.FPS:
            assert city == rear
        elif tick < fall:
            assert city != 0 and city != rear
            enclosed_area.append(stats[city,cv2.CC_STAT_AREA])
        else:
            assert city == 0
    assert enclosed_area[0] > enclosed_area[1]
    for key, city, before, after in (
        (('1977.01.22',0),'kharkiv',geo.UKR,geo.MIL),
        (('1977.01.22',0),'voronezh',geo.MOS,geo.MIL),
        (('1977.03.28',0),'kyiv',geo.UKR,geo.MIL),
        (('1977.07.21',0),'vilnius',geo.OST,geo.MIL),
        (('1977.08.12',1),'kaunas',geo.OST,geo.MIL),
        (('1977.08.26',2),'palanga',geo.REICH,geo.MIL),
        (('1977.10.02',1),'palanga',geo.MIL,geo.REICH),
    ):
        start = QUERIES[key][1].start
        point = geo.CITIES[city][1:3]
        assert sample(screen.ownership(source_at(start-1)),point) == before, key
        assert sample(screen.ownership(source_at(start)),point) == after, key
    for day,rep,connected in [('1976.10.24',0,True),('1976.11.03',0,False)]:
        _,cue = QUERIES[day,rep]
        assert (sample(screen.ownership(cue.original),west.TIP_SAMPLE) in geo.GERMAN_IDS) == connected
    last_area = None
    close = QUERIES['1977.02.16',0][1].start
    clear = QUERIES['1977.02.27',0][1].start
    for tick in sorted({close-1,close,clear-1,clear,*range(close,clear,61)}):
        labels, stats = components(source_at(tick))
        town, rear = sample(labels,don.FROLOVO), sample(labels,don.REAR)
        if tick < close:
            assert town == rear != 0
        elif tick < clear:
            assert town != 0 and town != rear
            area = int(stats[town,cv2.CC_STAT_AREA])
            assert last_area is None or area <= last_area
            last_area = area
        else:
            assert not town and rear
    # 新图层须只在作战双方原有陆地范围内生效。
    atlas = cut.film.atlas()
    lublin = QUERIES['1977.07.08',0][1].start
    district = atlas._battle_domains()['lublin']
    assert not np.any(screen.ownership(source_at(lublin-1))[district] == geo.POL)
    assert np.all(screen.ownership(source_at(lublin))[district] == geo.POL)
    handover = QUERIES['1977.10.04',2][1].start
    russian_land = atlas.domains['rus'] & ~atlas.domains['blr'] & (atlas.land>115)
    pre, post = (screen.ownership(source_at(tick))[russian_land]
                 for tick in (handover-1,handover))
    assert not np.any((pre == geo.ANNEX) & (post == geo.CLIENT))
    kyiv_fall = QUERIES['1977.03.28',0][1].start
    kyiv_before = screen.ownership(source_at(kyiv_fall-1))
    kyiv_after = screen.ownership(source_at(kyiv_fall))
    assert sample(kyiv_before,(30.35,50.45)) == geo.UKR
    assert sample(kyiv_before,(30.72,50.45)) == geo.MIL
    assert sample(kyiv_after,(30.35,50.45)) == geo.MIL
    for key in (('1977.07.19',0),('1977.07.21',0),('1977.09.05',0)):
        tick = QUERIES[key][1].start
        labels,_ = components(source_at(tick))
        assert sample(labels,minsk) == sample(labels,(24.5,53.7)) != 0
    before_vilnius = QUERIES['1977.07.21',0][1].start-1
    assert sample(screen.ownership(source_at(before_vilnius)),(25.56,54.33)) == geo.OST
    stop = QUERIES['1977.09.05',0][1].start
    first_transfer = QUERIES['1977.09.23',0][1].start
    frozen = screen.ownership(source_at(stop))
    for tick in (stop-1,QUERIES['1977.09.18',0][1].start,first_transfer-1):
        assert np.array_equal(screen.ownership(source_at(tick)),frozen)
    ukraine = (atlas.domains['ukr'] & (atlas.land>115) & (atlas.lon>22) &
               (atlas.lon<28) & (atlas.lat>49) & (atlas.lat<52))
    days = ('1977.06.20','1977.06.29','1977.07.03')
    surviving = [np.isin(screen.ownership(QUERIES[day,0][1].original)[ukraine],geo.GERMAN_IDS).sum()
                 for day in days]
    assert surviving[0] > surviving[1] > surviving[2] == 0
    for name in SERIES:
        for day,report,_ in SERIES[name][2]:
            frame = QUERIES[day,report][1].original
            beat = bisect_right(screen.BEAT_STARTS,frame)-1
            original = cut.film.screen_control(beat,frame)
            edited = screen.ownership(frame)
            changed = edited != original
            assert not np.any(changed & (atlas.land<=115))
            valid = tuple(geo.WAR_IDS) + geo.GERMAN_IDS
            assert np.isin(original[changed], valid).all() and np.isin(edited[changed], valid).all()
    print(f'{len(cut.CUES)} 条战报时间与剧本一致。城市交接、撤退、合围和投降通过放映帧检查。')


def sheet(sector):
    title, subtitle, events, old_index, before_note = SERIES[sector]
    W,H = cut.film.VIEW_SIZE
    margin,gap = 28,18
    total = len(events) + int(old_index is not None)
    canvas = Image.new('RGB',(2*margin+3*W+2*gap,112+395*((total+2)//3)),(10,21,25))
    draw = ImageDraw.Draw(canvas)
    face = lambda size: cut.film.font(cut.film.SANS,size)
    draw.text((margin,22),title,font=face(32),fill=(215,235,221),anchor='lt')
    draw.text((margin,70),subtitle,font=face(19),fill=(151,182,177),anchor='lt')
    for n in range(total):
        old = n == len(events)
        day,report,caption = events[old_index if old else n]
        i,c = QUERIES[day,report]
        tick = c.start
        if (day,report) == ('1977.02.03',0) and sector == 'don':
            tick += 4*cut.FPS  # 同条电讯先展示斯摩棱斯克，随后切回中顿河。
        if old:
            view = screen.local_key(sector,c.original,original=True)
        else:
            scene = cut.composition(i,tick)
            x,y = cut.film.VIEW_XY
            view = scene.crop((x,y,x+W,y+H))
            assert view.tobytes() == screen.inset(sector,source_at(tick)).tobytes()
        x = margin + n%3*(W+gap)
        y = 113 + n//3*395
        draw.text((x,y), '旧版同日底图' if old else cut.timecode(tick),font=face(19),
                  anchor='lt',fill=(205,178,145) if old else (150,217,202))
        draw.text((x+W,y),day.replace('.',' / '),anchor='rt',font=face(17),fill=(177,192,181))
        canvas.paste(view,(x,y+33))
        draw.rectangle((x,y+33,x+W-1,y+33+H-1),outline=(69,94,93),width=1)
        draw.text((x,y+H+47),before_note if old else caption,anchor='lt',font=face(20),
                  fill=(205,178,145) if old else (216,224,212))
    output = HERE.parent/FILENAMES[sector]
    canvas.save(output)
    print(output)


if __name__ == '__main__':
    assert_campaign()
    for name in SERIES:
        sheet(name)
