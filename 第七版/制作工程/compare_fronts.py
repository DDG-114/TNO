"""Compare the actual fixed-view compositor on the same three story dates."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE
ROWS = (
    ('1977.01.22', '沃罗涅日与顿河中游', '对照哈尔科夫以东的德控地带，以及沃罗涅日当天的归属。', (40.9, 51.35), 610),
    ('1977.03.28', '普斯科夫以南', '沿普斯科夫至斯摩棱斯克一带对照南北两段的接合处。', (32.4, 56.5), 550),
    ('1977.06.20', '利沃夫与乌克兰中部', '对照利沃夫以东两侧的控制色，尤其是基辅至文尼察之间。', (29.4, 49.85), 660),
)
PANEL = (760, 300)


def sample(project, out):
    sys.path.insert(0, str(project))
    import film6 as f
    for i, (day, _, _, position, width) in enumerate(ROWS):
        # Keep the town references legible in both comparison crops.
        from eastmap import CITIES, FOCUS
        FOCUS[day] = (
            ('kharkiv', 'voronezh', 'saratov'), ('pskov', 'smolensk'),
            ('lviv','kyiv','vinnytsia'),
        )[i]
        FOCUS[day] = tuple(city for city in FOCUS[day] if city in CITIES)
        b = next(j for j, beat in enumerate(f.BEATS) if beat.date == day)
        tick = f.BEATS[b].start
        plate = f.theater(b, tick, f.motion_at(tick))
        x, y = f.atlas().project(*position)
        height = round(width * PANEL[1] / PANEL[0])
        box = (round(x-width/2), round(y-height/2), round(x-width/2)+width, round(y-height/2)+height)
        img = plate.crop(box).resize(PANEL, Image.Resampling.LANCZOS)
        img.save(out / f'{i}.png')


def compare(path):
    margin, gap = 34, 15
    width = 2 * (margin + PANEL[0]) + gap
    img = Image.new('RGB', (width, 1320), '#0b191d')
    d = ImageDraw.Draw(img)
    sans = '/System/Library/Fonts/Hiragino Sans GB.ttc'
    mono = '/System/Library/Fonts/Menlo.ttc'
    ink, subdued, aqua = '#dae9e5', '#a4bebc', '#8be3d4'
    def title(x, y, body, size, color=ink, face=sans):
        d.text((x,y),body,font=ImageFont.truetype(face,size), fill=color,anchor='lt')
    title(margin, 26, '伏尔加回声  /  同日战线对照', 36)
    title(margin, 80, '上一稿', 23, subdued)
    title(margin+PANEL[0]+gap, 80, '修订稿', 23, aqua)
    with TemporaryDirectory(prefix='volga-compare-') as temporary:
        locations = []
        for version in ((HERE / '../../第六版/制作工程/full-front-revision').resolve(), HERE):
            folder = Path(temporary)/version.name
            folder.mkdir()
            subprocess.run([sys.executable, __file__, '--sample', str(version), str(folder)], check=True)
            locations.append(folder)
        for i, (day, name, line, _, _) in enumerate(ROWS):
            y = 122 + i * 395
            d.line((margin,y,width-margin,y),fill='#38525a',width=1)
            title(margin,y+15,day,22,aqua,mono)
            title(margin+173,y+13,name,24)
            for j, folder in enumerate(locations):
                x = margin + j*(PANEL[0]+gap)
                with Image.open(folder/f'{i}.png') as src:
                    img.paste(src,(x,y+52))
            title(margin,y+365,line,20,subdued)
    img.save(path,quality=93,subsampling=0)


if __name__ == '__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--sample':
        sample(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        compare(Path(sys.argv[1]) if len(sys.argv)>1 else OUT/'相邻战线_同日对照.jpg')
