"""Export six identically framed Kuban plates from the movie's actual ownership track."""
import sys
from bisect import bisect_right
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import eastmap as e
import film6 as film


PANELS = (
    ('1977.06.27',1,'塞瓦斯托波尔复航','库班沿岸仍由德军控制'),
    ('1977.07.13',1,'新罗西斯克近郊登陆','苏军占有一小片海岸，港市仍由德军控制'),
    ('1977.07.19',1,'港市易手','新罗西斯克与内陆苏军之间仍有德控区'),
    ('1977.08.02',1,'海岸与内陆分别推进','罗斯托夫易手，图阿普谢城区仍由德军控制'),
    ('1977.08.12',2,'库班会合','克拉斯诺达尔易手，港区与苏军内陆控制区接通'),
    ('1977.08.30',0,'山麓各段停步','索契已易手，苏方军管沿岸及北麓约定地区'),
)
REFERENCE = (
    ('rostov',-6,-7,'rb'), ('elista',-4,8,'lt'), ('krasnodar',4,-7,'lb'),
    ('novorossiysk',-4,6,'rt'), ('tuapse',4,7,'lt'), ('sochi',5,7,'lt'),
    ('stavropol',5,-6,'lb'),
)
FONT = '/System/Library/Fonts/Hiragino Sans GB.ttc'
MONO = '/System/Library/Fonts/Menlo.ttc'


def draw_board(target):
    atlas = film.atlas()
    track = [b.start for b in film.BEATS]
    # The same projection, bound and scale across the six panels.
    left, top, right, bottom = 846, 630, 1134, 826
    factor = 2
    width, height = (right-left)*factor, (bottom-top)*factor
    margin, gap = 31, 22
    row_height = height+94
    board = Image.new('RGB', (2*width+2*margin+gap, 133+3*row_height), '#0a181c')
    draw = ImageDraw.Draw(board)
    def text(at, body, size, color, face=FONT):
        draw.text(at,body,font=ImageFont.truetype(face,size),fill=color,anchor='lt')
    text((margin,23),'黑海登陆与库班会合',34,'#d8ece6')
    text((margin,76),'《伏尔加回声》  /  1977 年夏  /  同一视角下的六封战报',19,'#a0c7c0')
    for i,(day,report,title,caption) in enumerate(PANELS):
        frame = film.REPORT_TIMES[day][report]
        index = bisect_right(track,frame)-1
        owner = film.screen_control(index,frame)
        tile = atlas._paint(owner,day).crop((left,top,right,bottom))
        tile = tile.resize((width,height),Image.Resampling.LANCZOS)
        td = ImageDraw.Draw(tile)
        def pos(lon,lat):
            x,y=atlas.project(lon,lat)
            return round((x-left)*factor),round((y-top)*factor)
        for city,dx,dy,align in REFERENCE:
            label,lon,lat,*_ = e.CITIES[city]
            x,y=pos(lon,lat)
            td.ellipse((x-2,y-2,x+2,y+2),fill='#e3e1c9',outline='#192929')
            td.text((x+dx,y+dy),label,font=ImageFont.truetype(FONT,17),anchor=align,
                    fill='#e3e6ce',stroke_width=1,stroke_fill='#142226')
        if day=='1977.07.13':
            x,y=pos(37.46,44.82)
            td.ellipse((x-9,y-9,x+9,y+9),outline='#9eeddb',width=2)
            td.line((x-7,y-7,x-21,y-25,x-41,y-25),fill='#9eeddb',width=2)
            td.text((x-42,y-24),'登陆区',fill='#b7f4e3',anchor='rm',
                    font=ImageFont.truetype(FONT,17),stroke_width=1,stroke_fill='#142226')
        x = margin+(i%2)*(width+gap)
        y = 111+(i//2)*row_height
        draw.line((x,y,x+width,y),fill='#385257',width=1)
        text((x,y+15),day,18,'#8cd7cb',MONO)
        text((x+142,y+12),title,23,'#e0eee6')
        board.paste(tile,(x,y+47))
        text((x,y+height+56),caption,16,'#afc9c1')
    board.save(target,quality=94,subsampling=0)


if __name__=='__main__':
    draw_board(Path(sys.argv[1]))
