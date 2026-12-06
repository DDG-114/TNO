"""Fixed eastern Europe / Black Sea plate for the Volga Echo alternate-history film."""

from __future__ import annotations

from bisect import bisect_right
from functools import cached_property, lru_cache
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer

from local_timing import editorial_delay
from campaign_front import CENTRAL_FACE, CampaignFront, profile, MOSCOW_LIMITS, DNIEPER_LIMITS, frontier_order, joined_area
from lower_volga import VOLGA_CITY_OUTCOMES, VOLGA_DATES, connected_arrivals, volga_stages
from peripheral_north import NORTH_CITIES, NORTHERN_DATES, northern_stages
from peripheral_south import BLACK_SEA_LINK, SOUTHERN_CITY_OUTCOMES, SOUTHERN_DATES, connected_link_arrival, linkup_seam, southern_stages

HERE = Path(__file__).resolve().parent
GEODATA = HERE / 'cartography-data'
CRS = Transformer.from_crs(
    'EPSG:4326', '+proj=lcc +lat_1=43 +lat_2=61 +lat_0=51.6 +lon_0=31.2 +datum=WGS84',
    always_xy=True,
)
CJK = '/System/Library/Fonts/Hiragino Sans GB.ttc'
LATIN = '/System/Library/Fonts/Menlo.ttc'
RIVER_INK = (52, 119, 163)
RIVER_OPACITY = .66
COAST_INK = (44, 70, 80)

FREE, REICH, OST, MOS, UKR, GOT, ROM, HUN, FIN, POL0, TUR, CAU, BUL, SLO, ITA, SWE, MIL, UKA, POL, TEMP, ANNEX, UKSSR, CLIENT, BATUM, PROPOSED, KAZ, KAZSSR, DNK, NOR, NLD, CHE, FRA, BURG, CRO, SRB, ARM, GRC = range(37)
LATVIAN_ADMIN, LITHUANIAN_ADMIN, IRN = 37, 38, 39
BELARUS_HANDOVER = '1977.10.04'
BELARUS_FINAL_HANDOVER = '1977.10.06'
CAUCASUS_HANDOVER = '1977.10.04'
CAUCASUS_VIEW_PAD = 80
ROMANIAN_HANDOVER = '1977.11.15'
BATUMI_HANDOVER = '1978.10.01'
BATUMI_PORT_DISTRICT = (
    (41.48, 41.635), (41.54, 41.71), (41.61, 41.743), (41.71, 41.726),
    (41.76, 41.65), (41.73, 41.565), (41.59, 41.54), (41.49, 41.57),
)
PALETTE = np.asarray([
    (143, 58, 59), (43, 48, 54), (53, 61, 66), (56, 63, 67), (61, 65, 67),
    (62, 62, 70), (103, 88, 64), (78, 71, 87), (62, 90, 89), (50, 56, 63),
    (77, 91, 87), (67, 60, 67), (73, 79, 77), (77, 72, 83), (67, 79, 74),
    (64, 80, 77), (148, 67, 63), (136, 83, 74), (139, 135, 89), (169, 96, 72),
    (158, 62, 65), (151, 80, 74), (123, 104, 103), (156, 65, 67), (76, 61, 68),
    (108, 80, 85), (150, 82, 72), (92,66,79), (75,80,77), (83,86,73),
    (83,73,88), (65,77,95), (45,55,69), (84,78,74), (69,81,88), (100,76,90), (66,81,91),
    (134, 103, 98), (126, 112, 99), (87, 83, 65),
], dtype='int16')
WARM = {FREE, MIL, UKA, POL, TEMP, ANNEX, UKSSR, CLIENT, BATUM, KAZSSR, LATVIAN_ADMIN, LITHUANIAN_ADMIN}
WAR_IDS = {FREE, MIL, UKA, POL, TEMP, KAZSSR}
GERMAN_IDS = (REICH,OST,MOS,UKR,GOT,POL0,CAU)
PROLOGUE_START = '1975.02.18'
KAZAKH_ACCESSION = '1975.05.01'
COUNTRY = {'DEU': REICH, 'EST': OST, 'LVA': OST, 'LTU': OST, 'BLR': OST,
           'RUS': FREE, 'POL': POL0, 'MDA': ROM, 'ROU': ROM, 'HUN': HUN, 'FIN': FIN,
           'IRN': IRN, 'TUR': TUR, 'GEO': CAU, 'ARM': ARM, 'AZE': CAU, 'BGR': BUL,
           'SVK': SLO, 'ITA': ITA, 'SWE': SWE, 'NOR': NOR, 'UKR': UKR, 'KAZ': KAZ,
           'AUT': REICH, 'CZE': REICH, 'SVN': REICH, 'DNK': DNK, 'NLD': NLD,
           'CHE': CHE, 'FRA': FRA, 'BEL': BURG, 'LUX': REICH, 'HRV': CRO,
           'SRB': SRB, 'BIH': CRO, 'MNE': ITA, 'ALB': ITA, 'GRC': GRC}

# Original jurisdiction outlines. Land and water are clipped to natural geography independently.
OST_EAST = [(29.46,59.68),(29.54,59.35),(29.20,59.13),(29.49,58.91),
    (29.95,58.65),(30.05,58.29),(30.26,57.95),(30.55,57.61),(30.39,57.25),
    (30.70,56.91),(30.54,56.50),(30.94,56.12),(30.71,55.74),(30.88,55.39),
    (30.96,54.96),(30.83,54.53),(31.18,54.21),(31.13,53.91),(30.81,53.53),
    (30.58,53.11),(30.36,52.67),(30.29,52.31),(30.17,51.90),(30.46,51.50)]
FIN_EAST = [(27.9,60.50),(28.6,60.38),(29.34,60.34),(29.94,60.39),(30.26,60.55),
    (30.88,60.63),(31.37,60.84),(31.82,60.82),(32.18,60.86),(32.77,60.99),
    (33.38,61.04),(34.07,61.25),(34.50,61.40),(34.71,61.74),(35.22,62.11),
    (35.91,62.48),(36.10,62.77),(35.96,63.05),(35.69,63.43),(35.91,63.84),
    (36.23,64.21),(36.1,65.0),(35.8,68.5)]
MOS_SOUTH = [(30.46,51.50),(31.07,51.65),(31.75,51.92),(32.48,52.16),(33.14,52.24),
    (34.00,52.00),(34.50,51.64),(35.11,51.55),(35.84,51.26),(36.58,51.06),
    (37.21,50.68),(38.37,50.38),(39.37,49.95),(40.8,49.95),(44,49.8),(47,50.0)]
MOS_EAST = [(47.0,50.0),(46.1,51.2),(45.15,52.05),(45.0,53.4),(44.0,54.05),
    (43.0,54.9),(42.0,56.0),(41.35,57.4),(40.0,58.9),(39.1,60.2),(38.7,62.3),
    (38.3,64.0),(37.4,66.3)]
CRIMEA = [(31.6,44.0),(32.3,45.8),(32.4,46.08),(33.43,46.19),(33.65,46.16),
    (33.72,46.18),(33.90,46.14),(34.21,46.13),(35,45.95),(35.7,45.65),(36.59,45.52),(36.53,45.29),
    (36.35,44.06),(34.8,43.85),(32,43.9)]
GOT_MAIN = [(31.44,46.5),(31.72,46.75),(32.3,46.92),(33.04,47.45),(34.22,47.48),
    (35.36,47.38),(36.28,47.1),(37.08,46.5),(37.7,45.85),(35.8,45.9),(33.0,45.8)]
RO_TRANS = [(28.2,47.71),(28.05,48.1),(28.71,48.22),(29.07,48.43),(29.68,48.36),
    (30.15,48.16),(30.37,47.82),(30.61,47.33),(30.77,46.94),(30.94,46.44),
    (30.94,45.68),(27.84,45.10),(27.2,46.7)]
RO_N_BUK = [(25.96,48.48),(26.5,48.52),(27.12,48.4),(27.92,48.35),(28.4,48.48),
    (28.46,47.46),(25.35,47.53),(25.14,48.10),(25.37,48.29)]
HU_CARPATHIA = [(21.13,48.54),(22.55,49.17),(22.94,49.07),(23.45,48.98),
    (23.85,48.75),(24.42,48.52),(24.67,48.25),(24.33,47.58),(22.5,47.25),(21.2,47.76)]
EAST_BELARUS = [(29.26,55.38),(29.66,55.68),(30.2,55.79),(30.74,55.67),(31.16,55.31),
    (31.29,54.81),(31.22,54.5),(31.16,54.26),(30.89,54.15),(30.45,54.14),(29.88,54.37),
    (29.64,54.76),(29.4,55.13)]
SMOLENSK = [(31.08,55.21),(31.92,55.47),(32.70,55.40),(33.17,55.24),(33.39,54.82),
    (33.27,54.46),(32.75,54.26),(32.35,54.25),(31.78,54.35),(31.35,54.57),(31.10,54.74)]

CITIES = {
    'germania': ('日耳曼尼亚',13.405,52.52,0,'R'),
    'moscow': ('莫斯科',37.6173,55.7558,0,'R'),
    'vladimir': ('弗拉基米尔',40.402,56.129,2,'R'),
    'kalinin': ('加里宁',35.910,56.860,1,'T'),
    'zubtsov': ('祖布佐夫',34.58935,56.17534,2,'L'),
    'rzhev': ('勒热夫',34.327,56.263,3,'T'),
    'vyazma': ('维亚济马',34.297,55.214,3,'B'),
    'smolensk': ('斯摩棱斯克',32.0453,54.7826,1,'L'),
    'toropets': ('托罗佩茨',31.63,56.499,3,'T'),
    'tikhvin': ('季赫温',33.533,59.645,3,'B'),
    'pskov': ('普斯科夫',28.334,57.819,3,'L'),
    'narva': ('纳尔瓦',28.168,59.397,3,'T'),
    'tartu': ('塔尔图',26.724,58.377,3,'B'),
    'leningrad': ('列宁格勒',30.335,59.934,1,'R'),
    'rezekne': ('雷泽克内',27.339,56.510,4,'R'),
    'valmiera': ('瓦尔米耶拉',25.427,57.539,4,'R'),
    'daugavpils': ('陶格夫匹尔斯',26.526,55.872,4,'B'),
    'vilnius': ('维尔纽斯',25.280,54.687,3,'R'),
    'kaunas': ('考纳斯',23.903,54.897,4,'B'),
    'liepaja': ('利耶帕亚',21.011,56.510,4,'L'),
    'ventspils': ('文茨皮尔斯',21.566,57.394,4,'L'),
    'palanga': ('帕兰加',21.069,55.918,4,'L'),
    'klaipeda': ('克莱佩达',21.140,55.710,4,'L'),
    'saaremaa': ('萨雷马岛',22.42,58.34,4,'L'),
    'hiiumaa': ('希乌马岛',22.62,58.89,4,'L'),
    'siedlce': ('谢德尔采',22.27,52.17,4,'T'),
    'olkusz': ('奥尔库什',19.56,50.28,4,'T'),
    'lowicz': ('沃维奇',19.95,52.11,4,'L'),
    'brest': ('布列斯特',23.685,52.098,4,'R'),
    'grodno': ('格罗德诺',23.829,53.678,4,'R'),
    'lodz': ('利茨曼施塔特',19.456,51.760,4,'B'),
    'poznan': ('波兹南',16.925,52.407,3,'L'),
    'gdynia': ('格丁尼亚',18.528,54.519,4,'T'),
    'gdansk': ('但泽',18.646,54.350,4,'B'),
    'gorky': ('高尔基',44.00,56.327,2,'R'),
    'tula': ('图拉',37.617,54.193,3,'L'),
    'oryol': ('奥廖尔',36.062,52.968,3,'L'),
    'kursk': ('库尔斯克',36.192,51.731,3,'L'),
    'belgorod': ('别尔哥罗德',36.575,50.594,4,'T'),
    'voronezh': ('沃罗涅日',39.200,51.660,3,'B'),
    'tambov': ('坦波夫',41.442,52.721,4,'T'),
    'balashov': ('巴拉绍夫',43.168,51.550,4,'T'),
    'kamyshin': ('卡梅申',45.405,50.083,3,'R'),
    'saratov': ('萨拉托夫',46.0342,51.5336,2,'R'),
    'paulusburg': ('保卢斯堡',44.5133,48.708,2,'R'),
    'astrakhan': ('阿斯特拉罕',48.04,46.35,2,'L'),
    'elista': ('埃利斯塔',44.257,46.309,4,'B'),
    'rostov': ('罗斯托夫',39.714,47.235,3,'L'),
    'novorossiysk': ('新罗西斯克',37.768,44.723,3,'L'),
    'stavropol': ('斯塔夫罗波尔',41.974,45.045,4,'T'),
    'krasnodar': ('克拉斯诺达尔',38.975,45.035,4,'T'),
    'tuapse': ('图阿普谢',39.08,44.10,4,'L'),
    'sochi': ('索契',39.72,43.585,4,'L'),
    'grozny': ('格罗兹尼',45.69,43.32,4,'R'),
    'vladikavkaz': ('奥尔忠尼启则',44.68,43.03,4,'B'),
    'tbilisi': ('第比利斯',44.80,41.71,4,'B'),
    'baku': ('巴库',49.87,40.40,4,'R'),
    'poti': ('波季',41.67,42.14,4,'L'),
    'yerevan': ('埃里温',44.52,40.18,4,'B'),
    'kobuleti': ('科布列季',41.776,41.821,4,'R'),
    'keda': ('凯达',41.941,41.601,4,'R'),
    'nakhchivan': ('纳希切万',45.4122,39.2089,4,'R'),
    'uralsk': ('乌拉尔斯克',51.372,51.227,4,'R'),
    'atyrau': ('古里耶夫',51.925,47.106,4,'R'),
    'vitebsk': ('维捷布斯克',30.2049,55.19,3,'L'),
    'orsha': ('奥尔沙',30.423,54.508,3,'B'),
    'bryansk': ('布良斯克',34.36,53.25,2,'R'),
    'minsk': ('明斯克',27.56,53.90,1,'L'),
    'riga': ('里加',24.105,56.950,1,'R'),
    'tallinn': ('塔林',24.754,59.437,1,'L'),
    'helsinki': ('赫尔辛基',24.938,60.17,2,'T'),
    'warsaw': ('华沙',21.0122,52.2297,0,'L'),
    'lublin': ('卢布林',22.566,51.246,3,'R'),
    'krakow': ('克拉科夫',19.939,50.0647,2,'B'),
    'katowice': ('卡托维兹',19.0238,50.265,3,'T'),
    'ratibor': ('拉蒂博尔',18.219,50.091,3,'L'),
    'oppeln': ('奥珀伦',17.923,50.675,3,'T'),
    'lviv': ('利沃夫',24.0297,49.8397,1,'B'),
    'uzhhorod': ('乌日霍罗德',22.288,48.6208,3,'L'),
    'chernivtsi': ('切尔诺夫策',25.9358,48.2921,3,'B'),
    'zhytomyr': ('日托米尔',28.6587,50.2547,4,'T'),
    'vinnytsia': ('文尼察',28.47,49.23,4,'B'),
    'kyiv': ('基辅',30.5234,50.4501,0,'L'),
    'kharkiv': ('哈尔科夫',36.2304,49.9935,1,'T'),
    'donetsk': ('顿涅茨克',37.8049,48.0159,2,'R'),
    'zaporizhzhia': ('扎波罗热',35.139,47.8388,3,'L'),
    'odessa': ('敖德萨',30.723,46.4825,1,'B'),
    'izmail': ('伊兹梅尔',28.839,45.3517,3,'B'),
    'simferopol': ('辛菲罗波尔',34.10,44.95,3,'R'),
    'sevastopol': ('塞瓦斯托波尔',33.522,44.6166,1,'L'),
    'varnal': ('瓦尔纳',27.9147,43.214,3,'L'),
    'bucharest': ('布加勒斯特',26.1025,44.4268,2,'L'),
    'budapest': ('布达佩斯',19.04,47.4979,2,'B'),
    'istanbul': ('伊斯坦布尔',28.978,41.01,1,'B'),
    'batumi': ('巴统',41.6367,41.645,1,'R'),
    'ankara': ('安卡拉',32.855,39.9334,2,'R'),
}

# 改名以影片的收复电讯为准。CITIES 中的地名仍供底稿匹配战线时间。
CITY_NAME_CHANGES = {
    'leningrad': ('1976.04.22', '圣彼得堡', '列宁格勒'),
    'simferopol': ('1977.06.07', '哥特堡', '辛菲罗波尔'),
    'sevastopol': ('1977.06.07', '狄奥多里克港', '塞瓦斯托波尔'),
    'paulusburg': ('1977.06.14', '保卢斯堡', '斯大林格勒'),
}


def display_city_name(city, day):
    if city in CITY_NAME_CHANGES:
        effective, occupied, restored = CITY_NAME_CHANGES[city]
        return restored if day >= effective else occupied
    return CITIES[city][0]


# Towns whose political/military map colour changes on the central dispatch.
POLISH_CITY_EVENTS = {
    '1977.07.08': ('lublin', POL), '1977.07.19': ('siedlce', POL),
    '1977.07.25': ('warsaw', POL), '1977.08.02': ('krakow', POL),
    '1977.08.12': ('olkusz', POL), '1977.08.16': ('lowicz', POL),
    '1977.08.21': ('katowice', TEMP), '1977.08.24': ('ratibor', TEMP),
}

MOSCOW_DATES = ('1975.06.02', '1975.07.14', *MOSCOW_LIMITS)
DNIEPER_DATES = tuple(DNIEPER_LIMITS)
OTHER_KEYS = (
    '1977.01.22','1977.02.27','1977.03.18','1977.03.28','1977.04.05','1977.04.24',
    '1977.05.02','1977.05.14','1977.05.21','1977.06.07','1977.06.20','1977.06.27',
    '1977.07.03','1977.07.08','1977.07.15','1977.07.19','1977.07.25','1977.08.02','1977.08.12',
    '1977.08.16','1977.08.21','1977.08.24','1977.08.29','1977.09.23','1977.09.28','1977.09.30','1977.10.02',
    BELARUS_HANDOVER, BELARUS_FINAL_HANDOVER, ROMANIAN_HANDOVER, BATUMI_HANDOVER,
)
CENTRAL_KEYS = sorted({*CENTRAL_FACE, *MOSCOW_DATES, *DNIEPER_DATES, *OTHER_KEYS, PROLOGUE_START, KAZAKH_ACCESSION})
PERIPHERAL_DATES = {'north': NORTHERN_DATES, 'south': SOUTHERN_DATES, 'volga': VOLGA_DATES}
KEYS = sorted({*CENTRAL_KEYS, *NORTHERN_DATES, *SOUTHERN_DATES, *VOLGA_DATES})
FOCUS = {
    '1975.07.14': ('vladimir',), '1975.07.19': ('vladimir','tikhvin','astrakhan'), '1975.08.02': ('vladimir',),
    '1975.08.23': ('moscow','kalinin'), '1975.09.10': ('kalinin',), '1975.10.03': ('kalinin',),
    '1975.10.14': ('moscow','leningrad','tikhvin'), '1975.10.24': ('moscow',), '1975.11.03': ('moscow',),
    '1975.11.07': ('moscow',), '1975.11.18': ('moscow',), '1975.11.26': ('moscow',),
    '1975.07.25': ('saratov','kamyshin'), '1976.03.15': ('saratov',),
    '1976.09.28': ('saratov',), '1977.02.16': ('kamyshin','paulusburg'),
    '1977.06.14': ('paulusburg',), '1977.07.13': ('paulusburg','donetsk','rostov'),
    '1975.09.01': ('astrakhan','atyrau'), '1975.12.03': ('astrakhan',),
    '1976.04.22': ('leningrad',), '1976.07.03': ('astrakhan','elista'),
    '1976.10.16': ('pskov',), '1977.05.30': ('elista','astrakhan'),
    '1977.08.04': ('liepaja','ventspils'), '1977.08.19': ('ventspils',),
    '1976.10.24': ('tula','oryol'), '1976.11.20': ('oryol','tambov'),
    '1976.12.22': ('kursk','belgorod'),
    '1975.12.08': ('zubtsov','rzhev'), '1975.12.22': ('zubtsov',),
    '1976.02.12': ('zubtsov','kalinin'), '1976.05.12': ('odessa',),
    '1976.05.25': ('zubtsov',), '1976.06.02': ('zubtsov',), '1976.06.10': ('zubtsov',),
    '1976.06.17': ('zubtsov',), '1976.06.26': ('zubtsov','kalinin'),
    '1976.08.08': ('zubtsov',), '1976.08.16': ('zubtsov',), '1976.08.25': ('zubtsov',),
    '1976.09.04': ('zubtsov',), '1976.09.19': ('rzhev',), '1976.10.07': ('rzhev','vyazma'),
    '1976.10.16': ('budapest',), '1976.11.03': ('vyazma',), '1976.12.04': ('vyazma','smolensk'),
    '1976.12.15': ('varnal',), '1977.01.10': ('kharkiv','kyiv'),
    '1977.01.22': ('kharkiv','voronezh'),
    '1977.02.03': ('smolensk','bryansk'), '1977.02.27': ('donetsk',), '1977.03.08': ('helsinki',),
    '1977.03.18': ('kyiv',), '1977.03.28': ('kyiv',), '1977.04.05': ('kyiv',),
    '1977.04.12': ('istanbul',), '1977.04.24': ('donetsk','zaporizhzhia'),
    '1977.05.02': ('zaporizhzhia','simferopol'), '1977.05.14': ('odessa',),
    '1977.05.21': ('simferopol','sevastopol'), '1977.06.07': ('sevastopol','simferopol','zhytomyr','vinnytsia'),
    '1977.06.20': ('lviv',), '1977.06.27': ('uzhhorod',), '1977.07.03': ('lviv',),
    '1977.07.08': ('lublin',), '1977.07.15': ('odessa','chernivtsi','izmail'),
    '1977.07.19': ('kyiv',), '1977.07.21': ('vilnius','kaunas'), '1977.07.25': ('warsaw',),
    '1977.08.02': ('krakow',), '1977.08.12': ('olkusz',),
    '1977.08.24': ('ratibor','oppeln'), '1977.08.26': ('ratibor','oppeln'),
    '1977.09.18': ('leningrad','bryansk'), '1977.09.23': ('ratibor','katowice'),
    '1977.09.28': ('leningrad','bryansk','smolensk','tallinn'), '1977.10.02': ('kyiv',),
    '1977.10.04': ('toropets','vitebsk','orsha','astrakhan','elista'), '1977.10.12': ('batumi',),
    '1977.10.16': ('bucharest','odessa'), '1977.11.01': ('odessa',),
    ROMANIAN_HANDOVER: ('odessa','chernivtsi','izmail'),
    '1978.02.15': ('batumi',), '1978.06.21': ('batumi',), BATUMI_HANDOVER: ('batumi',),
}

# Theatre-specific place names share a date with dispatches from other fronts.
for _stamp, _cities in NORTH_CITIES.items():
    FOCUS[_stamp] = tuple(dict.fromkeys((*_cities, *FOCUS.get(_stamp, ()))))
for _stamp, _cities in {
    '1977.07.19': ('siedlce',), '1977.08.16': ('lowicz',), '1977.08.21': ('katowice',),
    '1977.08.29': ('brest',),
    '1977.09.23': ('brest',), '1977.09.28': ('saaremaa','hiiumaa'),
    BELARUS_FINAL_HANDOVER: ('minsk','brest','grodno'),
    '1977.09.30': ('riga',), '1977.10.02': ('palanga','klaipeda'),
}.items():
    FOCUS[_stamp] = tuple(dict.fromkeys((*_cities, *FOCUS.get(_stamp, ()))))


SOUTH_FOCUS = {
    **SOUTHERN_CITY_OUTCOMES,
    '1977.06.27': ('sevastopol',),
    '1977.07.13': ('novorossiysk',),
    '1977.08.02': ('rostov','tuapse'),
    '1977.08.12': ('krasnodar','novorossiysk'),
    '1977.09.18': ('tbilisi','baku'),
    '1977.09.23': ('tbilisi','baku'),
    '1977.10.04': ('tbilisi','baku','poti','yerevan'),
}
for day, towns in SOUTH_FOCUS.items():
    FOCUS[day] = tuple(dict.fromkeys(FOCUS.get(day, ()) + towns))


def geometry_parts(node, target):
    if node['type'] == target:
        yield node['coordinates']
    elif node['type'] == 'Multi' + target:
        yield from node['coordinates']
    elif node['type'] == 'GeometryCollection':
        for part in node['geometries']:
            yield from geometry_parts(part, target)

@lru_cache(maxsize=6)
def features(path):
    return json.loads(Path(path).read_text())['features']

def edge(plane, land=None):
    line = cv2.compare(plane[:, 1:], plane[:, :-1], cv2.CMP_NE)
    row = cv2.compare(plane[1:, :], plane[:-1, :], cv2.CMP_NE)
    if land is not None:
        line &= land[:, :-1] & land[:, 1:]
        row &= land[:-1, :] & land[1:, :]
    mark = np.zeros_like(plane, dtype=np.uint8)
    mark[:, :-1] = line
    mark[:-1, :] = cv2.bitwise_or(mark[:-1, :], row)
    return mark

def contour_distance(field):
    """Approximate the signed distance to the zero contour in sample pixels."""
    dx = cv2.Sobel(field, cv2.CV_32F, 1, 0, ksize=3, scale=.125)
    dy = cv2.Sobel(field, cv2.CV_32F, 0, 1, ksize=3, scale=.125)
    return field / np.maximum(cv2.magnitude(dx, dy), .001)

def tint(image, color, mask, maximum):
    """Blend a small graphics layer in one OpenCV pass per channel."""
    if mask.dtype != np.uint8:
        mask = np.asarray(mask, np.uint8)
    mask = cv2.convertScaleAbs(mask, alpha=maximum / 255)
    if mask.max() == 0:
        return image
    weight = mask.astype('float32')[:, :, None] / 255
    return np.clip(image * (1 - weight) + np.asarray(color) * weight, 0, 255).astype('uint8')


@lru_cache(maxsize=1)
def romanian_geography():
    with np.load(HERE / 'romania-geography.npz') as data:
        return dict(data)


class EastMap:
    def __init__(self, width=1436, height=968):
        self.width = width
        self.height = height
        self.metres = max(2630 * 968 / height, 2630 * 1436 / width)
        self.yy, self.xx = np.indices((height, width), dtype='float32')
        self.lon, self.lat = (arr.astype('float32') for arr in CRS.transform(
            (self.xx - width / 2) * self.metres, (height / 2 - self.yy) * self.metres,
            direction='INVERSE',
        ))
        self.lat_warp = self.lat + .011*np.sin(self.lon*31.+self.lat*19.)
        self.lon_warp = self.lon + .012*np.sin(self.lat*63.) + .038*np.sin(self.lat*24.+self.lon*3.1)
        self.font = {n: ImageFont.truetype(CJK,n) for n in (13,14,15,16,18,21,22)}
        self.latin = ImageFont.truetype(LATIN, 12)
        self.land, self.shallow, self.rivers, self.shade, self.grid = self._physical()
        self.coastline = cv2.morphologyEx(self.land, cv2.MORPH_GRADIENT, np.ones((2,2), dtype='uint8'))
        self.territory, self.domains = self._jurisdictions()
        self._prepare_campaign()

    def project(self, lon, lat):
        x,y = CRS.transform(lon,lat)
        return x/self.metres+self.width/2, self.height/2-y/self.metres

    @cached_property
    def romanian_layers(self):
        """Register the regional survey to the same projection as this atlas."""
        survey = romanian_geography()
        left, top = map(int, survey['bounds'][:2])
        scale = self.metres / 2630
        x = (self.xx - self.width / 2) * scale + 718 - left
        y = (self.yy - self.height / 2) * scale + 484 - top
        return {
            key: cv2.remap(layer, x, y, cv2.INTER_NEAREST)
            for key, layer in survey.items() if key != 'bounds'
        }

    def apply_romanian_borders(self, owner, ukraine):
        border = self.romanian_layers
        romanian_core = border['romania'] != 0
        bulgaria = border['bulgaria'] != 0
        surveyed_ukraine = border['ukraine'] != 0
        transfer = border['handover'] != 0

        # Replace older occupation outlines before assigning the dated districts.
        owner[surveyed_ukraine & np.isin(owner, (ROM, HUN))] = UKR
        owner[romanian_core] = ROM
        owner[bulgaria] = BUL
        owner[(border['hungarian_romania'] | border['hungarian_ukraine']) != 0] = HUN
        owner[transfer] = ROM
        return (ukraine & ~(romanian_core | bulgaria)) | surveyed_ukraine | transfer

    @cached_property
    def caucasus_registration(self):
        """Project the released political outlines onto this map's pixel grid."""
        with np.load(HERE / 'south-caucasus-ownership.npz') as survey:
            left, top = map(int, survey['origin'])
            roles = survey['roles'].tolist()
            owner = survey['owner']
        scale = self.metres / 2630
        x = (self.xx - self.width / 2) * scale + 718 - left
        y = (self.yy - self.height / 2) * scale + 484 - top
        ids = cv2.remap(owner, x, y, cv2.INTER_NEAREST)
        lookup = np.zeros(len(roles), dtype='uint8')
        for name in ('TUR', 'CAU', 'ARM', 'IRN'):
            lookup[roles.index(name)] = globals()[name]
        return lookup[ids]

    def apply_caucasus_borders(self, territory):
        registered = self.caucasus_registration
        observed = registered != 0
        territory[observed] = registered[observed]
        port = self._shape(BATUMI_PORT_DISTRICT, .42)
        territory[port] = TUR
        return port

    def _path(self, coord):
        values = np.asarray(coord)
        if len(values)<2 or values[:,0].max()<3 or values[:,0].min()>60 or                 values[:,1].max()<36 or values[:,1].min()>67:
            return None
        pixels = np.column_stack(self.project(*values[:,:2].T))
        return np.rint(pixels*16).astype('int32') if np.isfinite(pixels).all() else None

    def _fill(self, dest, parts, value, clear=0, aa=False):
        for coords in parts:
            exterior = self._path(coords[0])
            if exterior is None:
                continue
            cv2.fillPoly(dest,[exterior],value,cv2.LINE_AA if aa else cv2.LINE_8,4)
            for inner in coords[1:]:
                hole = self._path(inner)
                if hole is not None:
                    cv2.fillPoly(dest,[hole],clear,cv2.LINE_AA if aa else cv2.LINE_8,4)

    def _shape(self, outline, blur=0):
        m = np.zeros_like(self.land)
        self._fill(m,[[outline]],255)
        if blur:
            m = cv2.GaussianBlur(m,(0,0),blur)
        return m >= 128

    def _physical(self):
        land = np.zeros((self.height,self.width), dtype='uint8')
        lakes = np.zeros_like(land)
        rivers = np.zeros_like(land)
        for layer, dest in (('land',land),('lakes',lakes)):
            for ft in features(GEODATA/f'{layer}10.json'):
                self._fill(dest,geometry_parts(ft['geometry'],'Polygon'),255,aa=True)
        land = cv2.bitwise_and(land,cv2.bitwise_not(lakes))
        for ft in features(GEODATA/'rivers10.json'):
            info = ft['properties']
            rank = info.get('scalerank',9) or 9
            if rank>6 or info.get('featurecla')=='Lake Centerline':
                continue
            for coords in geometry_parts(ft['geometry'],'LineString'):
                p = self._path(coords)
                if p is not None:
                    cv2.polylines(rivers,[p],False,205 if rank<=3 else 111,1,cv2.LINE_AA,4)
        rivers = cv2.bitwise_and(rivers,land)
        near = cv2.distanceTransform((land<96).astype('uint8'),cv2.DIST_L2,3)
        shallow = np.rint(12*np.exp(-near/20)).astype('uint8')
        with zipfile.ZipFile(GEODATA/'relief.zip') as archive:
            image = Image.open(archive.open('GRAY_50M_SR_W.tif')).convert('L')
            src = np.asarray(image)
        relief = cv2.remap(src,((self.lon+180)/360*src.shape[1]-.5).astype('f4'),
                           ((90-self.lat)/180*src.shape[0]-.5).astype('f4'),cv2.INTER_LINEAR)
        coarse = cv2.GaussianBlur(relief,(0,0),3.1)
        shade = ((relief.astype('f4')-187)*.22 + (relief.astype('f4')-coarse)*.58)
        grain = ((self.xx*13+self.yy*23)%19-9)*.15 + (self.yy%3==0)*-.7
        vignette = 4.8*((self.xx-self.width*.5)/(self.width*.53))**2 +                    4.8*((self.yy-self.height*.5)/(self.height*.56))**2
        shade = np.rint(np.clip(shade+grain-vignette,-23,26)).astype('int16')
        grid = np.zeros_like(land)
        for lon in range(10,56,5):
            coords = [[lon,z] for z in np.arange(37.8,66,.26)]
            cv2.polylines(grid,[self._path(coords)],False,110,1,cv2.LINE_AA,4)
        for lat in range(40,66,4):
            coords = [[z,lat] for z in np.arange(5,57,.30)]
            cv2.polylines(grid,[self._path(coords)],False,115,1,cv2.LINE_AA,4)
        return land, shallow, rivers, shade, grid

    def _jurisdictions(self):
        territory = np.full(self.land.shape, SWE, dtype='uint8')
        country = {}
        for feature in features(HERE/'ne_countries.geojson'):
            iso=feature['properties']['ADM0_A3']
            if iso not in COUNTRY:
                continue
            raw=np.zeros_like(territory)
            self._fill(raw,geometry_parts(feature['geometry'],'Polygon'),255)
            country[iso]=raw>0
            territory[country[iso]]=COUNTRY[iso]

        with np.load(HERE/'tno-prewar-ownership.npz') as file:
            survey=file['owner']
            registered=survey
            names=file['roles'].tolist()
            if (self.width,self.height)!=(1436,968):
                source=np.vstack((registered,file['south_extension']))
                ratio=self.metres/2630
                registered=cv2.remap(source,(self.xx-self.width/2)*ratio+718,
                                     (self.yy-self.height/2)*ratio+484,cv2.INTER_NEAREST)
        lookup = np.asarray([0]+[REICH if name=='REICH_WEST' else globals()[name]
                                for name in names[1:]],dtype='uint8')
        observed=registered>0
        registered_roles=lookup[registered]

        # The central published survey is authoritative close to its traced lines.
        # In the far west, modern free countries supply the less prominent context.
        outer = np.isin(territory,(CHE,FRA,BURG,NLD,DNK,NOR,ITA))
        mapped_west = registered==names.index('REICH_WEST')
        observed &= ~(outer & (registered_roles==REICH) & (self.lon<13.2) & ~mapped_west)
        observed &= ~(country['DNK'] & (registered_roles==REICH))
        observed &= ~(country['SWE'] & np.isin(registered_roles,(FIN,OST)))
        observed &= ~(country['BGR'] & (registered_roles==ROM))
        territory[observed]=registered_roles[observed]
        # East of the registered Don/Volga survey, Russian residual land is part of the
        # reunited Soviet map. The Caucasus label remains confined to its southwest footprint.
        unassigned_russia = (territory==CAU)&country['RUS']&(self.lon>=54.0)&(self.lat>=49.2)
        territory[unassigned_russia]=FREE

        # Story districts are separate from the 1962 political classification.
        # The reference area includes Galicia and identifies the Romanian and
        # Hungarian districts independently of wartime control or treaty dates.
        add=self._shape
        gotland = territory == GOT
        crimea = add(CRIMEA) & gotland
        # The Reichsgau straddles Kerch Strait. Its Kuban districts cannot
        # turn Ukrainian when the Crimean and north-coast districts change.
        strait = np.interp(self.lat, [44.70,45.11,45.25,45.34,45.43,45.57,46.05],
                          [36.52,36.51,36.54,36.61,36.69,36.75,36.80])
        kuban = gotland & (self.lon > strait) & (self.lat < 46.05)
        gotland &= ~kuban
        crimea &= ~kuban
        ukr = (country['UKR'] | gotland) & ~kuban
        if self.metres > 2630:
            # At reduced scales a single pixel may span both sides of a border.
            # Use the original survey at the actual seat of each administration.
            for city in ('uzhhorod','chernivtsi','odessa','izmail'):
                _,lon,lat,*_ = CITIES[city]
                mx,my = CRS.transform(lon,lat)
                source_x,source_y = round(718+mx/2630),round(484-my/2630)
                x,y = map(round,self.project(lon,lat))
                if 0<=x<self.width and 0<=y<self.height:
                    territory[y,x] = lookup[survey[source_y,source_x]]
                    ukr[y,x] = True
        belarus = country['BLR']
        ukr = self.apply_romanian_borders(territory, ukr) & ~belarus
        historical_reich=np.zeros_like(territory)
        for feature in features(HERE/'germany-1937.geojson'):
            geometry=feature['geometry']
            self._fill(historical_reich,geometry_parts(geometry,'Polygon'),255)
        germany_1937=historical_reich>0
        # Galicia follows the existing Ukrainian settlement. Everywhere else
        # Poland inherits the registered General Government alone.
        polbase = (territory == POL0) & ~ukr
        baltic=(country['EST']|country['LVA']|country['LTU']) & ~germany_1937 & ~belarus
        baltic &= np.isin(territory,(REICH,MOS,OST))
        memel = add([(20.76,55.80),(21.04,55.84),(21.31,55.82),(21.47,55.55),
                     (21.70,55.36),(22.05,55.17),(22.21,55.08),(21.61,54.98),(20.78,55.15)])
        memel &= country['LTU'] & baltic
        ltu_handover = country['LTU'] & baltic
        ltu = ltu_handover & (territory != REICH)
        romzone=(territory==ROM)&ukr
        hunzone=(territory==HUN)&ukr
        ukr_accession = ukr & ~romzone & ~hunzone
        batum = self.apply_caucasus_borders(territory)

        return territory,dict(ukr=ukr,ukr_accession=ukr_accession,pol=polbase,mos=territory==MOS,
            crimea=crimea,got=gotland,rom=romzone,hun=hunzone,batum=batum,
            fin=territory==FIN,rus=(country['RUS'] & ~belarus) | kuban,blr=belarus,est=country['EST'] & baltic & ~country['LVA'],
            lva=country['LVA'] & baltic & ~country['LTU'],ltu=ltu,ltu_handover=ltu_handover,baltic=baltic,memel=memel,
            reich_1937=germany_1937)

    def _prepare_campaign(self):
        base = self.territory == FREE
        self.border_distance = cv2.distanceTransform(np.uint8(~(base & (self.land > 150))),
                                                      cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * (self.metres / 1000)
        occupation = np.isin(self.territory,(MOS,OST,UKR))
        union = base | (self.territory == KAZ)
        self.union_opening = union
        self.empty_advance = np.zeros(self.territory.shape, dtype=bool)
        self.campaign = CampaignFront(
            self, self.domains['rus'], self.domains['ukr'], base, occupation,
            lambda date: MOSCOW_DATES[bisect_right(MOSCOW_DATES, date) - 1],
        )

    def _city_area(self,key, kilometres_h, kilometres_v=None):
        _, lon, lat, _, _ = CITIES[key]
        x,y = self.project(lon,lat)
        rx = 1000*kilometres_h/self.metres
        ry = 1000*(kilometres_v or kilometres_h)/self.metres
        xx=(self.xx-x)/rx
        yy=(self.yy-y)/ry
        f=(xx*xx+yy*yy)
        bulge = (.095*np.sin(1.31*self.xx+.3*self.yy) +
                 .11*np.sin(.14*self.xx-.2*self.yy)) * np.minimum(f,1.5)
        return f + bulge < 1.0

    @lru_cache(maxsize=1)
    def _battle_domains(self):
        l, a = self.lon_warp, self.lat_warp
        uawar = self.domains['ukr_accession'] & ~self.domains['got']
        f = self._shape
        stage = {}
        stage['kharkiv'] = self.campaign.dnieper_axis('1977.01.22') & uawar
        stage['donbas'] = stage['kharkiv'] | (f([(34.54,50.32),(35.17,50.61),(36.32,50.58),
            (37.61,50.43),(38.33,50.11),(39.11,49.81),(40.54,49.55),(40.42,48.36),
            (39.49,48.38),(38.86,48.43),(38.26,48.47),(37.75,48.62),(37.21,48.71),
            (36.74,48.82),(36.14,49.01),(35.62,49.23),(35.13,49.58)],1.15) & uawar)
        # The exposed Kyiv bank and northeastern Ukraine advance as one broad face;
        # the Dnieper bend and the German-held centre remain visible at the March 18 cue.
        bank = np.interp(a,[48.2,48.63,49.0,49.58,50.02,50.27,50.43,50.67,51.00,51.45,52.8],
                           [36.2,35.73,34.78,33.65,31.83,30.77,30.62,30.64,30.70,30.96,31.35])
        southern_ukraine = np.interp(l,[30.6,31.8,33.5,35.5,37.5,39.5,41.4],
                                      [50.17,49.85,49.24,48.82,48.48,48.30,48.38])
        # 基辅段单独贴合第聂伯河东岸。河湾以外回接原有的战线。
        kyiv_bank = profile(a, (50.12,50.25,50.42,50.62,50.78,50.94,51.08),
                            (30.72,30.67,30.62,30.65,30.68,30.78,30.85))
        weight = np.clip((a-49.91)/.31,0,1)*np.clip((51.25-a)/.29,0,1)
        bank += weight*(np.maximum(bank,kyiv_bank)-bank)
        stage['kyiv_east'] = stage['donbas'] | (uawar & (l>=bank) & (a>=southern_ukraine))
        stage['kyiv_west'] = stage['kyiv_east'] | (uawar & f([(28.86,50.86),(29.30,51.54),
                        (30.44,51.74),(32.49,51.61),(33.34,49.25),(31.12,49.54),
                        (30.09,49.89),(29.34,50.03)],1.1))
        stage['lower_dnieper'] = stage['kyiv_west'] | (uawar & ((l >= np.interp(a,
                          [45.8,46.5,47.16,47.84,48.26,48.86,49.35,50.0,50.85,52],
                          [35.2,35.07,34.87,34.92,35.02,34.54,33.65,32.75,31.75,31.1])) | (l>36.6)))
        stage['crimea_north'] = self.domains['crimea'] & (a>=np.interp(l,[31,32.8,33.6,34.64,35.45,36.5,38],
                                             [45.75,45.46,45.35,45.28,45.42,45.60,45.9]))
        coast_approach = f([(33.52,46.22),(33.79,46.20),(33.87,46.11),(33.77,45.99),
                            (33.63,46.00),(33.60,46.10)],.4)
        stage['crimea_north'] |= coast_approach & self.domains['got']
        # Western Ukraine changes on the same dates as the Crimea operation.
        # A continuous west edge across Galicia, Podolia and Volhynia also
        # leaves the withdrawing German-held land open toward the northwest.
        ua_lat = (45.50,46.20,46.80,47.35,48.00,48.60,49.15,49.84,50.35,50.85,51.40,52.00,52.65)
        ua_edges = {
            '1977.04.24': (35.6,34.85,34.1,33.5,32.90,32.4,31.7,30.60,29.75,29.60,30.2,31.0,31.8),
            '1977.05.02': (34.5,33.90,33.3,32.8,32.15,31.6,30.9,30.00,29.40,29.25,29.8,30.5,31.3),
            '1977.05.21': (32.9,32.55,32.0,31.4,30.60,30.0,29.3,28.65,28.30,28.35,28.9,29.7,30.3),
            '1977.06.07': (31.3,30.85,30.2,29.5,28.75,27.9,27.3,26.75,26.65,26.90,27.4,28.3,29.0),
            '1977.06.20': (29.1,28.65,28.2,27.4,26.40,25.35,24.50,23.88,24.07,24.55,25.3,26.35,27.70),
        }
        for date, limits in ua_edges.items():
            west = profile(a, ua_lat, limits)
            stage[date] = uawar & (l + self.campaign.relief >= west)
        # 乌克兰接管范围以北另绘一条野战线。西端在低地逐渐回到旧线，
        # 东端与中线相接，民政范围仍由各自的协议规定。
        lowlands = (24.85,25.35,25.9,26.45,27.05,27.65,28.30,29.05)
        north_limits = {
            '1977.07.03': (51.78,51.95,51.99,51.91,51.90,52.03,52.33,52.58),
            '1977.07.19': (51.82,52.07,52.16,52.00,52.04,52.23,52.53,52.64),
            '1977.07.25': (51.85,52.12,52.25,52.09,52.18,52.35,52.59,52.73),
            '1977.08.12': (51.87,52.18,52.30,52.18,52.28,52.45,52.67,52.81),
        }
        d = self.domains
        eligible = (d['blr'] & ~d['pol'] & (a > 51.3) & (l > lowlands[0]) & (l < lowlands[-1])
                    & np.isin(self.territory,(OST,UKR)))
        for date, limits in north_limits.items():
            north = profile(l, lowlands, limits)
            stage[f'lowlands:{date}'] = eligible & (a + self.campaign.relief < north)
        # Keep Brest connected to the German-held northeast pending the civil settlement.
        pol = self.domains['pol']
        brest_district = (a >= 51.98 + .10*np.sin((l-23.7)*5.1)) & (l >= 23.38 + .11*np.sin((a-52)*5.3))
        pre_treaty = pol & ~brest_district & ~self.domains['blr']
        stage['lublin'] = f([(22.13,51.05),(22.09,51.40),(22.20,51.81),(22.80,52.10),(23.6,52.29),
                             (24.21,51.83),(24.35,50.83),(23.14,50.56),(22.53,50.64)],1.1) & pre_treaty
        pl_lat = (49.35, 50.1, 50.75, 51.35, 51.76, 52.41, 53.08, 53.80, 54.52, 54.88)
        pl_limits = {
            'siedlce': (23.53,22.61,22.05,21.77,21.98,22.30,22.75,23.40,24.75,25.10),
            'warsaw': (22.75,21.70,21.05,20.77,20.73,20.85,22.30,23.17,24.47,24.90),
            'krakow': (20.21,19.80,20.25,20.51,20.59,21.01,22.13,23.00,24.15,24.50),
            'olkusz': (19.12,18.71,19.25,19.60,19.80,20.11,20.99,22.06,23.08,24.00),
            'lowicz': (18.77,18.49,18.70,18.95,19.22,19.44,20.28,21.33,22.50,23.30),
        }
        earlier = stage['lublin']
        for key, thresholds in pl_limits.items():
            west = profile(a, pl_lat, thresholds)
            stage[key] = earlier | ((l + self.campaign.relief >= west) & pre_treaty)
            earlier = stage[key]
        # Temporary military occupation has its own colour and never expands
        # the Polish settlement. The two illustrated areas meet at Katowice.
        reich = self.territory == REICH
        stage['katowice'] = reich & f([(18.87,50.08),(18.84,50.30),(18.99,50.41),
            (19.37,50.44),(19.58,50.36),(19.74,50.27),(19.70,50.05),(19.34,50.01),(19.06,50.03)],.72)
        stage['ratibor'] = stage['katowice'] | (reich & f([(18.01,50.02),(18.07,50.22),
            (18.25,50.31),(18.55,50.34),(18.79,50.31),(18.98,50.37),(19.09,50.19),
            (18.97,50.03),(18.67,50.06),(18.45,49.99),(18.19,49.98)],.72))
        stage['toropets'] = self._city_area('toropets',30,36) & self.domains['mos']
        stage['belarus'] = f(EAST_BELARUS,.8) & (self.territory==OST) & self.domains['blr']
        stage['smolensk'] = f(SMOLENSK,1)
        return stage

    @lru_cache(maxsize=8)
    def _central_state(self,date):
        d=self.domains
        b=self._battle_domains()
        owner=self.territory.copy()
        adjoining = self.campaign.shared_face(min(date, '1977.08.12'))
        if date < '1977.09.28':
            owner[adjoining | self.campaign.moscow_axis(date)] = MIL
        else:
            owner[(d['mos'] | b['smolensk']) & (self.territory != FREE)] = ANNEX
            # 白俄罗斯南部有些地块战前归乌克兰辖区，军管也延续到十月撤军。
            if date < BELARUS_HANDOVER:
                awaiting_withdrawal = (owner == OST) | ((owner == UKR) & d['blr'])
                owner[adjoining & awaiting_withdrawal] = MIL
            owner[adjoining & d['rus'] & (owner == UKR)] = ANNEX
            if date >= BELARUS_HANDOVER:
                owner[b['toropets']] = MOS

        dnieper_at = bisect_right(DNIEPER_DATES, date) - 1
        if dnieper_at >= 0:
            connected = np.isin(owner, (FREE,MIL,ANNEX))
            added = self.campaign.dnieper_axis(DNIEPER_DATES[dnieper_at]) & (owner != ANNEX)
            owner[joined_area(connected, added, self.land)] = MIL
        for milestone, region in (('1977.02.27','donbas'),('1977.03.18','kyiv_east'),
                                  ('1977.03.28','kyiv_west')):
            if date >= milestone:
                connected = np.isin(owner, (FREE,MIL,ANNEX,UKA))
                owner[joined_area(connected, b[region], self.land)] = MIL
        if date >= '1977.04.05':
            owner[self._city_area('kyiv',55,30)&b['kyiv_west']] = UKA
        if date >= '1977.04.24':
            connected = np.isin(owner, (FREE,MIL,ANNEX,UKA))
            owner[joined_area(connected, b['lower_dnieper'] & (owner!=UKA), self.land)] = MIL
        if date >= '1977.05.02':
            owner[d['got'] & ~d['crimea']] = MIL
        if date >= '1977.05.21':
            owner[b['crimea_north']] = MIL
        if date >= '1977.06.07':
            owner[d['crimea']] = MIL
        if date >= '1977.04.24':
            west_dates = ('1977.04.24','1977.05.02','1977.05.21','1977.06.07','1977.06.20')
            western = b[west_dates[bisect_right(west_dates, date) - 1]]
            connected = np.isin(owner, (FREE,MIL,ANNEX,UKA))
            owner[joined_area(connected, western & (owner!=UKA), self.land)] = MIL
        if date >= '1977.07.03':
            owner[d['ukr_accession'] & (owner!=UKA)] = MIL
        if '1977.07.03'<=date<BELARUS_HANDOVER:
            stage = max(day for day in ('1977.07.03','1977.07.19','1977.07.25','1977.08.12') if day<=date)
            connected = np.isin(owner,(FREE,MIL,UKA,ANNEX))
            owner[joined_area(connected, b[f'lowlands:{stage}'], self.land)] = MIL
        for day, (city, role) in POLISH_CITY_EVENTS.items():
            if date >= day and (role == POL or date < '1977.09.23'):
                owner[b[city]] = role
        if date >= '1977.09.23':
            owner[d['pol'] & ~d['blr']] = POL
        if date >= '1977.09.28':
            eastern_districts = d['rus'] & ~d['ukr'] & (self.territory == UKR)
            owner[eastern_districts & (owner == MIL)] = ANNEX
        self._apply_eastern_settlements(owner, date)
        if date >= BATUMI_HANDOVER:
            owner[d['batum']] = BATUM
        if date >= KAZAKH_ACCESSION:
            owner[self.territory==KAZ] = KAZSSR
        return owner

    def _apply_eastern_settlements(self, owner, date):
        if date >= '1977.10.02':
            owner[self.domains['ukr_accession']] = UKSSR
        if date >= BELARUS_FINAL_HANDOVER:
            owner[self.domains['blr']] = CLIENT
        elif date >= BELARUS_HANDOVER:
            owner[self._battle_domains()['belarus']] = CLIENT
        owner[self.domains['rom']] = UKSSR if date >= ROMANIAN_HANDOVER else ROM

    @lru_cache(maxsize=3)
    def sector_stages(self, sector):
        if sector == 'north':
            occupied = np.isin(self.territory, (MOS, OST)) | self.domains['baltic']
            return northern_stages(self, self.union_opening, occupied)
        if sector == 'south':
            extended = np.isin(self.territory,(CAU,GOT,UKR,MOS))
            return southern_stages(self,self.union_opening,self.territory == CAU,extended)
        return volga_stages(self, self.union_opening, np.isin(self.territory,(MOS,UKR)))

    def sector_key(self, sector, date):
        keys = PERIPHERAL_DATES[sector]
        index = bisect_right(keys, date) - 1
        return keys[index] if index >= 0 else None

    @lru_cache(maxsize=4)
    def _german_hinterland(self, date):
        rear = np.isin(self._state(date), GERMAN_IDS) & (self.land > 115)
        _, groups, areas, _ = cv2.connectedComponentsWithStats(np.uint8(rear), connectivity=8)
        substantial = areas[:, cv2.CC_STAT_AREA] > 500
        substantial[0] = False
        return substantial[groups]

    @lru_cache(maxsize=10)
    def _sector_order(self, sector, source, target):
        stages = self.sector_stages(sector)
        before = stages.get(source, self.empty_advance)
        after = stages[target]
        gained = after & ~before
        if not gained.any():
            return None
        y, x = np.nonzero(gained)
        region = np.s_[max(0,y.min()-8):min(self.height,y.max()+9),
                       max(0,x.min()-8):min(self.width,x.max()+9)]
        hold = np.zeros(gained[region].shape, dtype=bool)
        cities = NORTH_CITIES.get(target, ()) if sector == 'north' else ()
        if sector == 'south':
            cities = SOUTHERN_CITY_OUTCOMES.get(target, ())
        if sector == 'volga':
            cities = tuple(city for city,(date,*_) in VOLGA_CITY_OUTCOMES.items() if date==target)
        for city in cities:
            hold |= self._city_area(city,4.5)[region]
        origins = self.union_opening | before
        if sector == 'volga' and target == '1977.07.13':
            central = self._central_state(target)
            origins |= np.isin(central,(FREE,MIL,UKA)) & ~gained
        origin = origins[region] & (self.land[region]>100)
        remaining = self._german_hinterland(target)[region] if hold.any() else None
        delay = editorial_delay(self.lon[region], self.lat[region], target, sector)
        arrival = frontier_order(origin, gained[region] & (self.land[region]>90), hold, remaining, self.land[region] > 115, delay)
        if sector == 'volga' and target == '1976.09.28':
            # 萨拉托夫保持通道时，伏尔加西岸的新增色块也须等陆路连通再显色。
            dry = self.land[region] > 115
            arrival = connected_arrivals(arrival, origins[region] & dry, dry)
        if sector == 'south' and target == BLACK_SEA_LINK:
            mainland = np.isin(self._central_state(target), (FREE,MIL,UKA,KAZSSR))
            mainland |= self.sector_control('volga',target)
            seam = linkup_seam(self, before, after, region, mainland)
            arrival[seam] = 1.
            arrival = connected_link_arrival(self, before, after, region, mainland, arrival)
            # 大片像素原先挤在同几个推进刻度里。拉开时间间隔，保留各地
            # 的推进次序，最后一道缺口仍到会合电讯才填上。
            moving = arrival < 1
            order = arrival[moving]
            _, rank, counts = np.unique(order, return_inverse=True, return_counts=True)
            phase = (np.cumsum(counts)-.5*counts) / order.size
            arrival[moving] = .30*order + .70*(.04+.92*phase[rank])
        return region, arrival

    def sector_control(self, sector, date, motion=None):
        stages = self.sector_stages(sector)
        if motion is None:
            key = self.sector_key(sector,date)
            return stages.get(key,self.empty_advance)
        source, target, progress = motion
        if progress >= 1:
            return stages[target]
        before = stages.get(source,self.empty_advance)
        change = self._sector_order(sector,source,target)
        if progress <= 0 or change is None:
            return before
        region, arrival = change
        result = before.copy()
        result[region] |= (stages[target][region] & (arrival<=progress))
        return result

    @lru_cache(maxsize=1)
    def caucasus_handover(self):
        # The agreement transfers the whole prewar commissariat together with
        # the adjoining Kuban and lower-Don areas already under southern military rule.
        return (self.territory == CAU) | self.sector_control('south', CAUCASUS_HANDOVER)

    def layer_peripheries(self, owner, date, north_motion=None, south_motion=None, volga_motion=None):
        if date < '1975.07.19':
            return owner
        owner = owner.copy()
        north = self.sector_control('north',date,north_motion)
        south = self.sector_control('south',date,south_motion)
        if date < '1977.09.28':
            owner[north] = MIL
        else:
            owner[north & self.domains['rus']] = ANNEX
            if date < BELARUS_HANDOVER:
                owner[north & self.domains['blr'] & ~self.domains['pol']] = MIL
            owner[north & self.domains['baltic']] = MIL
            owner[self.domains['est']] = CLIENT
            if date >= '1977.09.30':
                owner[self.domains['lva']] = LATVIAN_ADMIN
            if date >= '1977.10.02':
                owner[self.domains['ltu']] = LITHUANIAN_ADMIN
                reich_coast = self.domains['ltu_handover'] & (self.territory == REICH)
                owner[reich_coast] = REICH
        if date >= CAUCASUS_HANDOVER:
            owner[self.caucasus_handover()] = ANNEX
        else:
            owner[south] = MIL
        volga = self.sector_control('volga',date,volga_motion)
        if date < '1977.09.28':
            owner[volga & np.isin(owner,(MOS,UKR,MIL))] = MIL
        else:
            owner[volga & self.domains['rus']] = ANNEX
        # The civil settlement also governs the west bank of the Kerch Strait,
        # where the Ukrainian and southern campaign layers meet.
        self._apply_eastern_settlements(owner, date)
        return owner

    @lru_cache(maxsize=6)
    def _state(self,date):
        return self.layer_peripheries(self._central_state(date),date)

    def _key(self,date,peripheries=True):
        keys = KEYS if peripheries else CENTRAL_KEYS
        return keys[max(0,bisect_right(keys,date)-1)]

    @lru_cache(maxsize=2)
    def _change(self,source,target,peripheries):
        state = self._state if peripheries else self._central_state
        before=state(source)
        after=state(target)
        diff=(before!=after)&(self.land>90)
        if not np.any(diff):
            return None
        ys,xs=np.where(diff)
        x0=max(xs.min()-13,0)
        x1=min(xs.max()+14,self.width)
        y0=max(ys.min()-13,0)
        y1=min(ys.max()+14,self.height)
        tile=np.s_[y0:y1,x0:x1]
        a=before[tile]
        z=after[tile]
        land = self.land[tile]
        allied = (FREE, KAZSSR, MIL, UKA, POL, TEMP)
        opposed = GERMAN_IDS
        locked_city = {
            '1975.08.02':'vladimir', '1975.10.03':'kalinin', '1975.11.18':'moscow',
            '1975.12.22':'zubtsov', '1976.10.07':'rzhev', '1976.11.20':'oryol',
            '1976.12.04':'vyazma', '1976.12.22':'kursk', '1977.01.22':'kharkiv',
            '1977.02.03':'smolensk', '1977.02.16':'kamyshin', '1977.04.24':'donetsk',
            '1977.05.02':'zaporizhzhia', '1977.06.07':'sevastopol', '1977.06.14':'paulusburg', '1977.06.20':'lviv',
            **{day: city for day, (city, _) in POLISH_CITY_EVENTS.items()},
        }
        hold = np.zeros(a.shape, dtype=bool)
        if target == '1977.01.22':
            hold |= self._city_area('voronezh', 4.5)[tile]
        if city := locked_city.get(target):
            radius = 9 if city == 'smolensk' else 4.5
            hold |= self._city_area(city, radius)[tile]
        if target == '1977.03.28':
            # 城区与正西近郊在同一条电讯接收，桥头以外按原有次序推进。
            hold |= self._city_area('kyiv',17,5.5)[tile]
        if target == '1975.11.03':
            hold |= self.campaign.moscow_road[tile]
        if target == '1976.06.17':
            hold |= self.campaign.zubtsov_road[tile]
        if target == '1976.09.04':
            hold |= self.campaign.zubtsov_gap[tile]
        groups=[]
        for new in np.unique(z[a!=z]):
            destination = (z==new)&(a!=z)
            side = allied if new in allied else opposed if new in opposed else (new,)
            anchor = np.isin(a,side)
            # Moscow, Zubtsov and Smolensk have explicit siege sequences. Other dated
            # cities should stay on their side of the moving line until the report.
            remaining = None
            if target not in {'1975.11.03', '1975.11.18', '1976.06.17', '1976.09.04', '1977.02.03'} and new in allied and hold.any():
                remaining = self._german_hinterland(target)[tile]
            delay = editorial_delay(self.lon[tile], self.lat[tile], target, 'central')
            thresholds = frontier_order(anchor & (land>100), destination & (land>90), hold, remaining, land > 115, delay)
            if target == '1977.02.03' and new == MIL:
                _, lon, lat, *_ = CITIES['smolensk']
                x, y = self.project(lon, lat)
                distance = np.hypot(self.xx[tile]-x, self.yy[tile]-y)
                nearby = np.clip(1-distance/48, 0, 1)
                moving = destination & (thresholds < 1)
                thresholds[moving] *= (1-.26*nearby[moving]**2)
                # 市区先保留为独立色块，再从外围缩小。城市中心按电讯换色。
                core = self._city_area('smolensk',4.5)[tile]
                wards = destination & hold & ~core
                thresholds[wards] = .98 - .14*np.clip((distance[wards]-1.5)/2, 0, 1)
            if source < ROMANIAN_HANDOVER <= target and new == UKSSR:
                # A signed transfer takes effect in a single frame.
                thresholds[self.domains['rom'][tile]] = 1.0
            if source < BELARUS_FINAL_HANDOVER <= target and new == CLIENT:
                thresholds[self.domains['blr'][tile]] = 1.0
            if source < BATUMI_HANDOVER <= target and new == BATUM:
                thresholds[self.domains['batum'][tile]] = 1.0
            ys,xs=np.nonzero(destination)
            groups.append((ys,xs,thresholds[ys,xs],new))
        return tile,groups

    def control(self,date,progress=1.0,previous=None,*,peripheries=True):
        state = self._state if peripheries else self._central_state
        target=self._key(date,peripheries)
        if previous is None or progress>=1:
            return state(target)
        source=self._key(previous,peripheries)
        if source==target:
            return state(target)
        out=state(source)
        if progress<=0:
            return out
        changed=self._change(source,target,peripheries)
        if changed is None:
            return state(target)
        tile,groups=changed
        out=out.copy()
        pixels=out[tile]
        for ys,xs,thresholds,new in groups:
            keep=(thresholds<=progress)
            if target == '1977.07.08' and new == POL:
                # 卢布林周边逐步脱离德控，临时委员会在接管电讯首帧才行使民政。
                new = MIL
            pixels[ys[keep],xs[keep]]=new
        return out

    def _brush(self,image,layer,color,weight,*,core=.45):
        if layer.max()==0:
            return
        amount=cv2.multiply(layer,weight/255.)
        colored=np.empty_like(image)
        colored[:]=color
        # Each graphic pixel has a slight solid core and a short feather.
        cv2.copyTo(cv2.addWeighted(image,1-core,colored,core,0),cv2.compare(amount,62,cv2.CMP_GE),image)
        cv2.copyTo(cv2.addWeighted(image,.78,colored,.22,0),
                   cv2.inRange(amount,15,61),image)

    def _combat_contact(self, owner, alignment, opposing_ids=GERMAN_IDS):
        dry = self.land > 115
        allied_land = np.uint8((alignment != 0) & dry) * 255
        opposed_land = np.uint8(np.isin(owner,opposing_ids) & dry) * 255
        neighbors = np.ones((3,3),dtype='uint8')
        allied_edge = cv2.bitwise_and(allied_land,cv2.dilate(opposed_land,neighbors))
        opposed_edge = cv2.bitwise_and(opposed_land,cv2.dilate(allied_land,neighbors))
        return cv2.bitwise_or(allied_edge,opposed_edge)

    @lru_cache(maxsize=1)
    def _base_treaty_line(self):
        owner=self._state(self._key('1977.09.05'))
        group=np.isin(owner,list(WAR_IDS)).astype('uint8')
        original=self._combat_contact(owner,group)
        # The ceasefire records the European contact line and leaves the federal republic out.
        federation=edge(np.uint8(owner==KAZSSR))
        original=cv2.bitwise_and(original,cv2.bitwise_not(federation))
        original=cv2.bitwise_and(original,(self.land>174).astype('uint8')*255)
        return original

    def _battle_stroke(self, body, faction, contact):
        pixels = cv2.findNonZero(contact)
        if pixels is None:
            return
        x, y = pixels.reshape(-1,2).T
        # 每个接触像素细分为 3×3。最外一圈采样只用于估计等值线梯度。
        scale = 3
        offset = np.arange(-2,3,dtype='float32')/scale
        dx, dy = np.meshgrid(offset, offset)
        sx = x.astype('float32')[:,None] + dx.ravel()
        sy = y.astype('float32')[:,None] + dy.ravel()
        samples = cv2.remap(faction.astype('float32'), sx, sy, cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE).reshape(-1,5,5)
        phase = samples[:,1:-1,1:-1]-.5
        gx = .5*(samples[:,1:-1,2:]-samples[:,1:-1,:-2])
        gy = .5*(samples[:,2:,1:-1]-samples[:,:-2,1:-1])
        distance = np.abs(phase) / (np.maximum(np.hypot(gx,gy),.001)*scale)
        ink = body[y,x].astype('float32')
        for color, radius, opacity in (((69,32,34),1.55,.62), ((255,166,122),.80,.92)):
            alpha = np.clip((radius-distance)*scale+.5,0,1).mean(axis=(1,2))*opacity
            ink += (np.asarray(color,dtype='float32')-ink)*alpha[:,None]
        body[y,x] = np.rint(ink).astype('uint8')

    def battle_stroke(self, plate, owner):
        faction = np.uint8(np.isin(owner, tuple(WAR_IDS)))
        contact = self._combat_contact(owner, faction) & (np.uint8(self.land > 172)*255)
        body = np.array(plate)
        self._battle_stroke(body, faction, contact)
        return Image.fromarray(body)

    def _paint(self,owner,date,*,palette=None,opposing_ids=GERMAN_IDS,draw_battle=True):
        colors = PALETTE if palette is None else np.asarray(palette, dtype=PALETTE.dtype)
        body=np.clip(colors[owner]+self.shade[:,:,None],0,255).astype('uint8')
        water=np.array([11,27,34],dtype='uint8')+self.shallow[:,:,None]
        cv2.copyTo(water,cv2.compare(self.land,115,cv2.CMP_LT),body)
        self._brush(body,self.grid,(131,146,139),45)
        self._brush(body,self.rivers,RIVER_INK,132,core=RIVER_OPACITY)
        self._brush(body,self.coastline,COAST_INK,127,core=.24)
        if date>=KAZAKH_ACCESSION:
            ordinal = (self.xx+self.yy*2)%13
            hatch = owner==KAZSSR
            if date>='1977.09.05':
                hatch |= (owner==TEMP)|(owner==UKSSR)|np.isin(owner,(CLIENT,LATVIAN_ADMIN,LITHUANIAN_ADMIN))
            if '1977.09.18'<=date<'1977.09.28':
                hatch |= self.domains['mos'] | self.sector_control('north',date)
            hatch &= (ordinal<1.5)&(self.land>172)
            self._brush(body,hatch.astype('uint8')*255,(192,176,141),46)
        frontier_group=np.zeros(256,dtype='uint8')
        frontier_group[list(WAR_IDS if date<'1977.09.05' else WARM)]=1
        faction=frontier_group[owner]
        dry=(self.land>172).astype('uint8')*255
        sovereign = np.where(np.isin(owner,(MIL,KAZSSR,ANNEX,BATUM)),FREE,owner).astype('uint8')
        national=edge(sovereign,dry)
        dividing_line=cv2.bitwise_and(self._combat_contact(owner,faction,opposing_ids),dry)
        if '1975.07.14'<=date<'1977.09.05':
            national &= cv2.bitwise_not(dividing_line)
        if date>=KAZAKH_ACCESSION:
            republican_edge = edge(np.uint8(owner==KAZSSR),dry)
            fellow_republics = np.uint8(np.isin(owner,(FREE,MIL,ANNEX)))*255
            adjacent = cv2.dilate(fellow_republics,np.ones((3,3),'uint8'))
            shared = cv2.bitwise_and(republican_edge,adjacent)
            national = cv2.bitwise_and(national,cv2.bitwise_not(shared))
        # 同属德方的辖区只留浅线，便于辨认还连通的德控陆地。
        internal = np.uint8(np.isin(owner,GERMAN_IDS))
        internal = cv2.erode(internal,np.ones((3,3),'uint8'))*255
        if date < '1977.09.05':
            # 基辅委员会的行政范围沿用本方色调的内部界线。
            local_admin = np.uint8(np.isin(owner,(MIL,UKA)))
            internal |= cv2.erode(local_admin,np.ones((3,3),'uint8'))*255
        admin = national & internal
        national &= cv2.bitwise_not(internal)
        border_outline=cv2.dilate(national,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
        self._brush(body,border_outline,(28,35,35),48)
        # 沿河的国界仍以浅灰压在水系上，独立河段保留蓝色。
        self._brush(body,cv2.GaussianBlur(national,(3,3),.56),(200,190,172),167,core=.56)
        self._brush(body,admin,(146,151,145),103,core=.26)
        if date>=KAZAKH_ACCESSION:
            ticks = (self.xx+self.yy*2)%11<5
            federal = shared*ticks
            self._brush(body,np.uint8(federal),(212,167,133),184)
        if date<'1975.07.14':
            self._brush(body,cv2.GaussianBlur(dividing_line,(3,3),.63),(171,129,118),154)
        elif date<'1977.09.05':
            if draw_battle:
                self._battle_stroke(body, faction, dividing_line)
        else:
            freeze=self._base_treaty_line()
            dotted=freeze*((self.xx+2.1*self.yy)%15<8)
            # Retire this part of the armistice line at the moment territory
            # changes hands on screen, including on the multi-dispatch handover day.
            if date >= '1977.09.23':
                settled = self._battle_domains()['ratibor'] & (owner == REICH)
                settled |= self.domains['pol'] & (owner == POL)
                if date >= '1977.09.28':
                    settled |= owner == ANNEX
                    settled |= self.domains['est'] & (owner == CLIENT)
                if date >= '1977.09.30':
                    settled |= self.domains['lva'] & (owner == LATVIAN_ADMIN)
                if date >= '1977.10.02':
                    settled |= self.domains['ltu_handover'] & np.isin(owner, (REICH,LITHUANIAN_ADMIN))
                if date >= CAUCASUS_HANDOVER:
                    settled |= self.caucasus_handover() & (owner == ANNEX)
                if date >= BELARUS_HANDOVER:
                    settled |= self.domains['blr']
                if date >= ROMANIAN_HANDOVER:
                    settled |= self.domains['rom'] & (owner == UKSSR)
                retired = cv2.dilate(np.uint8(settled), np.ones((3,3),'uint8')) != 0
                dotted[retired] = 0
            self._brush(body,np.uint8(dotted),(230,192,113),183)
        if '1978.06.21'<=date<BATUMI_HANDOVER:
            dashed=edge(self.domains['batum'].astype('uint8'),dry)*((self.xx+self.yy)%6<3)
            self._brush(body,np.uint8(dashed),(239,197,121),255)
        return Image.fromarray(body)

    def _map_markers(self,img,owner,date,*,cities_only=False):
        d=ImageDraw.Draw(img)
        occupied=[]
        city_xy={}
        focus=set(FOCUS.get(date,()))
        for city,(_,lon,lat,priority,_) in CITIES.items():
            if priority>=4 and city not in focus:
                continue
            x,y=self.project(lon,lat)
            if 13<x<self.width-13 and 15<y<self.height-16:
                city_xy[city]=(round(x),round(y))
        for city,(x,y) in city_xy.items():
            # Always mark known towns. The rural map remains free of provincial markers.
            key=int(owner[y,x])
            dot=(244,172,148) if key in WARM else (185,191,171)
            corridor = city == 'zubtsov' and '1976.05.25' <= date <= '1976.09.04'
            size=1 if corridor else 3 if city in focus else 2
            if city in focus and not corridor:
                d.ellipse((x-8,y-8,x+8,y+8),outline=(176,151,100),width=1)
            d.ellipse((x-size,y-size,x+size,y+size),fill=dot,outline=(28,39,37),width=1)
        for city in sorted(city_xy,key=lambda k:(0 if k in focus else 1,CITIES[k][3])):
            _,_,_,priority,offset=CITIES[city]
            name=display_city_name(city,date)
            if priority==3 and city not in focus:
                continue
            if city in {'bryansk','toropets','oppeln'} and city not in focus:
                continue
            x,y=city_xy[city]
            # 城市收复后把斯摩棱斯克的地名放到城点东边，避开西侧的明斯克德控区。
            if city == 'smolensk' and owner[y,x] in WARM:
                offset = 'R'
            font=self.font[18 if city in focus else 16 if priority==0 else 14]
            opts={
                'R': (9, -int(font.size*.65)),
                'L': (-8-round(font.getlength(name)), -int(font.size*.65)),
                'T': (-round(font.getlength(name)/2),-font.size-6),
                'B': (-round(font.getlength(name)/2), 5),
            }
            for align in (offset,*(k for k in 'RLTB' if k!=offset)):
                dx,dy=opts[align]
                rect=(x+dx-3,y+dy-3,x+dx+round(font.getlength(name))+3,y+dy+font.size+3)
                if rect[0]<6 or rect[1]<4 or rect[2]>self.width-6 or rect[3]>self.height-4:
                    continue
                if any(rect[0]<old[2] and rect[2]>old[0] and rect[1]<old[3] and rect[3]>old[1] for old in occupied):
                    continue
                occupied.append(rect)
                d.text((x+dx,y+dy),name,font=font,fill=(244,222,172) if city in focus else (210,216,196),
                       stroke_width=1,stroke_fill=(20,35,34))
                break
        if not cities_only:
            self._region_labels(d, owner, date, occupied)
        if date=='1977.01.10':
            for city in ('kyiv','kharkiv'):
                x,y=city_xy[city]
                d.polygon([(x,y-12),(x+12,y),(x,y+12),(x-12,y)],outline=(233,180,118))
        if date=='1977.05.21':
            x,y=self.project(34.34,44.09)
            d.ellipse((x-10,y-10,x+10,y+10),outline=(198,153,99),width=1)
            d.line((x-6,y,x+6,y),fill=(223,187,122),width=1)
            d.line((x,y-6,x,y+6),fill=(223,187,122),width=1)
        return img

    def _region_labels(self,d,owner,date,occupied):
        legends=[
            ('苏  联',45.4,54.3,(230,165,137),21),
            ('德  国',14.1,51.4,(164,178,175),21),
            ('芬  兰',27.2,63.0,(163,195,181),18),
            ('罗马尼亚',25.45,46.4,(191,173,124),17),
            ('土耳其',33.7,39.8,(176,196,173),18),
            ('波罗的海',18.7,57.2,(104,151,163),16),
            ('黑  海',35.9,43.1,(117,174,185),21),
            ('高加索辖区',43.0,43.8,(173,151,167),16),
            ('东方专员辖区',26.4,56.08,(151,180,170),16),
            ('哈萨克 SSR',53.4,48.4,(236,193,161) if date>=KAZAKH_ACCESSION else (202,161,147),16),
        ]
        if date<'1977.09.28':
            legends.append(('莫斯科专员辖区',31.9,57.85,(151,180,170),17))
        if date >= '1977.09.28':
            legends.append(('爱沙尼亚',25.68,58.84,(215,174,158),14))
        if date >= '1977.09.30':
            legends.append(('拉脱维亚',25.55,56.91,(219,181,155),14))
        if date >= '1977.10.02':
            legends.append(('立陶宛',24.07,55.48,(210,183,151),14))
        if date<'1977.07.03':
            legends.append(('乌克兰专员辖区',29.9,48.45,(171,183,156),16))
        if '1977.07.19'<=date:
            legends.append(('乌克兰',30.6,48.19,(235,176,128),20))
        if date<'1977.07.25':
            legends.append(('波兰总督府',21.70,50.67,(156,168,164),16))
        else:
            legends.append(('波兰',21.70,50.67,(228,218,155),18))
        label_owners = {
            '莫斯科专员辖区': (MOS,), '乌克兰专员辖区': (UKR,), '东方专员辖区': (OST,),
            '高加索辖区': (CAU,), '波兰总督府': (POL0,), '波兰': (POL,),
            '爱沙尼亚': (CLIENT,), '拉脱维亚': (LATVIAN_ADMIN,), '立陶宛': (LITHUANIAN_ADMIN,),
        }
        for text, lon, lat, color, size in legends:
            x,y=self.project(lon,lat)
            if x<38 or x>self.width-40 or y<15 or y>self.height-20:
                continue
            if text in label_owners and owner[round(y), round(x)] not in label_owners[text]:
                continue
            font=self.font[size] if size in self.font else self.font[16]
            length=font.getlength(text)
            a=(x-length/2,y-10,x+length/2,y+11)
            if any(a[0]<old[2] and a[2]>old[0] and a[1]<old[3] and a[3]>old[1] for old in occupied):
                continue
            d.text((x,y),text,font=font,fill=color,anchor='mm',stroke_width=1,stroke_fill=(23,33,37))

    def render(self,date,progress=1.0,previous=None,*,palette=None,cities_only=False):
        owner=self.control(date,progress,previous)
        img=self._paint(owner,date,palette=palette)
        return self._map_markers(img,owner,date,cities_only=cities_only)

CONTROL_DATES = set(CENTRAL_KEYS) - {PROLOGUE_START,MOSCOW_DATES[0]}

@lru_cache(maxsize=1)
def _default():
    return EastMap()

def render(date,progress=1.0,previous=None):
    return _default().render(date,progress,previous)
