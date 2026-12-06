"""Recover the released TNO administrative map in the film's geographic projection.

Political outlines are registered to the developer's announced 1962 plate,
voted into the original game's discrete provinces, then clipped to the film's
independent natural land/water geography when drawn. This is an editorial
reconstruction, not a raw history/states export. See tno-prewar-provenance.json.
"""
from pathlib import Path
import argparse
import json

import cv2
import numpy as np
from PIL import Image
from pyproj import Proj, Transformer
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent
PROJECTION = '+proj=lcc +lat_1=43 +lat_2=61 +lat_0=51.6 +lon_0=31.2 +datum=WGS84'
W, H, METRES = 1436, 968, 2630
SOUTH_EXTENSION = 120
NONE, REICH, GGN, OST, MOS, FREE, UKR, ROM, HUN, GOT, FIN, TUR, CAU, KAZ, ARM, DNK, NOR, NLD, CHE, FRANCE, BURG, CRO, SRB, ITA, SLO, BUL, REICH_WEST, IRN = range(28)
ROLE_NAMES = ['unassigned','REICH','POL0','OST','MOS','FREE','UKR','ROM','HUN','GOT',
              'FIN','TUR','CAU','KAZ','ARM','DNK','NOR','NLD','CHE','FRA','BURG','CRO','SRB','ITA','SLO','BUL','REICH_WEST','IRN']

# The cut lines are positions on the original 1962 political plate, before
# snapping to published native province IDs. They approximate shaded district
# boundaries; land colors take no pixels, glyphs, or textures from the illustration.
OST_EAST = [(2123,387),(2125,392),(2127,397),(2123,401),(2119,406),(2121,412),
            (2125,417),(2128,424),(2128,430),(2131,436),(2138,439),(2142,444),
            (2141,450),(2145,455),(2148,461),(2153,467),(2154,471),(2158,476),
            (2157,481),(2151,486),(2149,491),(2147,497)]
OST_SOUTH = [(2147,497),(2138,498),(2128,496),(2118,495),(2108,497),(2098,501),
             (2087,504),(2078,500),(2068,506),(2062,503),(2059,498)]
GER_EAST = [(2024,451),(2033,457),(2031,463),(2038,466),(2047,466),(2053,472),
            (2058,474),(2059,480),(2065,481),(2069,485),(2068,491),(2063,496),
            (2059,500),(2051,500),(2046,503),(2036,500),(2026,502),(2021,497)]
GGN_WEST = [(2021,497),(2017,500),(2013,504),(2010,506),(2014,511),(2016,516),
            (2015,521),(2011,524),(2010,528),(2007,532),(2008,537),(2010,543),
            (2016,548)]
GGN_SOUTH_EAST = [(2016,548),(2023,548),(2027,548),(2033,549),(2038,552),(2044,552),
                  (2049,552),(2055,554),(2062,557),(2068,561),(2075,562),(2084,559),
                  (2082,552),(2078,548),(2077,541),(2074,535),(2068,530),(2062,524),
                  (2057,518),(2059,514),(2062,508),(2063,504)]
MOS_SOUTH = [(2147,497),(2149,503),(2152,509),(2160,509),(2167,513),(2172,513),
             (2178,518),(2188,518),(2192,522),(2197,527),(2201,532),(2204,537),
             (2210,541),(2218,541),(2222,543),(2231,544),(2229,549),(2226,553),
             (2221,556),(2224,558),(2227,561),(2226,565),(2224,570),(2225,574)]
CAU_NORTH = [(2224,576),(2229,575),(2234,573),(2238,574),(2242,572),(2245,573),
             (2247,576),(2251,573),(2257,572),(2259,572),(2263,574),(2267,572),
             (2271,575),(2272,578),(2275,577),(2278,573),(2283,573),(2287,574),
             (2290,574),(2294,573),(2299,570),(2307,570)]
MOS_NORTH = [(2123,387),(2133,387),(2140,378),(2148,379),(2158,378),(2165,377),
             (2172,378),(2181,376),(2187,384),(2190,389),(2190,396),(2198,400),
             (2207,402),(2211,409),(2216,414),(2224,417),(2234,419),(2243,426),
             (2251,429),(2257,429),(2261,435)]
MOS_EAST = [(2261,435),(2263,442),(2262,452),(2255,456),(2249,461),(2250,465),
            (2254,469),(2262,468),(2267,470),(2270,472),(2282,471),(2291,482),
            (2299,487),(2304,489),(2305,493),(2300,499),(2309,500),(2319,499),
            (2316,502),(2314,506),(2311,509),(2316,511),(2319,516),(2325,516),
            (2329,518),(2330,521),(2327,524),(2322,531),(2323,534),(2325,537),
            (2322,540),(2317,541),(2312,538),(2310,534),(2308,533),(2304,535),
            (2303,540),(2301,543),(2300,547),(2303,550),(2300,554),(2299,558),
            (2300,561),(2305,564),(2305,568),(2307,570)]
FINLAND = [(1978,260),(2187,260),(2184,282),(2178,297),(2170,308),(2175,316),
           (2194,326),(2191,336),(2186,344),(2186,353),(2182,360),(2180,369),
           (2185,378),(2178,377),(2166,376),(2157,379),(2145,379),(2135,389),
           (2123,392),(2114,389),(2103,391),(2086,393),(2063,394),(2040,398),(1990,393)]
ROM_BLUE = [(2053,563),(2061,559),(2070,559),(2078,561),(2084,558),(2088,552),
            (2095,552),(2102,555),(2108,560),(2114,560),(2120,566),(2126,570),
            (2131,573),(2134,577),(2139,580),(2140,585),(2140,610),(2119,621),
            (2090,620),(2075,627),(2065,621),(2051,621),(2035,608),(2038,588),
            (2048,582),(2055,571)]
HUN_BLUE = [(1982,562),(1990,556),(2004,552),(2018,550),(2029,552),(2037,553),
            (2046,552),(2056,554),(2064,559),(2068,566),(2068,575),(2065,582),
            (2071,590),(2060,595),(2053,596),(2049,589),(2045,582),(2039,578),
            (2032,581),(2032,586),(2024,590),(2019,592),(2008,597),(1999,592),
            (1986,594),(1972,590),(1970,582),(1973,574)]
SLO_BLUE = [(1978,559),(1986,554),(1993,551),(2000,545),(2008,542),
            (2014,544),(2021,542),(2028,542),(2034,545),(2038,549),
            (2039,554),(2030,552),(2023,550),(2015,550),(2007,552),
            (1997,555),(1990,561),(1985,565),(1980,565)]
GOT_BLUE = [(2143,585),(2149,580),(2155,578),(2163,578),(2168,576),
            (2181,575),(2188,576),(2195,583),(2202,594),(2196,616),
            (2166,627),(2136,617),(2136,601)]
TUR_BLUE = [(2050,639),(2070,632),(2093,633),(2104,642),(2113,640),(2130,643),
            (2144,637),(2165,635),(2183,635),(2201,642),(2220,645),(2237,646),
            (2247,649),(2250,645),(2260,646),(2268,651),(2274,655),(2271,660),
            (2278,662),(2284,671),(2292,683),(2298,690),(2311,693),(2318,700),
            (2318,725),(2070,735),(2049,711)]
ARM_BLUE = [(2271,656),(2280,656),(2287,658),(2288,661),(2291,666),(2293,666),
            (2292,669),(2297,671),(2298,674),(2300,676),(2301,679),
            (2300,683),(2295,683),(2290,680),(2283,678),(2276,673),(2273,667)]
# The Turkish strip south of Armenia is visible on the same published plate.
TUR_NAKHCHIVAN = [(2275,675),(2278,674),(2282,675),(2285,677),(2287,678),
                  (2290,679),(2292,681),(2292,684),(2290,685),(2286,684),
                  (2283,682),(2280,679),(2277,678)]

REICH_WEST_BLUE = [(1862,539),(1864,543),(1860,548),(1861,550),(1864,553),
                   (1865,557),(1868,559),(1868,564),(1871,567),(1874,568),
                   (1877,571),(1883,572),(1889,568),(1895,552),(1890,537),
                   (1877,534),(1868,539)]
ITALIAN_SLOVENIA = [(1938,587),(1948,590),(1951,589),(1955,590),(1959,589),
                    (1962,590),(1962,593),(1966,595),(1967,598),(1963,598),
                    (1960,602),(1961,608),(1957,612),(1948,612),(1935,608),(1931,604)]
ITALIAN_DALMATIA = [(1951,608),(1957,608),(1960,613),(1961,615),(1965,615),
                    (1966,618),(1969,619),(1974,621),(1978,623),(1981,626),
                    (1979,630),(1973,632),(1967,632),(1958,626),(1953,617)]
BUL_BLUE = [(2042,611),(2060,615),(2078,614),(2088,616),(2102,612),(2108,619),
            (2104,626),(2097,631),(2094,637),(2091,644),(2086,646),(2082,644),
            (2077,648),(2076,652),(2074,656),(2072,659),(2067,662),(2061,662),
            (2058,661),(2055,658),(2049,655),(2044,656),(2040,657),(2037,661),
            (2032,660),(2029,657),(2026,650),(2026,645),(2027,641),(2030,636),
            (2034,633),(2039,632),(2037,627),(2034,625)]

# Northwest Iranian boundary on the same official poster, including the
# turn through the Aras valley and the narrow Lankaran strip along the Caspian.
# The polygon returns through open water to the south side of the survey.
IRAN_NORTHWEST = [
    (2284,723),(2282,715),(2280,712),(2280,707),(2278,704),(2277,700),
    (2275,698),(2275,696),(2277,693),(2276,691),(2275,688),(2275,682),
    (2273,680),(2274,679),(2276,677),(2278,675),(2280,675),(2282,678),
    (2284,679),(2287,682),(2291,684),(2295,686),(2299,686),(2302,683),
    (2306,680),(2310,677),(2315,674),(2318,672),(2320,672),(2320,675),
    (2318,677),(2319,680),(2317,683),(2316,685),(2318,687),(2321,688),
    (2323,690),(2325,692),(2326,694),(2390,720),(2390,745),(2285,745),
]

# Clear, land-based anchors taken from the calibrated source coordinates and
# the published map, with the 1975 Gotenland and reunification branch applied.
ANCHORS = [
    ('Ratibor',18.219,50.091,REICH),('Oppeln',17.923,50.675,REICH),
    ('Katowice',19.024,50.264,REICH),('Poznan',16.925,52.406,REICH),
    ('Danzig',18.647,54.352,REICH),('Lodz',19.456,51.760,REICH),
    ('Bialystok',23.168,53.131,REICH),('Suwalki',22.931,54.112,REICH),
    ('Grodno',23.835,53.668,REICH),('Konigsberg',20.452,54.710,REICH),
    ('Memel',21.117,55.704,REICH),('Prague',14.437,50.075,REICH),
    ('Vienna',16.373,48.208,REICH),('Ostrava',18.2625,49.8209,REICH),
    ('Warsaw',21.012,52.230,GGN),('Krakow',19.939,50.062,GGN),
    ('Lublin',22.567,51.246,GGN),('Brest',23.687,52.097,GGN),('Lvov',24.031,49.842,GGN),
    ('Riga',24.105,56.950,OST),('Tallinn',24.754,59.437,OST),
    ('Kaunas',23.904,54.902,OST),('Vilnius',25.287,54.688,OST),
    ('Pskov',28.333,57.819,OST),('Velikiye Luki',30.527,56.347,OST),
    ('Vitebsk',30.205,55.191,OST),('Orsha',30.425,54.509,OST),
    ('Minsk',27.558,53.901,OST),('Smolensk',32.045,54.783,OST),
    ('Leningrad',30.335,59.934,MOS),('Toropets',31.63,56.499,MOS),
    ('Kalinin',35.910,56.860,MOS),('Moscow',37.617,55.756,MOS),
    ('Vladimir',40.402,56.129,MOS),('Ryazan',39.74,54.63,MOS),
    ('Bryansk',34.36,53.25,MOS),('Voronezh',39.20,51.66,MOS),
    ('Saratov',46.0342,51.5336,MOS),('Stalingrad',44.5133,48.708,MOS),
    ('Cherepovets',37.90,59.13,FREE),('Vologda',39.90,59.22,FREE),
    ('Gorky',44.00,56.327,FREE),('Kazan',49.1,55.79,FREE),
    ('Samara',50.10,53.20,FREE),('Vytegra',36.45,61.00,FREE),
    ('Helsinki',24.938,60.17,FIN),('Petrozavodsk',34.36,61.78,FIN),
    ('Gomel',31.014,52.43,UKR),('Kyiv',30.5234,50.4501,UKR),
    ('Kharkiv',36.2304,49.9935,UKR),('Donetsk',37.8049,48.0159,UKR),
    ('Zaporizhzhia',35.139,47.8388,UKR),('Mykolaiv',31.99,46.98,UKR),
    ('Odesa',30.723,46.4825,ROM),('Tiraspol',29.64,46.84,ROM),('Balta',29.62,47.94,ROM),
    ('Mohyliv Podilskyi',27.80,48.45,ROM),('Izmail',28.839,45.3517,ROM),
    ('Chernivtsi',25.9358,48.2921,ROM),('Bucharest',26.1025,44.4268,ROM),
    ('Uzhhorod',22.288,48.6208,HUN),('Budapest',19.04,47.4979,HUN),
    ('Bratislava',17.107,48.148,SLO),('Banska Bystrica',19.147,48.736,SLO),
    ('Melitopol',35.37,46.86,GOT),('Kalanchak',33.288,46.255,GOT),
    ('Sevastopol',33.522,44.6166,GOT),('Simferopol',34.10,44.95,GOT),
    ('Kerch',36.467,45.356,GOT),('Batumi',41.6367,41.645,TUR),
    ('Kobuleti',41.776,41.821,TUR),('Keda',41.941,41.601,TUR),('Khulo',42.319,41.645,TUR),
    ('Sharur',44.971,39.55,TUR),('Nakhchivan',45.4122,39.2089,TUR),('Julfa',45.63,38.953,TUR),
    ('Poti',41.67,42.14,CAU),('Kutaisi',42.69,42.27,CAU),('Tbilisi',44.79,41.71,CAU),
    ('Astrakhan',48.04,46.35,CAU),('Yerevan',44.52,40.18,ARM),('Stepanakert',46.76,39.81,CAU),
    ('Baku',49.87,40.40,CAU),('Ganja',46.36,40.68,CAU),('Lankaran',48.85,38.75,CAU),
    ('Ardabil',48.30,38.25,IRN),('Tabriz',46.30,38.08,IRN),
    ('Uralsk',51.372,51.227,KAZ),('Atyrau',51.925,47.106,KAZ),
    ('Metz',6.175,49.120,REICH_WEST),('Strasbourg',7.750,48.570,REICH_WEST),
    ('Colmar',7.358,48.080,REICH_WEST),('Mulhouse',7.340,47.750,REICH_WEST),
    ('Ljubljana',14.507,46.058,ITA),('Rijeka',14.443,45.328,ITA),
    ('Zadar',15.232,44.120,ITA),('Sibenik',15.890,43.736,ITA),('Split',16.439,43.508,ITA),
    ('Maribor',15.645,46.554,REICH),('Zagreb',15.98,45.82,CRO),
    ('Skopje',21.43,42.00,BUL),('Sofia',23.32,42.70,BUL),
    ('Kavala',24.413,40.937,BUL),('Varna',27.9147,43.214,BUL),
]


def native_votes(source):
    reg = json.loads((source/'registration.json').read_text())
    gx, gy, gw, gh = 2330, 95, 1290, 780
    with np.load(source/'game-cells.npz') as data:
        ids = data['ids'][gy:gy+gh,gx:gx+gw]
        land = data['types'][gy:gy+gh,gx:gx+gw]==1
    prior = np.zeros(ids.shape,np.uint8)
    px,kx,py,ky = reg['poster']

    def draw(points, role):
        game = [((x-px)/kx+3000-gx,(y-py)/ky+310-gy) for x,y in points]
        cv2.fillPoly(prior,[np.rint(game).astype(np.int32)],role)

    draw([(2125,261),(2630,257),(2680,492),(2440,526),(2375,518),(2344,514),
          (2330,521),(2290,547),(2210,550),(2131,487),(2090,360)],FREE)
    draw(FINLAND,FIN)
    draw([(1995,385),(2057,392),(2096,388),(2110,391)]+OST_EAST+OST_SOUTH[1:]+
         [(2040,509),(2000,495),(1984,460)],OST)
    draw(MOS_NORTH+MOS_EAST[1:]+CAU_NORTH[::-1][1:]+[(2225,574)]+MOS_SOUTH[::-1][1:]+
         OST_EAST[::-1][1:],MOS)
    draw([(2062,503),(2070,506),(2078,500),(2087,504),(2098,501),(2108,497),
          (2118,495),(2128,496),(2138,498)]+MOS_SOUTH+[(2224,576),(2210,583),
          (2190,603),(2140,609),(2090,584),(2052,565),(2046,517)],UKR)
    draw([(1800,524),(1822,502),(1850,499),(1870,490),(1881,480),(1900,474),
          (1935,469),(1952,465),(1981,461),(2004,460)]+GER_EAST+GGN_WEST[1:]+
         [(2009,551),(1991,553),(1978,563),(1972,572),(1969,582),
          (1958,586),(1940,582),(1925,588),(1905,584),(1888,588),(1850,597),(1825,601),(1800,578)],REICH)
    draw(GGN_WEST+GGN_SOUTH_EAST[1:]+[(2053,503),(2044,504),(2036,500),(2026,502)],GGN)
    draw(ROM_BLUE,ROM)
    draw(HUN_BLUE,HUN)
    draw(SLO_BLUE,SLO)
    draw(GOT_BLUE,GOT)
    draw([(2210,583),(2224,576)]+CAU_NORTH[1:]+[(2318,572),(2323,579),(2323,591),
          (2329,603),(2320,611),(2328,625),(2349,647),(2351,678),(2340,713),
          (2332,725),(2185,725),(2193,655),(2200,601)],CAU)
    draw(TUR_BLUE,TUR)
    draw(ARM_BLUE,ARM)
    draw(TUR_NAKHCHIVAN,TUR)
    draw(IRAN_NORTHWEST,IRN)
    draw(REICH_WEST_BLUE,REICH_WEST)
    draw(ITALIAN_SLOVENIA,ITA)
    draw(ITALIAN_DALMATIA,ITA)
    draw(BUL_BLUE,BUL)

    populated = land & (prior>0)
    votes = np.bincount(ids[populated].astype(np.int64)*len(ROLE_NAMES)+prior[populated],
                        minlength=65536*len(ROLE_NAMES)).reshape(65536,len(ROLE_NAMES))
    samples = np.bincount(ids[land].ravel(),minlength=65536)
    role_by_province = np.argmax(votes,axis=1).astype(np.uint8)
    role_by_province[votes.sum(axis=1)<.46*samples] = NONE
    game = Proj('+proj=patterson +R=57.295779513')
    ax,bx,ay,by = reg['game']
    anchor_data = []
    for name,lon,lat,role in ANCHORS:
        x,y = game(lon,lat)
        x,y = round(ax+bx*x)-gx,round(ay+by*y)-gy
        if not land[y,x]:
            row,col = np.indices((7,7))
            dist = ((row-3)**2+(col-3)**2)
            nearby = land[y-3:y+4,x-3:x+4]
            r,c = np.unravel_index(np.argmin(np.where(nearby,dist,128)),(7,7))
            x,y = x+c-3,y+r-3
        province = int(ids[y,x])
        role_by_province[province] = role
        anchor_data.append(dict(city=name,lon=lon,lat=lat,province=province,role=ROLE_NAMES[role]))
    role_native = role_by_province[ids]
    role_native[~land] = 0
    near = distance_transform_edt(~land,return_distances=False,return_indices=True)
    return role_native[tuple(near)],(gx,gy),reg,anchor_data


def render(source, output=HERE):
    native, (gx,gy), reg, anchors = native_votes(source)
    transform = Transformer.from_crs('EPSG:4326',PROJECTION,always_xy=True)
    yy,xx = np.indices((H+SOUTH_EXTENSION,W),dtype='float32')
    lon,lat = transform.transform((xx-W/2)*METRES,(H/2-yy)*METRES,direction='INVERSE')
    game = Proj('+proj=patterson +R=57.295779513')
    px,py = game(lon,lat)
    ax,bx,ay,by = reg['game']
    raw = cv2.remap(native,(ax+bx*px-gx).astype('f4'),(ay+by*py-gy).astype('f4'),cv2.INTER_NEAREST)
    # Remove the projection's pixel stair without drawing the individual provinces.
    support = np.stack([cv2.GaussianBlur((raw==i).astype('float32'),(0,0),.77)
                        for i in sorted(set(raw.flat))],axis=-1)
    roles = np.asarray(sorted(set(raw.flat)),dtype='uint8')[support.argmax(axis=-1)]
    # Keep the published south-Caucasus window available to the review renderer,
    # which reconstructs the rest of its map independently.
    surveyed = (lon >= 40.1) & (lon <= 51.0) & (lat >= 37.8) & (lat <= 42.55)
    regional = np.where(surveyed & np.isin(roles, (TUR,CAU,ARM,IRN)), roles, 0)
    ys, xs = np.nonzero(regional)
    region = np.s_[ys.min():ys.max()+1, xs.min():xs.max()+1]
    np.savez_compressed(output/'south-caucasus-ownership.npz', owner=regional[region],
                        origin=np.array([xs.min(), ys.min()]), roles=ROLE_NAMES)
    with np.load(HERE/'tno-south-ownership.npz') as asset:
        south = asset['owner']
    local = np.asarray([NONE,MOS,CAU,FREE,KAZ,UKR],dtype='uint8')[south]
    # Explicit, established southern assignments resolve difficult Volga label overlaps.
    main = roles[:H]
    steep = (south>0)&(lon[:H]>=36.6)&(lat[:H]<=54.15)&~np.isin(main,(GOT,IRN))
    main[steep] = local[steep]

    for info in anchors:
        mx,my = transform.transform(info['lon'],info['lat'])
        x,y = round(mx/METRES+W/2),round(H/2-my/METRES)
        if 0<=x<W and 0<=y<roles.shape[0]:
            info['raster_role'] = ROLE_NAMES[roles[y,x]]
    np.savez_compressed(output/'tno-prewar-ownership.npz',owner=main,south_extension=roles[H:],roles=ROLE_NAMES)
    visual_colors = np.array([[10,23,30],[31,43,47],[73,73,78],[76,105,99],[82,95,112],
        [167,80,82],[85,101,114],[176,143,92],[152,102,113],[55,60,90],[89,142,129],
        [158,91,91],[129,104,117],[143,110,139],[170,120,140],[105,84,104],
        [137,139,138],[118,128,126],[140,97,117],[96,110,131],[59,63,95],[115,113,97],
        [108,122,140],[95,117,110],[119,102,129],[110,93,111],[31,43,47],[92,92,76]],dtype='uint8')
    Image.fromarray(visual_colors[main]).save(output/'qa-tno-prewar-source.png')
    info = dict(
        edition='Released Operation Deep Freeze, 1962 administrative baseline; 1975 film branch',
        political_map='https://www.reddit.com/r/TNOmod/comments/1hebsli/operation_deep_freeze_launches_december_22/',
        source_geometry='https://www.reddit.com/r/hoi4modding/comments/1hln7g1/how_to_copy_tnos_new_map_projection/',
        game_province_pack='https://drive.google.com/file/d/10F6EhCzJEeh6KT0R-t4vEwg3zVzvkeq6/view',
        latest_major_basis='https://www.reddit.com/r/TNOmod/comments/1y1dn9f/tno_patch_v1100c_the_modern_tordesillas/',
        romania_governorate='https://tno.wiki.gg/wiki/Transnistria_Governorate',
        gotenland='https://tno.wiki.gg/wiki/Gotenland',
        western_reich_role='REICH_WEST registers the independently traced Rhine edge and renders as REICH.',
        secondary_administrations='Peripheral anchors follow the same released political plate, '
                                  'including the Italian Adriatic coast and Bulgarian-controlled western Thrace.',

        projection=PROJECTION,shape=[H,W],south_extension_rows=SOUTH_EXTENSION,metres_per_pixel=METRES,roles=ROLE_NAMES,
        caucasus_southern_edge='Adjara, Nakhchivan, Armenia, and northwest Iran traced from the same political plate. '
                               'The review and main maps use the same registered south-Caucasus window.',
        method='Registered published political outlines to native province IDs by majority votes. '
               'Used the separately checked southern registration on the Don and Volga, and applied '
               'the film’s Russian reunification and post-1962 Gotenland. Blueprints and transitions '
               'between separately surveyed shapes are reconstructed. Individual province cells are hidden.',
        anchors=anchors,
    )
    (output/'tno-prewar-provenance.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    print('Province-registered roles:',len(set(roles.flat)))
    for info in anchors:
        if info.get('raster_role') != info['role']:
            print('Border sample', info['city'],info['province'],info.get('raster_role'),'expected',info['role'])

if __name__=='__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--source',type=Path,default=HERE / 'registration-source')
    args.add_argument('--output-dir',type=Path,default=HERE)
    options = args.parse_args()
    options.output_dir.mkdir(parents=True, exist_ok=True)
    render(options.source, options.output_dir)
