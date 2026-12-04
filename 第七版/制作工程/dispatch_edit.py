"""Read-time allocation and exact map cues for a dated dispatch."""
import re

from eastmap import CITIES, POLISH_CITY_EVENTS
from lower_volga import VOLGA_CITY_OUTCOMES
from peripheral_north import NORTH_CITIES
from peripheral_south import SOUTHERN_CITY_OUTCOMES


def reading_seconds(report):
    length = len(re.sub(r'\s+', '', report))
    return max(4.5, 1.1 + length / 6.8)


def dispatch_frames(beat):
    weights = [reading_seconds(report) for report in beat.reports]
    if beat.date == '1975.07.19':
        weights = [3, 3, 4]
    total = sum(weights)
    used = 0
    frames = []
    for weight in weights:
        frames.append(beat.start + round((beat.end-beat.start) * used/total))
        used += weight
    return tuple(frames)


def track_cues(beats):
    cues = {s:{} for s in ('central','north','south','volga')}
    for b in beats:
        ticks = dispatch_frames(b)
        locations = {
            'north': tuple(CITIES[x][0] for x in NORTH_CITIES.get(b.date, ())),
            'south': tuple(CITIES[x][0] for x in SOUTHERN_CITY_OUTCOMES.get(b.date, ())),
            'volga': tuple(CITIES[x][0] for x, info in VOLGA_CITY_OUTCOMES.items() if info[0]==b.date),
            'central': ((CITIES[POLISH_CITY_EVENTS[b.date][0]][0],)
                        if b.date in POLISH_CITY_EVENTS else ()),
        }
        if b.date == '1975.10.14':
            locations['north'] = ('季赫温','列宁格勒')
        if b.date == '1977.06.14':
            locations['south'] = ('库马','北麓')
        if b.date == '1977.06.27':
            locations['south'] = ('北麓','塞瓦斯托波尔')
        if b.date == '1977.07.13':
            locations['south'] = ('登陆',)
        if b.date == '1977.08.30':
            locations['south'] = ('北麓','山麓','山脊')
        for region, names in locations.items():
            index = next((i for i, text in enumerate(b.reports) if any(name in text for name in names)),0)
            cues[region][b.date] = ticks[index]
    return cues
