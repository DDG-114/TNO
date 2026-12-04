"""Exercise the composed map on the same clock that the viewer sees."""
from bisect import bisect_right
from datetime import date

import cv2
import numpy as np

import eastmap as e
import film6 as f
from front_motion import city_pixel


def verify():
    m = f.atlas()
    starts = [beat.start for beat in f.BEATS]
    by_day = {b.date: b.start for b in f.BEATS}

    def displayed(frame):
        return f.screen_control(bisect_right(starts, frame) - 1, frame)

    for i, beat in enumerate(f.BEATS):
        day = date.fromisoformat(beat.date.replace('.', '-'))
        assert f.date_at(i, beat.start) == day, beat.date
        if i > 0:
            assert f.date_at(i-1, beat.start-1) <= day
    for path in f.MOTION_TRACKS[1:]:
        for previous, following in zip(path, path[1:]):
            assert previous.end == following.start
            half = (following.start + following.end)//2
            assert 0 < following.progress(half) < 1, following

    cities = {
        '1975.12.03': ('astrakhan',),
        '1976.04.22': ('leningrad',),
        '1976.09.28': ('saratov',),
        '1976.10.07': ('rzhev',),
        '1976.10.16': ('pskov',),
        '1977.01.22': ('kharkiv', 'voronezh'),
        '1977.02.16': ('kamyshin',),
        '1977.04.24': ('donetsk',),
        '1977.05.30': ('elista',),
        '1977.06.14': ('paulusburg',),
        '1977.06.20': ('lviv',),
        '1976.12.15': ('narva',),
        '1977.02.27': ('tartu',),
    }
    for day, names in cities.items():
        from peripheral_north import NORTH_CITIES
        from peripheral_south import SOUTHERN_CITY_OUTCOMES
        from lower_volga import VOLGA_CITY_OUTCOMES
        key = ('north' if names[0] in NORTH_CITIES.get(day, ()) else
               'south' if names[0] in SOUTHERN_CITY_OUTCOMES.get(day, ()) else
               'volga' if names[0] in VOLGA_CITY_OUTCOMES else 'central')
        tick = f.TRACK_CUES[key][day]
        # Inspect both sides of the actual report (all overlapping sector tracks).
        for lead in (2 * f.FPS, 1, 0):
            owner = displayed(tick - lead)
            enemies = np.isin(owner, e.GERMAN_IDS) & (m.land > 115)
            _, groups, areas, _ = cv2.connectedComponentsWithStats(np.uint8(enemies), connectivity=8)
            for name in names:
                x, y = city_pixel(m, name)
                if lead:
                    assert enemies[y, x] and areas[groups[y,x], cv2.CC_STAT_AREA] > 500, (day,name,lead,owner[y,x],areas[groups[y,x],4])
                else:
                    assert owner[y, x] == e.MIL, (day,name,'report',owner[y,x])
    print('Screen clock, continuous overlapping tracks, and dated city changes verified on the composed map.')


if __name__ == '__main__':
    verify()
