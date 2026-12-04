"""Check Lower Volga action against the existing three-front chronology."""
import cv2
import numpy as np

import eastmap as e
import film6 as f
from front_motion import city_pixel
from lower_volga import VOLGA_CITY_OUTCOMES
from verify_three_fronts import verify as verify_three_fronts


def verify():
    verify_three_fronts()
    m = f.atlas()
    land = m.land > 115
    directions = np.ones((3, 3), dtype='uint8')
    allied = (e.FREE, e.MIL, e.KAZSSR, e.UKA, e.POL, e.TEMP)
    initial = m.sector_control('volga', '1975.07.25') & land
    for republic in (e.FREE,e.KAZ):
        border = cv2.dilate(np.uint8((m.territory==republic)&land),directions)
        assert (border & initial).any(), republic
    for motion in f.VOLGA_MOTIONS:
        before = m.sector_control('volga',motion.source)
        after = m.sector_control('volga',motion.target)
        growth = (after & ~before) & land
        assert np.isin(m.territory[after],(e.MOS,e.UKR)).all(), motion.target
        ratios = [np.count_nonzero(
            m.sector_control('volga',motion.target,(motion.source,motion.target,p)) & growth
        ) for p in (.25,.5,.75,.997)]
        assert ratios[0] < ratios[1] < ratios[2] < ratios[3], (motion.target,ratios)
        assert ratios[3] >= .97*growth.sum(), (motion.target,ratios,growth.sum())
    for city,(date,*_) in VOLGA_CITY_OUTCOMES.items():
        x,y=city_pixel(m,city)
        movement=next(motion for motion in f.VOLGA_MOTIONS if motion.target==date)
        assert not m.sector_control('volga',date,(movement.source,date,.999))[y,x], city
        assert m.control(date)[y,x]==e.MIL, (city,date)
        assert m.control('1977.09.28')[y,x]==e.ANNEX, city
    july = m.control('1977.07.13')
    # Check the completed map, since the eastern and western animation layers
    # overlap. A broad path via the original Soviet hinterland is outside this window.
    don_window = (m.lon > 35.5) & (m.lon < 46.7) & (m.lat > 48.7) & (m.lat < 52.5)
    for date in ('1977.02.27', '1977.07.08', '1977.07.13'):
        active = np.isin(m.control(date),allied) & don_window & land
        _, groups = cv2.connectedComponents(np.uint8(active), connectivity=8)
        joined = []
        for city in ('kharkiv','voronezh','saratov'):
            x,y = city_pixel(m,city)
            joined.append(groups[y,x])
        assert joined[0] and len(set(joined)) == 1, (date, 'Don and Ukraine land contact', joined)
    july_before = m.control('1977.07.08')
    july_gains = np.isin(july, allied) & ~np.isin(july_before, allied) & land
    assert july_gains.any(), 'Lower Don line settles on July 13'
    x,y=city_pixel(m,'voronezh')
    assert m.control('1977.01.10')[y,x] in e.GERMAN_IDS
    assert m.control('1977.01.22')[y,x] == e.MIL
    assert np.all([m.control(day)[y,x] == e.MIL for day in ('1977.02.16','1977.06.14','1977.07.13')])
    x,y=city_pixel(m,'rostov')
    assert july[y,x] in e.GERMAN_IDS
    _, german = cv2.connectedComponents(np.uint8(np.isin(july,e.GERMAN_IDS)&land),connectivity=8)
    still_connected = (german==german[y,x]) & (july==e.CAU) & (m.lat<45)
    assert german[y,x] and still_connected.any()
    for stamp in ('1975.07.14','1976.09.28','1977.07.13'):
        owner = m.control(stamp)
        combat = m._combat_contact(owner,np.isin(owner,e.WAR_IDS))
        assert np.isin(owner[combat!=0],(*e.WAR_IDS,*e.GERMAN_IDS)).all()
    print('Lower Volga stages, city timestamps, and opposing contact verified.')


if __name__ == '__main__':
    verify()
