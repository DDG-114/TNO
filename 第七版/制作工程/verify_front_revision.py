"""Check ownership checkpoints, enclosure, and the new southern approach."""
import cv2
import numpy as np

import eastmap as e
import film6 as f
from front_motion import city_pixel


def verify():
    atlas = f.atlas()
    friendly = (e.FREE, e.MIL, e.UKA, e.POL, e.TEMP)
    german = (e.REICH, e.POL0, e.MOS, e.OST, e.UKR, e.GOT, e.CAU)
    dry = atlas.land > 115

    def owner(date, name):
        x, y = city_pixel(atlas, name)
        return int(atlas.control(date)[y, x])

    def linked(grid, first, second, roles):
        _, components = cv2.connectedComponents(np.uint8(np.isin(grid, roles) & dry), connectivity=8)
        x, y = city_pixel(atlas, first)
        u, v = city_pixel(atlas, second)
        return components[y, x] != 0 and components[y, x] == components[v, u]

    for name, role in {
        'gorky':e.FREE, 'moscow':e.MOS, 'vladimir':e.MOS, 'leningrad':e.MOS,
        'smolensk':e.OST, 'riga':e.OST, 'kyiv':e.UKR, 'odessa':e.ROM,
        'sevastopol':e.GOT, 'lviv':e.POL0, 'warsaw':e.POL0, 'katowice':e.REICH,
        'ratibor':e.REICH, 'batumi':e.TUR, 'astrakhan':e.CAU, 'uralsk':e.KAZ,
    }.items():
        assert owner('1975.02.18', name) == role, (name, role)
    assert owner('1975.04.08', 'uralsk') == e.KAZ
    assert owner('1975.05.01', 'uralsk') == e.KAZSSR
    assert not (atlas.control('1975.07.14') == e.MIL).any()
    for name, date in {
        'vladimir':'1975.08.02', 'kalinin':'1975.10.03', 'moscow':'1975.11.18',
        'tula':'1976.10.24', 'oryol':'1976.11.20', 'vyazma':'1976.12.04',
        'kursk':'1976.12.22', 'kharkiv':'1977.01.22', 'smolensk':'1977.02.03',
        'kyiv':'1977.03.28', 'donetsk':'1977.04.24', 'sevastopol':'1977.06.07',
        'lviv':'1977.06.20',
    }.items():
        assert owner(date, name) == e.MIL, (name, date)
        assert linked(atlas.control(date), 'gorky', name, friendly), (name, date)
    for date, city in [('1976.12.22','belgorod'),('1977.01.10','kharkiv'),
                       ('1977.03.18','kyiv'),('1977.05.21','sevastopol')]:
        assert owner(date, city) in german, (date, city)

    assert linked(atlas.control('1975.10.24'),'moscow','smolensk',german)
    assert not linked(atlas.control('1975.11.03'),'moscow','smolensk',german)
    for date, result in [('1976.06.10',True),('1976.06.17',False),('1976.08.25',False),('1976.09.04',True)]:
        assert owner(date, 'zubtsov') == e.MIL
        assert linked(atlas.control(date),'zubtsov','kalinin',friendly) == result, date
    for date, name, role in [('1977.08.12','olkusz',e.POL),('1977.08.21','katowice',e.TEMP),('1977.08.24','ratibor',e.TEMP),
                             ('1977.08.24','oppeln',e.REICH),('1977.09.23','ratibor',e.REICH),
                             ('1977.09.28','saratov',e.ANNEX),('1978.10.01','batumi',e.BATUM)]:
        assert owner(date, name) == role, (date, name)
    assert not (atlas.control('1978.10.01') == e.MIL).any()
    assert all(a.end <= b.start for a,b in zip(f.MOTIONS,f.MOTIONS[1:]))
    critical = {'1976.10.24','1976.11.20','1976.12.22','1977.01.22','1977.05.21','1977.08.24'}
    for motion in f.MOTIONS:
        if motion.target not in critical:
            continue
        before = atlas.control(motion.source)
        after = atlas.control(motion.target)
        extent = (before != after) & dry
        stages = [
            ((atlas.control(motion.target,p,motion.source) != before) & extent).sum()
            for p in (.25, .5, .75, .997)
        ]
        assert 0 < stages[0] < stages[1] < stages[2] < stages[3], (motion.target, stages)
        assert stages[3] / extent.sum() > .85, (motion.target, stages, extent.sum())
        for p in (.25, .5, .75):
            present = atlas.control(motion.target,p,motion.source)
            _, components = cv2.connectedComponents(np.uint8(np.isin(present,friendly) & dry), connectivity=8)
            anchors = np.unique(components[np.isin(before, friendly) & dry])
            advance = (present != before) & np.isin(present, friendly) & dry
            # Shoreline antialias pixels can be separated by water at display resolution.
            fragments = advance & ~np.isin(components, anchors)
            assert np.count_nonzero(fragments) < 12, (motion.target, p)
    for shot in f.SHOTS:
        f.fixed_panel(shot.index)
    assert sum(x.end-x.start for x in f.SHOTS) == f.BEATS[-1].end
    print(f'{len(f.SHOTS)} report layouts, city outcomes, continuous fronts and treaty states passed.')


if __name__ == '__main__':
    verify()
