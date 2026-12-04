"""Verify union-border origins, independent movement, and armistice outcomes."""
import re

import cv2
import numpy as np

import eastmap as e
import film6 as f
from front_motion import city_pixel
from verify_front_revision import verify as verify_central


def verify():
    verify_central()
    atlas = f.atlas()
    draw_land = atlas.land > 115
    adjacencies = np.ones((3, 3), dtype='uint8')
    origin = atlas.territory
    for side, launch, enemies, route in (
        ('north', e.FREE, (e.MOS, e.OST, e.REICH), f.NORTH_MOTIONS),
        ('south', e.KAZ, (e.CAU,e.MOS,e.UKR,e.GOT), f.SOUTH_MOTIONS),
    ):
        prior = np.zeros_like(origin,dtype=bool)
        sector_start = (origin == launch) & draw_land
        for change in route:
            next_area = atlas.sector_control(side,change.target)
            delta = (next_area & ~prior) & draw_land
            assert delta.any() and not (prior & ~next_area).any(), (side,change.target)
            assert np.isin(origin[next_area],enemies).all(), (side,change.target)
            if side == 'north':
                prewar_reich = next_area & (origin == e.REICH)
                assert np.all(atlas.domains['baltic'][prewar_reich])
                assert not (next_area & atlas.domains['reich_1937']).any()
            available = (prior | sector_start | next_area) & draw_land
            _, islands = cv2.connectedComponents(np.uint8(available),connectivity=8)
            sources = sector_start | prior
            if side == 'south' and change.target == '1977.07.13':
                # The report introduces the one detached seaside component.
                x, y = map(round, atlas.project(37.46,44.82))
                sources[y,x] = True
            attached = np.unique(islands[sources])
            assert np.isin(islands[delta],attached).all(), (side,change.target)
            if not prior.any():
                assert np.any(cv2.dilate(np.uint8(sector_start),adjacencies) & delta), side
            sizes = [np.count_nonzero(atlas.sector_control(side,change.target,
                     (change.source,change.target,progress)) & delta)
                     for progress in (0,.25,.5,.75,.997,1)]
            assert all(a<b for a,b in zip(sizes[:4],sizes[1:])), (side,change.target,sizes)
            assert sizes[-1] == delta.sum() and sizes[-2] >= .94*sizes[-1], (side,change.target,sizes)
            prior = next_area
    assert not (atlas.control('1975.07.14') == e.MIL).any()
    assert f.MOTIONS[0].start == f.OPENING_BATTLE
    first = next(beat for beat in f.BEATS if beat.start==f.OPENING_BATTLE)
    for i,(track,open_fraction) in enumerate(((f.NORTH_MOTIONS,.30),(f.SOUTH_MOTIONS,.60)),1):
        motion=track[0]
        expected = first.start + round((first.end-first.start)*open_fraction)
        assert motion.start == expected
        assert f.motion_at(expected-1,i).progress(expected-1) == 0
        assert f.motion_at(expected+1,i).progress(expected+1) > 0

    for day, outcomes in {
        '1975.09.01': {'astrakhan':e.CAU},
        '1975.10.14': {'leningrad':e.MOS,'tikhvin':e.MIL,'moscow':e.MOS},
        '1975.12.03': {'astrakhan':e.MIL,'elista':e.CAU},
        '1976.04.22': {'leningrad':e.MIL},
        '1976.07.03': {'elista':e.CAU},
        '1976.10.16': {'pskov':e.MIL},
        '1977.05.30': {'elista':e.MIL},
        '1977.08.04': {'narva':e.MIL,'tartu':e.MIL,'tallinn':e.MIL,'liepaja':e.MIL},
        '1977.08.19': {'tallinn':e.MIL,'riga':e.MIL,'ventspils':e.MIL,'palanga':e.REICH},
        '1977.09.28': {'leningrad':e.ANNEX,'pskov':e.ANNEX,'tallinn':e.CLIENT,'astrakhan':e.MIL},
        '1977.10.04': {'astrakhan':e.ANNEX,'elista':e.ANNEX,'riga':e.LATVIAN_ADMIN,'batumi':e.TUR},
    }.items():
        owner = atlas.control(day)
        for city, expected in outcomes.items():
            x,y = city_pixel(atlas,city)
            assert owner[y,x] == expected, (day,city,expected)
    for beat in f.BEATS:
        neutral = np.isin(origin,(e.FIN,e.SWE,e.TUR)) & ~atlas.domains['batum']
        assert np.array_equal(origin[neutral],atlas.control(beat.date)[neutral]), beat.date
    manuscript = f.MANUSCRIPT.read_text()
    announced = re.search(r'(\d+) 个日期节点、(\d+) 条短战报', manuscript)
    assert announced, 'Review manuscript needs its declared date and report totals'
    expected_dates, expected_reports = map(int, announced.groups())
    assert len(f.BEATS) == expected_dates
    assert sum(len(b.reports) for b in f.BEATS) == expected_reports
    announced_shots = {(shot.beat, shot.report) for shot in f.SHOTS}
    expected_shots = {(i, j) for i, beat in enumerate(f.BEATS) for j in range(len(beat.reports))}
    assert announced_shots == expected_shots, expected_shots.symmetric_difference(announced_shots)
    print('Three dated movement tracks, union-border origins, and neutral jurisdictions passed.')


if __name__ == '__main__':
    verify()
