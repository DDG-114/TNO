"""Check Black Sea continuity, port dispatches and Caucasus treaty ownership on screen."""
from bisect import bisect_right

import cv2
import numpy as np

import eastmap as e
import film6 as f
from front_motion import city_pixel
from peripheral_south import BLACK_SEA_LANDING, BLACK_SEA_LINK, SOUTHERN_CITY_OUTCOMES


def verify():
    atlas = f.atlas()
    starts = tuple(b.start for b in f.BEATS)
    cues = f.TRACK_CUES['south']
    dry = atlas.land > 115
    landing = tuple(map(round, atlas.project(37.46, 44.82)))

    def screen(frame):
        return f.screen_control(bisect_right(starts, frame) - 1, frame)

    def at(grid, city):
        x, y = city_pixel(atlas, city)
        return grid[y, x]

    def components(owner):
        return cv2.connectedComponents(np.uint8(np.isin(owner, tuple(e.WAR_IDS)) & dry), connectivity=8)[1]

    for day, names in SOUTHERN_CITY_OUTCOMES.items():
        cue = cues[day]
        before = screen(cue-1)
        after = screen(cue)
        german = np.isin(before,e.GERMAN_IDS) & dry
        _, groups, areas, _ = cv2.connectedComponentsWithStats(np.uint8(german), connectivity=8)
        for name in names:
            assert at(before,name) in e.GERMAN_IDS, (day,name,'before')
            assert areas[at(groups,name),cv2.CC_STAT_AREA] > 500, (day,name,'unreported siege')
            assert at(after,name) == e.MIL, (day,name,'after')

    # The complete film may include north-coast changes on the same date.
    # Isolate the first visible landing using components on the actual film frame.
    frame = cues[BLACK_SEA_LANDING]
    x,y = landing
    assert screen(frame-1)[y,x] in e.GERMAN_IDS
    groups = components(screen(frame))
    shore = groups == groups[y,x]
    assert groups[y,x] and at(groups,'elista') != groups[y,x]
    assert 6 <= np.count_nonzero(shore) < 200
    assert (cv2.dilate(np.uint8(shore), np.ones((3,3),np.uint8)).astype(bool) & (atlas.land<115)).any()
    assert at(screen(frame),'novorossiysk') in e.GERMAN_IDS
    assert at(screen(frame),'rostov') in e.GERMAN_IDS

    joint = cues[BLACK_SEA_LINK]
    # The same two bodies of land can be sampled during the approach, one frame
    # before the third bulletin, and again as it reaches the screen.
    for moment in (cues['1977.07.19'], cues['1977.08.02'], joint-2*f.FPS, joint-1):
        group = components(screen(moment))
        assert at(group,'novorossiysk') and at(group,'novorossiysk') != at(group,'elista'), moment
    joined = components(screen(joint))
    assert at(joined,'novorossiysk') == at(joined,'elista') != 0

    states = atlas.sector_stages('south')
    prior = np.zeros_like(dry)
    for day, held in states.items():
        assert not np.any(prior & ~held), ('sector fell back without a dispatch',day)
        assert not np.any(held & ~dry), ('water coloured',day)
        assert not np.any(held & ~atlas.domains['rus']), ('south of agreed theatre',day)
        assert not np.any(held & ~np.isin(atlas.territory, (e.MOS,e.UKR,e.CAU,e.GOT))), day
        prior = held
    romanian = atlas.domains['rom'] & dry
    hungarian = atlas.domains['hun'] & dry
    accession = atlas.domains['ukr_accession'] & dry
    handover_tick = f.REPORT_TIMES[e.ROMANIAN_HANDOVER][0]
    check_ticks = {handover_tick - 1, f.BEATS[-1].end - 1}
    for beat in f.BEATS:
        check_ticks.update(f.REPORT_TIMES[beat.date])
        check_ticks.add((beat.start + beat.end) // 2)
    for tick in sorted(check_ticks):
        grid = screen(tick)
        expected = e.ROM if tick < handover_tick else e.UKSSR
        assert np.all(grid[romanian] == expected), ('Romanian treaty lands', tick)
        assert np.all(grid[hungarian] == e.HUN), ('Transcarpathia', tick)
        if tick >= f.REPORT_TIMES['1977.10.02'][0]:
            assert np.all(grid[accession] == e.UKSSR), ('Ukrainian accession', tick)
    before, after = screen(handover_tick - 1), screen(handover_tick)
    assert np.array_equal((before != after) & dry, romanian), 'Only the treaty lands change hands'
    for city in ('odessa','chernivtsi','izmail'):
        assert (at(before,city), at(after,city)) == (e.ROM, e.UKSSR), city
    assert at(after,'uzhhorod') == e.HUN
    x,y = map(round,atlas.project(28.8638,47.0105))
    assert before[y,x] == after[y,x] == e.ROM, 'Chișinău'
    final = atlas.control('1977.10.04')
    assert np.all(final[states['1977.08.30']] == e.ANNEX)
    homeland = (atlas.territory == e.CAU) & dry
    handover = f.REPORT_TIMES['1977.10.04'][2]
    ceasefire = screen(f.REPORT_TIMES['1977.09.05'][0])
    for tick in (f.REPORT_TIMES['1977.09.18'][2], f.REPORT_TIMES['1977.09.23'][2], handover-1):
        assert np.array_equal(screen(tick)[homeland], ceasefire[homeland]), ('premature handover', tick)
    for tick in (handover, f.REPORT_TIMES['1978.10.01'][0]):
        assert np.all(screen(tick)[homeland] == e.ANNEX), ('partial handover', tick)
    neighbors = dry & np.isin(atlas.territory, (e.ARM, e.TUR, e.IRN))
    assert np.array_equal(screen(handover)[neighbors], atlas.territory[neighbors])
    port_frame = f.REPORT_TIMES[e.BATUMI_HANDOVER][0]
    port = atlas.domains['batum'] & dry
    assert np.array_equal((screen(port_frame-1) != screen(port_frame)) & dry, port)
    assert at(screen(port_frame),'batumi') == e.BATUM
    for city in ('kobuleti', 'keda', 'nakhchivan'):
        assert all(at(screen(tick),city) == e.TUR for tick in (handover-1,handover,port_frame)), city
    extended = f.caucasus_atlas()
    district = (extended.territory == e.CAU) & (extended.land > 115)
    assert district.any() and not any(a.any() for a in (district[0], district[-1], district[:,0], district[:,-1]))
    assert np.all(extended.control('1977.10.04')[district] == e.ANNEX)
    extended_end = extended.control(e.BATUMI_HANDOVER)
    for city in ('kobuleti', 'keda', 'nakhchivan'):
        x,y=map(round,extended.project(*e.CITIES[city][1:3]))
        assert extended_end[y,x] == e.TUR, city
    for city,owner in (('tbilisi',e.ANNEX),('baku',e.ANNEX),('poti',e.ANNEX),('yerevan',e.ARM),
                       ('batumi',e.TUR),('krasnodar',e.ANNEX),
                       ('grozny',e.ANNEX),('sochi',e.ANNEX),('vladikavkaz',e.ANNEX)):
        assert at(final,city) == owner, ('settlement',city)
    x,y=map(round, atlas.project(37.317,44.89))
    assert atlas.control('1977.06.27')[y,x] in e.GERMAN_IDS
    assert final[y,x] == e.ANNEX and not atlas.domains['ukr'][y,x]
    print(f'Black Sea: {int(shore.sum())} dry pixels at first landing; detached until frame {joint-1}; '
          f'connected at frame {joint}; all ten dispatch cities, the mountain limit and the treaty verified.')


if __name__ == '__main__':
    verify()
