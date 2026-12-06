"""Check the production inset at actual dispatch boundaries, including mixed news days."""
from bisect import bisect_right
from collections import Counter

from PIL import ImageChops

import film6 as film
from detail6 import CRISIS_DIPLOMACY, diplomatic
from north_atlantic import CUES, render


def compare(actual, expected, key):
    assert actual.size == expected.size == film.VIEW_SIZE, key
    assert ImageChops.difference(actual, expected).getbbox() is None, key


def verify():
    tracked = {beat.date: beat for beat in film.BEATS}
    assert len(CUES) == 19
    assert not (CUES.keys() & CRISIS_DIPLOMACY.keys())
    assert [index for date, index in CUES if date == '1977.08.26'] == [1]
    assert CUES['1977.02.12', 0].phase == 'present'
    assert CUES['1977.02.20', 1].phase == 'contact'
    assert CUES['1977.06.12', 2].phase == 'reinforced'
    assert CUES['1977.08.26', 1].phase == 'peak'
    assert CUES['1977.08.28', 2].phase == 'receding'
    assert CUES['1977.09.05', 1].phase == 'separate'
    assert CUES['1977.10.06', 0].phase == 'ended'
    # Frame-level comparison also exercises the actual 420x303 composition.
    for key in [*CUES, *CRISIS_DIPLOMACY, ('1977.08.26', 2)]:
        day, report = key
        start = film.REPORT_TIMES[day][report]
        beat = tracked[day]
        assert beat.start <= start < beat.end
        shot = film.SHOTS[bisect_right(film.SHOT_TIMES, start) - 1]
        assert (film.BEATS[shot.beat].date, shot.report) == key
        main = film.composition(shot, start)
        x, y = film.VIEW_XY
        inset = main.crop((x, y, x + film.VIEW_SIZE[0], y + film.VIEW_SIZE[1]))
        if key == (film.BELARUS_FINAL_HANDOVER, 0):
            compare(inset, film.belarus_settlement_view(), key)
        elif key in CUES:
            compare(inset, render(*key, progress=0), key)
        elif key in CRISIS_DIPLOMACY:
            compare(inset, diplomatic(*key), key)
        else:
            assert '帕兰加' in beat.reports[report]
            assert key in film.SECTOR_CROPS
            main = film.theater(shot.beat, start, film.motion_at(start))
            compare(inset, film.regional_view(main, day, report), key)
    previous = None
    for key in sorted(CUES):
        ready = render(*key, progress=1)
        if previous is not None:
            assert ImageChops.difference(previous, ready).getbbox(), key
        previous = ready
    print('Verified 18 sea charts, 11 political cutaways, and the Belarus and Palanga reports on production frames.')
    print('Sea chart states:', dict(Counter(c.phase for c in CUES.values())))


if __name__ == '__main__':
    verify()
