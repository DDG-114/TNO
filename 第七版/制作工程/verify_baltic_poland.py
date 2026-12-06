"""Check the city dates, mainland front, and negotiated transfers on the film clock."""
from bisect import bisect_right

import cv2
import numpy as np

import eastmap as e
import film6 as f
from front_motion import city_pixel
from peripheral_north import NORTH_CITIES


def verify():
    atlas = f.atlas()
    starts = tuple(b.start for b in f.BEATS)
    by_day = {b.date: b for b in f.BEATS}
    dry = atlas.land > 115

    def displayed(frame):
        return f.screen_control(bisect_right(starts, frame)-1, frame)

    def displayed_end(day):
        return displayed(by_day[day].end-1)

    checks = [('north', day, cities, e.MIL) for day, cities in NORTH_CITIES.items()]
    checks += [('central', day, (city,), owner)
               for day, (city, owner) in e.POLISH_CITY_EVENTS.items()]
    for sector, day, cities, expected in checks:
        tick = f.TRACK_CUES[sector][day]
        before, after = displayed(tick-1), displayed(tick)
        for city in cities:
            x, y = city_pixel(atlas, city)
            assert before[y,x] in e.GERMAN_IDS and after[y,x] == expected, (
                sector, day, city, tick, before[y,x], after[y,x])
    # A geographic strip can hold its ground while a different strip has
    # already changed. Compare two active strips halfway through the same shot.
    source, target = '1977.07.21', '1977.08.04'
    a = atlas.sector_control('north', source)
    b = atlas.sector_control('north', target)
    halfway = atlas.sector_control('north',target,(source,target,.5))
    gains = (b & ~a) & dry
    fractions = []
    for lat in (54.75,55.25,55.75,56.25,56.75,57.25,57.75):
        band = gains & (np.abs(atlas.lat-lat) < .23)
        if band.sum() >= 35:
            fractions.append(halfway[band].mean())
    assert max(fractions)-min(fractions) > .22, fractions

    baltic = atlas.domains
    final = displayed_end('1977.10.04')
    for key, role in [('est', e.CLIENT), ('lva', e.LATVIAN_ADMIN), ('ltu', e.LITHUANIAN_ADMIN)]:
        assert np.all(final[baltic[key] & dry] == role), key
    assert not (baltic['est'] & baltic['lva']).any() and not (baltic['lva'] & baltic['ltu']).any()
    belarus = baltic['blr'] & dry
    polish_settlement = baltic['pol'] & dry & ~belarus
    assert np.all(final[polish_settlement] == e.POL)
    german = (atlas.territory == e.REICH) & dry
    district = (atlas.territory == e.POL0) & ~baltic['ukr'] & dry
    assert np.array_equal(baltic['pol'] & dry, district)
    baltic_cue = f.REPORT_TIMES['1977.10.02'][1]
    for day in [beat.date for beat in f.BEATS if beat.date >= '1977.10.02']:
        state = displayed_end(day)
        direct = german if day < e.BELARUS_FINAL_HANDOVER else german & ~belarus
        assert np.all(state[direct] == e.REICH), ('German direct territory', day)
        assert np.array_equal((state == e.POL) & dry, polish_settlement), ('Polish settlement', day)
    x,y = city_pixel(atlas, 'palanga')
    assert displayed(baltic_cue-1)[y,x] == e.MIL and displayed(baltic_cue)[y,x] == e.REICH
    x,y = city_pixel(atlas, 'brest')
    handover = f.REPORT_TIMES['1977.09.23'][1]
    assert displayed(handover-1)[y,x] == displayed(handover)[y,x] == e.POL0
    assert np.array_equal((displayed(handover) == e.POL) & dry, polish_settlement)
    for day in e.POLISH_CITY_EVENTS:
        assert not np.any((displayed_end(day) == e.POL) & dry & ~district), day
    x,y = city_pixel(atlas, 'lviv')
    assert final[y,x] == e.UKSSR
    for city in ('ratibor','katowice'):
        x,y = city_pixel(atlas, city)
        withdrawal = f.REPORT_TIMES['1977.09.23'][0]
        assert displayed(withdrawal-1)[y,x] == e.TEMP and displayed(withdrawal)[y,x] == e.REICH
    for place, coords, expected in (
        ('Brest',(23.685,52.098),e.POL0), ('Grodno',(23.829,53.678),e.REICH),
        ('Koenigsberg',(20.508,54.711),e.REICH), ('Stettin',(14.553,53.428),e.REICH),
        ('Breslau',(17.031,51.108),e.REICH),
    ):
        x, y = map(round, atlas.project(*coords))
        assert final[y, x] == expected, place
    east_tick = f.REPORT_TIMES[e.BELARUS_HANDOVER][1]
    for city in ('vitebsk', 'orsha'):
        x, y = city_pixel(atlas, city)
        assert displayed(east_tick-1)[y,x] == e.OST
        assert displayed(east_tick)[y,x] == e.CLIENT
    final_tick = f.REPORT_TIMES[e.BELARUS_FINAL_HANDOVER][0]
    before, after = displayed(final_tick-1), displayed(final_tick)
    assert np.array_equal((before != after) & dry, belarus & (before != e.CLIENT))
    assert np.all(after[belarus] == e.CLIENT)
    for city, former in (('minsk', e.OST), ('brest', e.POL0), ('grodno', e.REICH)):
        x, y = city_pixel(atlas, city)
        assert (before[y,x], after[y,x]) == (former, e.CLIENT), city
    for day, city, expected in (
        ('1977.08.31','saaremaa',e.OST), ('1977.08.31','hiiumaa',e.OST),
        ('1977.08.31','klaipeda',e.REICH), ('1977.09.05','gdansk',e.REICH),
        ('1977.09.23','gdansk',e.REICH), ('1977.09.23','ratibor',e.REICH),
        ('1977.09.28','saaremaa',e.CLIENT), ('1977.09.28','riga',e.MIL),
        ('1977.09.30','riga',e.LATVIAN_ADMIN), ('1977.09.30','kaunas',e.MIL),
        ('1977.09.30','klaipeda',e.REICH), ('1977.10.02','klaipeda',e.REICH),
    ):
        x, y = city_pixel(atlas, city)
        assert displayed_end(day)[y,x] == expected, (day,city,expected)
    for day in e.POLISH_CITY_EVENTS:
        control = displayed_end(day)
        _, _, sizes, _ = cv2.connectedComponentsWithStats(np.uint8((control==e.POL)&dry))
        areas = sorted(sizes[1:,cv2.CC_STAT_AREA],reverse=True)
        assert max(areas[1:],default=0) < 20, (day,areas[:4])
    print('Baltic and Polish city frames, coastal enclaves, and both Belarus transfers verified.')


if __name__ == '__main__':
    verify()
