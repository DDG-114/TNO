"""Regression checks for the dated map, using the same projected pixels as the film."""

import argparse

import cv2
import numpy as np

import eastmap as e
import film6 as f
from front_motion import city_pixel
from verify_full_front import verify as verify_existing


# These two west-facing views are ordinary sectors outside the explicit Moscow and Zubtsov sieges.
# Each window spans a dated map fault in the earlier draft. Measure the worst local
# jump over all neighboring latitude samples, so sliding a notch sideways still fails.
SECTORS = (
    ('Pskov', '1977.03.28', 24, 52, 55.75, 58.75),
    ('Western Ukraine', '1977.06.20', 20, 54, 48.25, 51.75),
)


def lateral_step(atlas, owner, west, east, south, north):
    """Largest east-west difference between forward edges half a latitude degree apart."""
    eligible = (atlas.land > 115) & np.isin(owner, tuple(e.WAR_IDS))
    eligible &= (atlas.lon > west) & (atlas.lon < east)
    samples = np.arange(south, north + .125, .25)
    front = []
    for lat in samples:
        belt = eligible & (np.abs(atlas.lat - lat) < .06)
        assert belt.any(), (west, east, lat)
        # A two-percent quantile ignores a few isolated shoreline or city pixels.
        front.append(np.percentile(atlas.lon[belt], 2))
    deltas = np.abs(np.array(front[2:]) - front[:-2])
    mid_latitudes = (samples[2:] + samples[:-2]) / 2
    distances = deltas * 111.32 * np.cos(np.deg2rad(mid_latitudes))
    return float(distances.max())


def isolated_ukrainian_land(atlas, owner):
    """Largest German interior island not joined to either landward theatre."""
    dry_german = np.isin(owner, e.GERMAN_IDS) & (atlas.land > 115)
    _, labels = cv2.connectedComponents(np.uint8(dry_german), connectivity=8)
    mainland = set()
    # Identify the principal German rear areas from the visible land, even
    # when the story has already transferred a former Baltic or Don port.
    west = (atlas.territory == e.REICH) & (atlas.lon < 16) & (atlas.lat > 48)
    south = (atlas.territory == e.CAU) & (atlas.lat < 42.6)
    for region in (west, south):
        rear = labels[region & dry_german]
        assert rear.size, 'No occupied land remains in the reference theatre'
        mainland.add(np.bincount(rear).argmax())
    interior = (atlas.lon >= 27) & (atlas.lon <= 36) & (atlas.lat >= 47) & (atlas.lat <= 51.5)
    interior &= atlas.domains['ukr'] & dry_german
    sizes = np.bincount(labels[interior & ~np.isin(labels, tuple(mainland))])
    return int(sizes.max(initial=0))


def don_reentrant(atlas, owner):
    """Measure an intervening enemy wedge east of the Kharkiv campaign.

    The January front turns south here. An east-west shift of the *outer* edge
    is therefore normal. Sample inland transects and measure only enemy land
    bracketed on both sides by at least 25 km of friendly land.
    """
    lons = np.arange(34.5, 50.01, .05)
    lats = np.arange(50, 53.51, .125)
    lon_grid, lat_grid = np.meshgrid(lons, lats)
    x, y = atlas.project(lon_grid, lat_grid)
    x, y = x.round().astype(int), y.round().astype(int)
    sample = owner[y, x]
    land = atlas.land[y, x] > 115
    max_km = 0.
    for row, lat in enumerate(lats):
        step_km = 111.32 * np.cos(np.deg2rad(lat)) * .05
        allied = np.isin(sample[row], tuple(e.WAR_IDS)) & land[row]
        enemies = np.isin(sample[row], e.GERMAN_IDS) & land[row]
        west_side = np.cumsum(allied) * step_km
        east_side = np.cumsum(allied[::-1])[::-1] * step_km
        enclosed = enemies & (west_side >= 25.) & (east_side >= 25.)
        # Ignore short river crossings. Count enemy land only, never water.
        groups = np.cumsum(allied)
        lengths = np.bincount(groups[enclosed]) * step_km
        max_km = max(max_km, lengths.max(initial=0.))
    return max_km


def dry_don_german_share(atlas, owner):
    area = ((atlas.lon >= 37.4) & (atlas.lon <= 47) &
            (atlas.lat >= 50) & (atlas.lat <= 53.4) & (atlas.land > 115))
    return float(np.isin(owner[area], e.GERMAN_IDS).mean())


def verify(measure_only=False):
    atlas = f.atlas()
    cues = {beat.date: (i, beat.start) for i, beat in enumerate(f.BEATS)}

    def on_screen(date):
        return f.screen_control(*cues[date])

    results = []
    for name, day, *bounds in SECTORS:
        value = lateral_step(atlas, on_screen(day), *bounds)
        results.append(value)
        print(f'{day} {name}: maximum adjacent forward-edge offset {value:.1f} km')
    wedge = don_reentrant(atlas, on_screen('1977.01.22'))
    print(f'1977.01.22 Middle Don: {wedge:.1f} km maximum German wedge between adjacent Soviet zones')
    pocket = isolated_ukrainian_land(atlas, on_screen('1977.06.20'))
    print(f'1977.06.20 Ukrainian interior: {pocket} isolated German land pixels')
    july_3 = dry_don_german_share(atlas, on_screen('1977.07.03'))
    july_13 = dry_don_german_share(atlas, on_screen('1977.07.13'))
    print(f'Don window, July 3 to 13: {100*july_3:.2f}% to {100*july_13:.2f}% German land')
    if measure_only:
        return

    # Visual regression limits apply only to the specified film crops at these dates.
    # The earlier draft produced 365 and 590 km at these two places.
    assert all(gap < limit for gap, limit in zip(results, (265, 390))), results
    # The remaining dip at the southern edge belongs to the February Kamyshin beat.
    # In January the intervening German zone must be less than half its original 576 km.
    assert wedge < 288, ('Unreported gap behind Middle Don front', wedge)
    assert pocket < 150, ('Unreported German pocket behind Lviv', pocket)
    for beat in f.BEATS:
        if '1977.01.22' <= beat.date <= '1977.07.03':
            isolated = isolated_ukrainian_land(atlas, on_screen(beat.date))
            assert isolated < 150, (beat.date, 'Unreported Ukrainian interior pocket', isolated)
    assert july_3 - july_13 < .10, ('Lower Don joins in the first campaign quarter', july_3, july_13)
    summer_days = ('1976.06.17', '1976.07.10', '1976.07.27', '1976.08.08',
                   '1976.08.16', '1976.08.25', '1976.09.04')
    west_of_kalinin = ((atlas.lon > 34.3) & (atlas.lon < 37.4) &
                       (atlas.lat > 55.6) & (atlas.lat < 56.8) & (atlas.land > 115))
    counts = [int(np.isin(on_screen(day)[west_of_kalinin],tuple(e.WAR_IDS)).sum())
              for day in summer_days]
    assert counts[0] > counts[1] > counts[2], ('July withdrawal', counts)
    assert all(a < b for a, b in zip(counts[2:], counts[3:])), ('August recovery', counts)
    print(f'1976 summer Zubtsov sector: {counts[0]} to {counts[2]} to {counts[-1]} Soviet land pixels')
    verify_existing()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--measure-only', action='store_true', help='Print pixel metrics without enforcing limits.')
    verify(parser.parse_args().measure_only)
