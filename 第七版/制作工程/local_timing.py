"""Local timing for the animated atlas. Values are fractions of a shot, not distances."""
from datetime import date

import numpy as np


# The first named area starts changing early in the shot; the second follows.
# The interpolation is deliberately broad so adjoining stretches stay connected.
CUES = {
    '1975.08.02': ((40.4,56.1),(39.9,57.3)),       # Vladimir before the Upper Volga
    '1975.10.03': ((35.9,56.85),(38.9,55.8)),      # Kalinin before the Moscow outskirts
    '1975.10.24': ((37.6,56.06),(37.1,55.57)),     # northern then southern outer districts
    '1976.07.10': ((35.1,56.04),(35.2,56.5)),      # two successive July withdrawals
    '1976.07.27': ((35.5,56.5),(35.65,56.15)),
    '1976.08.16': ((34.9,56.19),(35.35,55.95)),    # east and south recover separately
    '1976.08.25': ((34.75,55.96),(34.78,56.33)),
    '1976.12.22': ((36.2,52.2),(39.6,51.7)),
    '1977.01.22': ((37.7,51.25),(39.7,50.5)),
    '1977.03.18': ((31.4,50.7),(32.6,49.65)),      # eastern bank of the Dnieper
    '1977.03.28': ((30.9,50.45),(31.8,49.63)),
    '1977.04.24': ((36.8,48.8),(32.9,48.2)),
    '1977.05.21': ((33.92,45.87),(34.88,45.38)),
    '1977.06.20': ((26.5,49.0),(25.6,50.75)),
}


def editorial_delay(lon, lat, stamp, track):
    """Return a persistent, smoothly varying start delay on this piece of the map."""
    day = date.fromisoformat(stamp.replace('.', '-')).toordinal()
    phase = (day % 43) / 43 * 2 * np.pi
    # Stable geographic coordinates make this field identical in the inset and on
    # the main map, even when the changed-pixel bounding box shifts or resizes.
    wave = .5 + .25 * np.sin(lon * 1.22 + lat * .76 + phase)
    wave += .25 * np.cos(lat * 2.14 - lon * .29 - phase * .65)
    lag = wave
    if track == 'central' and stamp in CUES:
        early, late = CUES[stamp]
        aspect = np.cos(np.deg2rad((early[1] + late[1]) / 2))
        def distance(point):
            return np.hypot((lon - point[0]) * aspect, lat - point[1])
        d0, d1 = distance(early), distance(late)
        lag = .68 * d0 / np.maximum(d0 + d1, .01) + .32 * wave
    return np.asarray(.33 * lag**1.5, dtype='float32')


def stagger_wave(clocks, travel, reached, step, delay):
    """Connect each newly colored pixel to a neighbor whose turn came earlier."""

    # An entire subregion can wait briefly, then advance. Same-day endpoints and
    # city report locks are preserved. No color leaks across undrawn land.
    eta = delay + (1 - delay) * clocks
    # Use a breadth-first predecessor so a later start can never create an island.
    # Only the active ring needs reading at each depth.
    y, x = np.nonzero(reached)
    if not y.size:
        return
    rank = travel[y, x]
    order = np.argsort(rank, kind='stable')
    dates = np.bincount(rank, minlength=step+1).cumsum()
    arrived = np.full((travel.shape[0]+2,travel.shape[1]+2), 2., dtype='float32')
    for level in range(1, step+1):
        indices = order[dates[level-1]:dates[level]]
        yy, xx = y[indices]+1, x[indices]+1
        current = eta[yy-1,xx-1]
        if level > 1:
            neighbors = [arrived[yy+dy,xx+dx] for dy,dx in
                         ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1))]
            current = np.maximum(current, np.minimum.reduce(neighbors))
        arrived[yy,xx] = current
    clocks[y,x] = np.minimum(.991, arrived[y+1,x+1])
