"""Dated Lower Volga and Don control areas for the fictional campaign map."""

from heapq import heapify, heappop, heappush

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator


LATITUDES = (47.7, 48.2, 48.7, 49.25, 50.1, 50.85, 51.55, 52.35, 53.15, 54.15, 54.75)

# Each row defines a western edge and depth in kilometres at successive
# latitudes. Depth is measured from the actual prewar Union land boundary.
STAGES = {
    '1975.07.25': (
        (48.2, 46.6, 46.25, 46.38, 46.05, 46.76, 46.71, 46.93, 45.96, 47.6, 51),
        (0, 24, 33, 31, 53, 60, 62, 76, 62, 25, 0),
    ),
    '1976.03.15': (
        (48.2, 46.38, 46.12, 46.23, 45.96, 46.46, 46.19, 45.80, 44.75, 46.5, 51),
        (0, 31, 47, 59, 65, 93, 111, 150, 175, 59, 0),
    ),
    '1976.09.28': (
        (48.0, 46.26, 45.96, 46.04, 45.75, 45.70, 45.38, 44.72, 44.12, 45.9, 51),
        (0, 43, 60, 63, 80, 139, 193, 228, 212, 75, 0),
    ),
    '1977.02.16': (
        (46.70, 46.18, 45.12, 44.85, 44.38, 44.12, 44.52, 43.85, 43.36, 44.7, 51),
        (88, 94, 111, 142, 198, 255, 268, 282, 259, 121, 0),
    ),
    '1977.06.14': (
        (44.24, 43.65, 43.49, 43.45, 43.22, 42.95, 42.71, 42.39, 41.67, 43.1, 51),
        (270, 280, 280, 332, 351, 365, 390, 401, 371, 260, 0),
    ),
    '1977.07.13': (
        (40.2, 39.8, 39.3, 38.10, 37.88, 37.80, 37.82, 37.90, 39.1, 41.8, 51),
        (492, 510, 525, 574, 610, 632, 620, 598, 521, 305, 0),
    ),
}
VOLGA_DATES = tuple(STAGES)
VOLGA_CITY_OUTCOMES = {
    'saratov': ('1976.09.28', 46.0342, 51.5336),
    'kamyshin': ('1977.02.16', 45.405, 50.083),
    'paulusburg': ('1977.06.14', 44.5133, 48.708),
}


def connected_arrivals(arrival, origin, dry):
    """A change waits until its own time and a continuous approach are both ready."""
    available = (arrival < 1) & dry
    revised = arrival.copy()
    revised[available] = 1
    shore = cv2.dilate(origin.astype('uint8'), np.ones((3,3),dtype='uint8')) != 0
    rows, cols = np.nonzero(shore & available)
    revised[rows,cols] = arrival[rows,cols]
    queue = [(float(arrival[y,x]), int(y), int(x)) for y,x in zip(rows,cols)]
    heapify(queue)
    height, width = arrival.shape
    while queue:
        at, y, x = heappop(queue)
        if at > revised[y,x]:
            continue
        for yy in range(max(0,y-1),min(height,y+2)):
            for xx in range(max(0,x-1),min(width,x+2)):
                if available[yy,xx]:
                    ready = max(at, float(arrival[yy,xx]))
                    if ready < revised[yy,xx]:
                        revised[yy,xx] = ready
                        heappush(queue,(ready, yy, xx))
    return revised


def volga_stages(atlas, allied, occupied):
    """Return contiguous cumulative changes within the Moscow and Don districts."""
    dry = atlas.land > 64
    home = allied & dry
    valid = occupied & atlas.domains['rus'] & dry & ~home
    depth = cv2.distanceTransform(np.uint8(~home), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    depth *= atlas.metres / 1000
    survey_lat = np.clip(atlas.lat, LATITUDES[0], LATITUDES[-1])
    latitude = atlas.lat + .022 * np.sin(7.5 * atlas.lon + 3.9 * atlas.lat)
    longitude = atlas.lon + .032 * np.sin(7.2 * atlas.lat - 1.45 * atlas.lon)
    lower_don = np.interp(atlas.lon, [38, 39.45, 40.2, 41.55, 43.5, 45, 47.5],
                          [47.36, 47.49, 47.60, 47.52, 47.05, 46.80, 46.68])
    valid &= latitude >= lower_don
    masks = {}
    previous = np.zeros_like(home)
    for date, (west_limits, depths) in STAGES.items():
        edge = PchipInterpolator(LATITUDES, west_limits)(survey_lat)
        maximum = PchipInterpolator(LATITUDES, depths)(survey_lat)
        candidate = valid & (longitude >= edge) & (depth <= maximum)
        count, components = cv2.connectedComponents(np.uint8(home | previous | candidate), connectivity=8)
        linked = np.zeros(count, dtype=bool)
        linked[np.unique(components[home])] = True
        linked[0] = False
        previous = previous | (candidate & linked[components])
        masks[date] = previous
    return masks
