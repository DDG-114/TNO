"""Fictional, province-clipped Caucasus front stages for Volga Echo."""
from __future__ import annotations

from heapq import heappop, heappush

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

INITIAL_DATES = ('1975.07.19', '1975.09.01', '1975.12.03', '1976.07.03', '1977.05.30')
SOUTHERN_CITY_OUTCOMES = {'1975.12.03': ('astrakhan',), '1977.05.30': ('elista',)}

# Geographic regions for the film's dated changes, in lon/lat. The historical
# atlas still controls land, starting ownership and all neighboring borders.
_DELTA_EAST = (
    (48.25, 47.31), (48.90, 47.47), (49.52, 47.32), (49.63, 46.85),
    (49.51, 46.32), (49.06, 46.02), (48.65, 45.94), (48.43, 46.14),
    (48.29, 46.46), (48.35, 46.73), (48.21, 46.99),
)
_LOWER_VOLGA = (
    (47.03, 47.84), (47.89, 47.99), (48.51, 47.92), (49.21, 47.76),
    (49.71, 47.43), (49.83, 46.80), (49.67, 46.32), (49.21, 46.07),
    (48.68, 45.81), (48.23, 45.76), (47.85, 45.90), (47.48, 46.04),
    (47.22, 46.29), (47.28, 46.56), (47.04, 46.79), (46.97, 47.27),
)
_EAST_KALMYKIA = (
    (45.64, 47.42), (46.29, 47.59), (47.03, 47.64), (47.93, 47.57),
    (48.14, 46.85), (48.22, 46.11), (47.72, 45.78), (47.15, 45.52),
    (46.63, 45.45), (46.41, 45.66), (46.03, 45.70), (45.82, 45.96),
    (45.35, 46.34), (45.52, 46.70), (45.38, 47.10),
)
_ELISTA_SECTOR = (
    (43.96, 47.20), (44.42, 47.44), (45.09, 47.56), (45.68, 47.47),
    (46.19, 47.38), (47.24, 47.36), (47.50, 46.69), (47.65, 45.71),
    (47.21, 45.31), (46.74, 45.07), (46.22, 45.06), (45.95, 45.18),
    (45.46, 45.24), (45.14, 45.46), (44.74, 45.53), (44.58, 45.74),
    (44.20, 45.85), (43.92, 46.10), (43.99, 46.36), (43.68, 46.56),
    (43.85, 46.79), (43.73, 47.02),
)



BLACK_SEA_LANDING = '1977.07.13'
BLACK_SEA_LINK = '1977.08.12'
# The harbour and foothill labels are keyed to reports, rather than to the
# moment a nearby rural patch first changes colour.
SOUTHERN_CITY_OUTCOMES.update({
    '1977.07.19': ('novorossiysk',),
    '1977.07.25': ('stavropol',),
    '1977.08.02': ('rostov',),
    '1977.08.12': ('krasnodar',),
    '1977.08.19': ('grozny', 'tuapse'),
    '1977.08.24': ('sochi',),
    '1977.08.30': ('vladikavkaz',),
})

# Each outline describes the two visible sides of a single irregular inland
# front in this fictional map. Small changes are distributed over adjacent
# sections; rivers, the national baseline and the shoreline stay intact.
WEST_LAT = (42., 43.0, 43.65, 44.25, 45.05, 46.0, 46.65, 47.25, 47.85, 48.65, 49.3)
SOUTH_LON = (36., 37.6, 39., 40.1, 41.9, 43.2, 44.65, 45.7, 47.45, 49.)
INLAND = {
    '1976.10.16': ((49,48.8,48.6,48.2,46.65,45.4,45.2,45.95,47.5,48.3,49), (49,49,49,49,48,46.75,45.65,45.35,45.18,45.32)),
    '1977.02.16': ((49,48.8,48.3,47.7,46.1,45.0,44.85,45.45,46.7,48.0,48.7), (49,49,49,49,47.18,46.28,45.45,45.08,44.95,45.1)),
    '1977.06.14': ((49,48.0,47.5,46.45,44.3,43.35,43.22,43.54,44.55,45.6,46), (49,49,48.8,48.3,46.35,45.55,44.88,44.53,44.50,44.65)),
    '1977.06.27': ((49,48.0,47.1,45.85,43.45,42.56,42.62,42.94,43.70,44.8,45.6), (49,49,48.4,47.7,45.85,45.08,44.62,44.23,44.40,44.62)),
    '1977.07.13': ((49,47.75,46.28,44.1,42.84,41.75,41.32,41.68,42.02,43.1,44.10), (49,49,48.05,46.6,45.5,44.71,44.28,43.94,43.85,44.05)),
    '1977.07.19': ((49,47.45,46.15,43.7,42.24,41.41,40.92,40.97,41.5,42.7,43.42), (49,49,47.40,46.20,45.30,44.54,44.20,43.72,43.63,43.74)),
    '1977.07.25': ((49,47.2,45.55,42.90,41.65,40.65,40.05,40.02,40.94,41.95,42.80), (49,48.8,47.12,45.96,44.70,44.40,43.98,43.60,43.51,43.60)),
    '1977.08.02': ((48,46.7,44.8,42.25,40.42,39.40,39.49,39.34,39.57,40.34,40.93), (49,48.40,46.25,45.26,44.50,43.96,43.70,43.53,43.40,43.36)),
    '1977.08.12': ((47.4,46.2,44.6,40.73,38.88,38.55,37.65,36.25,36.25,36.40,36.55), (45.48,45.33,44.94,44.91,44.15,43.73,43.48,43.45,43.17,43.15)),
    '1977.08.19': ((46.8,45.50,43.15,40.35,38.20,37.55,37.32,37.35,37.38,37.86,38.2), (46.63,45.72,44.65,44.48,43.67,43.48,43.35,43.14,42.95,42.86)),
    '1977.08.24': ((45.9,45.10,42.2,39.8,37.61,36.90,36.58,36.98,36.82,37.05,37.34), (46.40,45.30,44.35,44.17,43.51,43.33,43.13,42.98,42.70,42.45)),
    '1977.08.30': ((41,39.1,37.65,36.36,36.25,36.24,36.22,36.2,36.2,36.2,36.2), (44.63,44.2,43.55,43.12,42.72,42.55,42.48,42.10,41.80,41.78)),
}
SOUTHERN_DATES = tuple(sorted(set(INITIAL_DATES) | set(INLAND)))

# Successive map outlines for the detached coastal control area. These are
# clip masks for the film. Towns, dry land and their dates are tested below
# the resolution of the right-hand enlargement.
COAST = {
    '1977.07.13': ((37.39,44.73),(37.42,44.84),(37.52,44.86),(37.58,44.80),(37.56,44.72),(37.46,44.69)),
    '1977.07.19': ((37.30,44.76),(37.33,44.91),(37.55,44.98),(37.77,44.87),(37.88,44.75),(37.93,44.62),(37.75,44.58),(37.48,44.65)),
    '1977.07.25': ((37.25,44.78),(37.28,44.98),(37.62,45.09),(37.91,45.06),(38.29,44.82),(38.63,44.57),(38.72,44.36),(38.45,44.34),(37.76,44.53)),
    '1977.08.02': ((37.1,44.79),(37.17,45.11),(37.66,45.15),(37.98,45.17),(38.34,44.95),(38.71,44.70),(38.92,44.45),(39.03,44.26),(39.00,44.17),(38.75,44.20),(38.10,44.42)),
    '1977.08.12': ((37.02,44.80),(37.06,45.05),(37.22,45.17),(37.62,45.29),(37.97,45.29),(38.30,45.21),(38.50,45.24),(38.75,45.22),(38.89,45.10),(39.14,45.09),(39.10,44.75),(39.27,44.52),(39.19,44.27),(39.06,44.16),(38.89,44.13),(37.82,44.38)),
    '1977.08.19': ((36.57,44.95),(36.68,45.34),(37.44,45.49),(38.05,45.51),(38.76,45.28),(39.47,45.09),(39.81,44.76),(39.71,44.42),(39.37,44.11),(39.32,43.95),(39.13,43.88),(38.9,44.0)),
    '1977.08.24': ((36.45,44.94),(36.71,45.40),(37.54,45.49),(38.85,45.54),(39.81,45.1),(40.43,44.68),(40.15,44.24),(40.02,43.85),(39.90,43.54),(39.73,43.47),(39.49,43.56),(38.95,43.90)),
    '1977.08.30': ((36.36,44.83),(36.51,45.51),(37.42,45.67),(38.65,45.67),(39.81,45.19),(40.73,44.78),(41.08,43.82),(40.27,43.43),(39.99,43.33),(39.42,43.42)),
}


def inland_stage(atlas, day):
    west, south = INLAND[day]
    # Stay within the northern side of the Caucasus and the lower Don scene.
    # The Russian geographic mask supplies the rugged southern contour.
    lon, lat = atlas.lon, atlas.lat
    west_edge = PchipInterpolator(WEST_LAT, west)(np.clip(lat, WEST_LAT[0], WEST_LAT[-1]))
    south_edge = PchipInterpolator(SOUTH_LON, south)(np.clip(lon, SOUTH_LON[0], SOUTH_LON[-1]))
    bend = .038*np.sin(lon*8.3+lat*4.) + .028*np.sin(lat*11.6-lon*2.1)
    return (lon + bend >= west_edge) & (lat + bend >= south_edge)


def linkup_seam(atlas, before, target, region, mainland):
    """Last strip between the coastal and inland colours on the reunion date."""
    current = (before | mainland) & (atlas.land > 115)
    _, groups = cv2.connectedComponents(np.uint8(current), connectivity=8)
    x, y = map(round, atlas.project(37.768,44.723))
    label = groups[y,x]
    if label == 0:
        raise ValueError('The July coastal zone must exist before the August junction')
    coast = groups == label
    east_x,east_y = map(round,atlas.project(44.257,46.309))
    land = groups == groups[east_y,east_x]
    assert not np.any(coast & land), 'The landing must still be isolated before August 12'
    dist_coast = cv2.distanceTransform(np.uint8(~coast), cv2.DIST_L2, 5)
    dist_land = cv2.distanceTransform(np.uint8(~land), cv2.DIST_L2, 5)
    # The junction is at the Krasnodar end of the landing sector. The former
    # broader August outline caught a second, disconnected patch beside Kerch.
    # A small bend keeps the remaining gap from drawing a straight map seam.
    bend = 3 * np.sin((atlas.lon-38.3)*12 - (atlas.lat-45.1)*3)
    half = np.uint8(dist_coast + bend <= dist_land)
    return ((cv2.morphologyEx(half, cv2.MORPH_GRADIENT, np.ones((3,3),np.uint8)) != 0)
            & target & ~before)[region]


def connected_link_arrival(atlas, before, target, region, mainland, arrival):
    """Keep each dated advance linked to a settled dry-land component."""
    dry = atlas.land[region] > 115
    origin = (before[region] | mainland[region]) & dry
    advancing = target[region] & dry & ~origin & (arrival < 1)
    neighbors = np.ones((3,3),np.uint8)
    adjacent = advancing & (cv2.dilate(np.uint8(origin), neighbors) != 0)
    rows, columns = np.nonzero(adjacent)
    revised = arrival.copy()
    revised[advancing] = 1.
    revised[adjacent] = arrival[adjacent]
    queue = []
    for y, x in zip(rows, columns):
        heappush(queue, (float(revised[y,x]), int(y), int(x)))
    height, width = arrival.shape
    while queue:
        eta, y, x = heappop(queue)
        if eta != revised[y,x]:
            continue
        for yy in range(max(0,y-1), min(height,y+2)):
            for xx in range(max(0,x-1), min(width,x+2)):
                if not advancing[yy,xx]:
                    continue
                reached = max(eta, float(arrival[yy,xx]))
                if reached < revised[yy,xx]:
                    revised[yy,xx] = reached
                    heappush(queue, (reached, yy, xx))
    return revised


def _reachable_extension(origin, candidate):
    """Keep the colored parts adjacent to the already reached region."""
    available = np.uint8(origin | candidate)
    size, groups = cv2.connectedComponents(available, connectivity=8)
    linked = np.zeros(size, dtype=bool)
    linked[np.unique(groups[origin])] = True
    linked[0] = False
    return candidate & linked[groups]


def southern_stages(atlas, allied, occupied, extended):
    """Return the cumulative land masks keyed by their settled dispatch dates.

    Allied is the opening Soviet/Kazakh union mask; occupied is the original
    Caucasus RK. Actual existing atlas ownership and land determine the edges.
    """
    dry = atlas.land > 115
    source = np.asarray(allied, dtype=bool) & dry
    eligible = np.asarray(occupied, dtype=bool) & atlas.domains['rus'] & dry & ~source

    eastern_window = (atlas.lon > 47.85) & (atlas.lat > 46.43) & (atlas.lat < 47.46)
    distance = cv2.distanceTransform(np.uint8(~source), cv2.DIST_L2, 5) * atlas.metres / 1000
    opening = eastern_window & (distance <= 18)
    regions = (opening, *(atlas._shape(polygon, .7) for polygon in (
        _DELTA_EAST, _LOWER_VOLGA, _EAST_KALMYKIA, _ELISTA_SECTOR
    )))

    # Reserve the German port and the inland side separately until the
    # recorded meeting date. The first sea landing is the only new component.
    initial = dict(zip(INITIAL_DATES, regions, strict=True))
    stages = {}
    held = np.zeros_like(source)
    coastal = np.zeros_like(source)
    landscape = atlas.domains['rus'] & ~atlas.domains['ukr'] & dry & np.asarray(extended, dtype=bool)
    landscape &= (atlas.lon > 36.0) & (atlas.lon < 50.) & (atlas.lat < 49.35)
    for day in SOUTHERN_DATES:
        if day in initial:
            held |= _reachable_extension(source | held, initial[day] & eligible)
        if day in INLAND:
            inland = inland_stage(atlas,day) & landscape
            held |= _reachable_extension(source | held, inland)
        if day in COAST:
            outline = atlas._shape(COAST[day], .40) & landscape
            if day == BLACK_SEA_LANDING:
                _, parts = cv2.connectedComponents(np.uint8(outline), connectivity=8)
                x,y = map(round,atlas.project(37.46,44.82))
                label = parts[y,x]
                if not label:
                    raise ValueError('Landing mark must be on dry coastline')
                coastal = parts == label
            else:
                coastal |= _reachable_extension(coastal, outline)
        stages[day] = (held | coastal).copy()
    return stages
