"""Dated control areas for the fictional campaign, in the fixed atlas projection."""
from functools import lru_cache

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

DRY = 100
JOIN = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
ADJACENT = np.ones((3, 3), dtype='uint8')


def profile(axis, positions, values):
    """Interpolate a geographic limit without corners at the survey points."""
    return PchipInterpolator(positions, values)(np.clip(axis, positions[0], positions[-1]))


def joined_area(source, candidate, land):
    """Keep new land reached from a pre-existing friendly side."""
    dry = land > DRY
    field = np.uint8((source | candidate) & dry)
    count, components = cv2.connectedComponents(field, connectivity=8)
    linked = np.zeros(count, dtype=bool)
    linked[np.unique(components[source & dry])] = True
    linked[0] = False
    return candidate & (linked[components] | ~dry)


# Each row describes the western limit of the advance, from the lower Oka
# to the upper Volga. Clipping by depth tapers both ends into the old front.
MOSCOW_LATITUDES = (53.45, 54.18, 54.75, 55.26, 55.76, 56.18, 56.86, 57.52, 58.12)
MOSCOW_LIMITS = {
    '1975.07.19': (48.0, 45.4, 44.1, 42.48, 41.10, 40.63, 40.11, 39.83, 39.1),
    '1975.08.02': (48.0, 45.4, 43.7, 42.08, 40.65, 40.12, 39.83, 39.48, 39.1),
    '1975.08.23': (48.0, 45.2, 43.36, 41.46, 39.78, 39.15, 38.05, 38.50, 38.7),
    '1975.09.10': (48.0, 45.2, 43.36, 41.46, 39.78, 39.34, 38.58, 38.64, 38.7),
    '1975.10.03': (48.0, 45.0, 42.70, 40.55, 39.02, 37.98, 35.65, 37.12, 38.27),
    '1975.10.14': (48.0, 44.7, 42.25, 39.94, 38.46, 37.72, 35.62, 36.94, 38.17),
    '1975.10.24': (48.0, 44.3, 41.66, 38.44, 37.95, 37.05, 35.50, 36.75, 38.05),
    '1975.11.03': (48.0, 44.15, 41.26, 37.93, 36.98, 36.95, 35.42, 36.66, 37.98),
    '1975.11.07': (48.0, 44.15, 41.26, 37.93, 36.98, 36.95, 35.42, 36.66, 37.98),
    '1975.11.18': (48.0, 44.15, 41.26, 37.93, 36.98, 36.95, 35.42, 36.66, 37.98),
    '1975.11.26': (48.0, 44.15, 41.26, 37.93, 36.98, 36.95, 35.42, 36.66, 37.98),
    '1975.12.08': (48.0, 44.15, 40.80, 37.10, 35.97, 34.79, 35.35, 36.51, 37.88),
    '1975.12.22': (48.0, 44.15, 40.65, 36.75, 35.68, 34.50, 35.24, 36.46, 37.82),
    '1976.05.25': (48.0, 44.15, 40.65, 36.75, 35.75, 34.50, 35.27, 36.46, 37.82),
    '1976.06.02': (48.0, 44.15, 40.65, 36.75, 35.86, 34.53, 35.35, 36.46, 37.82),
    '1976.06.10': (48.0, 44.15, 40.65, 36.75, 35.93, 34.91, 35.43, 36.46, 37.82),
    '1976.06.17': (48.0, 44.15, 40.65, 36.75, 36.04, 35.13, 35.48, 36.46, 37.82),
    '1976.07.10': (48.0, 44.15, 40.65, 36.92, 36.29, 35.47, 35.66, 36.55, 37.82),
    '1976.07.27': (48.0, 44.15, 40.65, 37.04, 36.43, 35.69, 35.83, 36.62, 37.82),
    '1976.08.08': (48.0, 44.15, 40.65, 36.96, 36.30, 35.53, 35.73, 36.55, 37.82),
    '1976.08.16': (48.0, 44.15, 40.65, 36.75, 35.89, 34.81, 35.42, 36.46, 37.82),
    '1976.08.25': (48.0, 44.15, 40.65, 36.75, 35.75, 34.67, 35.37, 36.46, 37.82),
    '1976.09.04': (48.0, 44.15, 40.65, 36.75, 35.66, 34.49, 35.31, 36.46, 37.82),
    '1976.09.19': (48.0, 44.15, 40.65, 36.61, 35.46, 34.46, 35.06, 36.41, 37.82),
    '1976.10.07': (48.0, 44.15, 40.65, 36.25, 35.09, 34.16, 34.53, 36.14, 37.72),
    '1976.11.03': (48.0, 44.15, 40.65, 34.53, 34.78, 33.90, 34.16, 35.73, 37.54),
    '1976.12.04': (48.0, 44.15, 40.65, 34.04, 34.33, 33.72, 33.91, 35.44, 37.40),
    '1977.02.03': (48.0, 44.15, 40.65, 32.68, 33.28, 33.18, 33.60, 35.29, 37.28),
}

DNIEPER_LATITUDES = (48.78, 49.40, 49.98, 50.60, 51.63, 52.35, 53.0, 53.62, 54.22, 55.05, 55.62)
DNIEPER_LIMITS = {
    '1976.10.24': (52, 52, 52, 51, 49, 45, 41.5, 37.7, 36.65, 36.40, 36.35),
    '1976.11.20': (52, 52, 52, 51, 47, 42, 35.76, 35.66, 35.88, 36.03, 36.08),
    '1976.12.22': (52, 52, 52, 50, 35.89, 35.36, 35.39, 35.50, 35.69, 35.91, 35.99),
    '1977.01.22': (52, 38.9, 35.89, 35.35, 34.84, 34.72, 35.00, 35.23, 35.59, 35.81, 35.94),
}

# Survey the common face of the neighbouring film layers. A western contour
# and a curved southern return keep the Russia/Ukraine district seam inside
# the coloured area even when one sector's dispatch is several dates ahead.
# The contour stops east of the July pocket until its scripted relief.
FACE_LAT = (47.4, 48.15, 49.0, 49.55, 50.0, 50.65, 51.35, 51.95, 52.7, 53.4, 54.2, 54.8, 55.3, 56.0, 56.65, 57.2, 57.85, 58.4)
RETURN_LON = (34, 36, 38, 39.5, 41, 42.6, 44.1, 45.4, 46.8, 48.5, 50.5)
# West edge in degrees east, sampled from southern to northern latitude.
# Each survey places the common edge at the end of its dated transition.
CENTRAL_FACE = {
    '1975.07.19': (51,51,51,51,51,51,51,49,47.6,46.9,45.4,44,42,42.9,43.3,42.9,41.1,40),
    '1975.08.23': (51,51,51,51,51,51,49.3,47.6,46.8,45.6,44.3,42.7,41.0,41.0,40.8,40.0,39.3,39.0),
    '1975.10.14': (51,51,51,51,51,49.5,47.7,46.8,45.5,44.1,42.3,40.8,39.9,40.1,39.4,38.3,37.4,36.8),
    '1975.12.22': (51,51,51,51,51,48.7,46.9,45.7,44.1,42.5,40.7,39.0,38.5,39.0,38.4,36.7,35.9,35.1),
    '1976.09.19': (50,50,49,48.5,47.7,47.0,46.55,45.20,43.2,41.0,39.6,38.6,38.0,38.0,36.6,35.2,34.7,34.5),
    '1976.10.24': (50,50,48,47.4,46.8,46.3,45.5,43.7,41.7,39.4,37.5,37.1,36.9,36.9,35.5,33.8,33.5,33.0),
    '1976.11.20': (50,49,47.6,47,46.2,45.0,43.3,41.2,37.6,36.3,36.0,35.8,35.4,35.3,34.5,33.0,32.0,31.3),
    '1976.12.22': (48.8,48.4,47.2,46.2,45.95,43.2,39.8,36.0,35.7,35.5,35.0,34.8,34.1,34.0,33.5,32.1,31.5,30.8),
    '1977.01.22': (47.6,44.9,38.4,36.95,36.00,35.25,34.9,34.9,34.95,34.8,34.4,34.2,33.8,33.65,33.1,31.75,30.8,30.3),
    '1977.02.03': (47.6,44.9,38.4,36.95,36.00,35.25,34.7,34.4,34.1,33.7,32.95,32.1,32.4,32.85,32.5,31.6,30.7,30.2),
    '1977.02.16': (46.6,42.5,37.6,36.0,35.1,34.6,34.2,34.0,33.6,33.2,32.6,32.05,32.3,32.6,32.35,31.5,30.65,30.1),
    '1977.02.27': (45.5,40.2,36.8,35.1,34.3,33.85,33.6,33.4,33.0,32.75,32.25,32.0,32.2,32.4,32.2,31.4,30.6,30.0),
    '1977.03.18': (44.8,39.8,35.5,33.6,32.0,31.0,31.0,31.25,31.6,31.85,31.9,31.75,31.8,31.95,31.9,31.35,30.5,30.0),
    '1977.03.28': (44.5,39.3,34.7,32.8,31.2,29.9,30.2,30.6,31.1,31.6,31.75,31.6,31.65,31.8,31.8,31.3,30.5,30.0),
    '1977.04.24': (41.2,38,32.8,31.8,30.35,29.40,29.6,29.95,30.4,31.05,31.55,31.4,31.45,31.55,31.6,31.15,30.5,30.0),
    '1977.05.21': (40.5,37.8,32.3,30.8,29.1,28.25,28.55,29.30,30.05,30.8,31.35,31.25,31.25,31.4,31.4,31.10,30.5,30.0),
    '1977.06.14': (40.1,37.7,31.7,29.35,27.55,26.85,27.40,28.15,29.20,30.35,31.20,31.12,31.12,31.25,31.3,31.0,30.45,30.0),
    '1977.06.20': (39.9,37.65,31.2,28.3,26.35,25.85,26.45,27.3,28.65,30.05,31.10,30.92,30.91,31.12,31.16,30.95,30.4,30.0),
    '1977.07.03': (39.55,37.5,30.7,27.1,25.3,24.8,25.5,26.7,28.1,29.7,30.95,30.80,30.69,30.95,31.07,30.9,30.4,30.0),
    '1977.07.25': (39.55,37.5,30.7,27.1,25.3,24.8,24.8,24.9,26.8,28.7,30.38,30.75,30.56,30.76,30.98,30.85,30.4,30.0),
    '1977.08.12': (39.55,37.5,30.7,27.1,25.3,24.8,24.5,24.38,26.68,27.56,30.00,30.70,30.48,30.68,30.87,30.8,30.4,30.0),
}

# Southern end of the common face, in degrees north. Until the June 1977
# dispatch the southern German-held land around Paulusburg must stay open to
# the lower Don. These curves narrow that area gradually while leaving Rostov
# on its original side at the ceasefire.
SOUTH_RETURN = {
    '1975.07.19': (54,54,54,53.9,53.8,53.7,53.6,53.4,53.2,52.9,52.5),
    '1975.12.22': (54,53.7,53.4,53.0,52.8,52.4,52.0,51.85,51.70,51.50,51.20),
    '1976.09.19': (53.5,53,52.7,52.5,52.25,52.1,51.85,51.78,51.6,51.3,51.2),
    '1976.10.24': (53.5,53.1,52.9,52.50,52.0,51.6,51.35,51.1,50.9,50.8,50.7),
    '1976.11.20': (53.25,52.75,52.02,51.86,51.64,51.38,51.08,50.9,50.6,50.4,50.2),
    '1976.12.22': (51.95,51.50,51.80,51.91,51.65,51.0,50.75,50.65,50.45,50.3,50.1),
    '1977.01.22': (50.0,49.50,49.34,49.30,49.65,50.04,50.40,50.43,49.95,49.5,49.1),
    '1977.02.16': (49.55,49.12,48.95,48.94,49.25,49.73,50.20,50.28,49.60,49.10,48.80),
    '1977.02.27': (49.0,48.68,48.43,48.50,48.72,49.10,49.44,49.48,49.1,48.8,48.5),
    '1977.03.28': (48.6,48.34,48.18,48.22,48.44,48.71,49.12,49.0,48.85,48.5,48.2),
    '1977.04.24': (47.75,47.62,47.57,47.70,47.91,48.29,48.88,48.87,48.62,48.0,47.4),
    '1977.05.21': (47.55,47.40,47.42,47.59,47.81,48.18,48.81,48.78,48.34,47.85,47.3),
    '1977.06.14': (47.42,47.35,47.36,47.56,47.8,48.15,48.80,48.78,48.25,47.7,47.22),
    '1977.06.20': (47.3,47.30,47.35,47.54,47.81,48.04,48.39,48.25,47.8,47.5,47.15),
    '1977.07.03': (47.3,47.3,47.34,47.52,47.70,47.85,48.05,47.9,47.6,47.2,46.9),
}

def dated_profile(axis, positions, dates, date):
    # Called only at surveyed anchors; easing between masks is done by the
    # same clock as the location dispatch and the city inset.
    stamp = max(key for key in dates if key <= date)
    return profile(axis, positions, dates[stamp])


class CampaignFront:
    def __init__(self, atlas, russian, ukraine, anchor, occupation, moscow_date):
        self.map = atlas
        self.russian = russian & occupation & ~ukraine
        self.occupation = occupation
        self.east = anchor
        self.moscow_date = moscow_date
        self.moscow_depth = np.interp(
            atlas.lat, [53.5, 54.2, 54.75, 55.25, 55.8, 56.35, 56.9, 57.8, 58.65],
            [0, 105, 205, 410, 520, 535, 485, 240, 0],
        )
        self.relief = (
            .035 * np.sin(atlas.lat * 15.7 + atlas.lon * 1.95)
            + .043 * np.sin(atlas.lat * 6.2 - atlas.lon * 2.1)
        )
        self.moscow = atlas._shape([
            (37.28,55.70), (37.35,55.64), (37.49,55.59), (37.72,55.61),
            (37.86,55.67), (37.87,55.78), (37.80,55.91), (37.60,55.94),
            (37.39,55.88), (37.30,55.79),
        ])
        moscow_west = [(37.58,55.74),(37.31,55.73),(36.96,55.79)]
        self.moscow_road = self.strip(moscow_west, 4)
        self.moscow_west_gap = self.strip(moscow_west, 22)
        self.zubtsov = atlas._shape([
            (34.49,56.16), (34.52,56.11), (34.66,56.10), (34.72,56.17),
            (34.69,56.23), (34.59,56.25), (34.50,56.21),
        ])
        self.zubtsov_road = self.strip([(34.59,56.17),(34.81,56.21),(35.12,56.30)], 3)
        self.zubtsov_gap = (cv2.dilate(np.uint8(self.zubtsov), JOIN, iterations=2) != 0) & ~self.zubtsov
        self.vladimir = atlas._city_area('vladimir', 10)
        self.kalinin = atlas._city_area('kalinin', 12)
        self.rzhev = atlas._city_area('rzhev', 9)
        self.vyazma = atlas._city_area('vyazma', 9)
        self.smolensk = atlas._city_area('smolensk', 14)

    @lru_cache(maxsize=4)
    def shared_face(self, date):
        m = self.map
        if date < min(CENTRAL_FACE):
            return np.zeros_like(m.land, dtype=bool)
        west = dated_profile(m.lat, FACE_LAT, CENTRAL_FACE, date)
        south = dated_profile(m.lon, RETURN_LON, SOUTH_RETURN, date)
        area = self.occupation & (m.lat < 58.40) & (m.lon_warp + self.relief >= west)
        area &= m.lat_warp + self.relief * .4 >= south
        # The common contour overlaps the northern and eastern Ukraine
        # approaches; the coastal and western regions have their own stages.
        area &= (~m.domains['ukr'] | (
            ((date >= '1977.01.22') & (m.lon > 34) & (m.lat > 49))
            | ((date >= '1977.03.18') & (m.lat > 51.45))
        )) & (m.lon > 23.25)
        if date < '1977.01.22':
            area &= self.russian
        if date < '1976.10.07':
            # Zubtsov has its own enclosure, quarter and relief masks.
            area &= (m.lat < 55.20) | (m.lon > 38.3) | (m.lat > 57.6)
        return joined_area(self.east, area, m.land)

    def strip(self, points, width_km):
        m = self.map
        path = np.array([m.project(lon, lat) for lon, lat in points]).round().astype('int32')
        result = np.zeros_like(m.land)
        cv2.polylines(result, [path], False, 1, max(2, round(width_km * 1000 / m.metres)))
        return result != 0

    @lru_cache(maxsize=8)
    def moscow_axis(self, date):
        m = self.map
        if date < '1975.07.19':
            return np.zeros_like(m.land, dtype=bool)
        line = profile(m.lat, MOSCOW_LATITUDES, MOSCOW_LIMITS[self.moscow_date(date)])
        depth = self.moscow_depth
        if date < '1975.08.02':
            first_advance = np.interp(m.lat, [54.8,55.45,55.9,56.22,56.48,57.0,57.5],
                                      [0,20,55,72,54,20,0])
            depth = np.minimum(depth, first_advance)
        area = (m.lon_warp + self.relief >= line) & (m.border_distance <= depth)
        if date < '1975.08.02':
            area &= ~self.vladimir
        if date < '1975.10.03':
            area &= ~self.kalinin
        if '1975.10.24' <= date < '1975.11.03':
            outskirts = m._shape([(36.98,55.99),(37.17,55.85),(37.11,55.73),
                                  (37.27,55.55),(37.47,55.45),(38.14,55.48),
                                  (38.23,56.12),(37.62,56.12)], .85)
            # The early arc belongs to the later ring; its west opening narrows
            # to the separately dated road. Neither shoulder jumps backward.
            area = (area | outskirts) & self.moscow_axis('1975.11.03')
            area &= ~self.moscow_west_gap
        if '1975.11.03' <= date < '1975.11.26':
            area |= self.moscow | (cv2.dilate(np.uint8(self.moscow), JOIN, iterations=4) != 0)
        if date < '1975.11.26':
            wards = np.interp(m.lat, [55.58,55.70,55.79,55.94], [37.75,37.68,37.76,37.70])
            if date < '1975.11.07':
                area &= ~self.moscow
            elif date < '1975.11.18':
                area &= ~(self.moscow & (m.lon < wards))
            else:
                area &= ~(self.moscow & (m.lon < wards - .17))
        if date < '1975.12.22':
            area &= ~self.zubtsov
        if date < '1976.10.07':
            area &= ~self.rzhev
        if '1976.12.04' <= date < '1977.02.03':
            area |= m._shape([(34.00,55.21),(34.26,55.40),(34.82,55.40),
                              (35.61,55.10),(35.42,54.92),(34.56,54.99)])
        elif date < '1976.12.04':
            area &= ~self.vyazma
        if date >= '1977.02.03':
            # The line bends around the city and then returns to the central sector.
            area |= m._shape([(31.89,54.80),(32.04,55.05),(32.75,55.38),(33.36,55.35),
                              (36.48,55.10),(36.64,54.71),(35.06,54.37),(33.60,54.36),(32.57,54.43),(31.98,54.61)])
            area |= self.smolensk
        if '1976.06.10' <= date < '1976.06.17':
            area |= self.zubtsov_road | self.zubtsov
        if '1976.06.17' <= date < '1976.09.04':
            area &= ~(self.zubtsov_gap | self.zubtsov)
        area = joined_area(self.east, area & self.russian, m.land)
        if '1976.06.17' <= date < '1976.09.04':
            area |= self.zubtsov & self.russian
        return area

    @lru_cache(maxsize=4)
    def dnieper_axis(self, date):
        m = self.map
        line = profile(m.lat, DNIEPER_LATITUDES, DNIEPER_LIMITS[date])
        # A second army group moves south from the Oka, joining rather than racing
        # west from the lower Volga. Limit changes on the unengaged Don frontage.
        depth = np.interp(m.lat, [48.78,49.98,51.63,52.35,53,54.22,55.05,55.62],
                          [0,820,900,876,820,685,500,0])
        east_limit = profile(m.lat, [48.78,49.40,50.20,51.66,52.13,53.10,54.22,55.62],
                               [39.55,40.10,39.85,39.02,40.54,43.82,46.2,47.3])
        candidate = (m.lon_warp + self.relief >= line) & (m.lon_warp < east_limit + self.relief)
        candidate &= m.border_distance <= depth
        if '1976.11.20' <= date:
            candidate |= m._shape([(35.78,52.88),(35.86,53.18),(36.21,53.46),
                                    (36.92,53.46),(36.80,53.06),(36.29,52.82)])
        allowed = self.russian
        if date == '1977.01.22':
            allowed = self.occupation
            kharkiv_edge = profile(m.lon, [34.40,35.14,35.66,36.24,36.83,37.35,38.12,39.15],
                                   [51.06,50.82,50.30,49.81,49.71,49.82,50.21,50.68])
            candidate &= m.lat_warp >= kharkiv_edge + self.relief
        else:
            baseline = {'1976.10.24':53.42, '1976.11.20':52.85, '1976.12.22':51.48}[date]
            shoulders = profile(m.lon, [34.5,35.7,36.35,37.3,38.6,40.0,43.5,47.3],
                                 [.34,.11,-.022,-.11,-.035,.16,.29,.43])
            candidate &= m.lat_warp >= baseline + shoulders + self.relief
        return candidate & allowed


def _open_city_approach(clocks, goal, pinned, rear):
    """Delay a broad band behind a dated city so the map does not invent a siege."""
    # Work backwards from the side still held after this report. The distance
    # follows the dry changed area, including its bends around rivers and coasts.
    boundary = goal & (cv2.dilate(np.uint8(rear), ADJACENT) != 0)
    depth = np.zeros(goal.shape, dtype='uint16')
    wave = np.uint8(boundary)
    level = 1
    while cv2.countNonZero(wave):
        depth[wave != 0] = level
        wave = cv2.dilate(wave, ADJACENT) & np.uint8(goal & (depth == 0))
        level += 1
    pins = np.uint8(goal & pinned & (depth != 0))
    count, components = cv2.connectedComponents(pins, connectivity=8)
    for group in range(1, count):
        yy, xx = np.where(components == group)
        mid = np.argmin((xx - xx.mean()) ** 2 + (yy - yy.mean()) ** 2)
        y, x = yy[mid], xx[mid]
        spine = np.uint8(components == group)
        length = int(depth[y, x])
        # Shortest connected strip from the city to land held by its own side.
        # Among equal steps, prefer the least advanced part of the wave.
        for step in range(length - 1, 0, -1):
            top, left = max(0, y - 1), max(0, x - 1)
            tile = np.s_[top:y + 2, left:x + 2]
            dy, dx = np.where(depth[tile] == step)
            scores = clocks[top + dy, left + dx] - .002 * (np.abs(top + dy - y) + np.abs(left + dx - x))
            k = scores.argmax()
            y, x = top + dy[k], left + dx[k]
            spine[y, x] = 1
        distance = cv2.distanceTransform(1 - spine, cv2.DIST_L2, 5)
        width = min(54, max(8, length * .78))
        weight = np.clip(1 - distance / width, 0, 1)
        weight = weight * weight * (3 - 2 * weight)
        clocks[goal] += ((1 - clocks) * weight)[goal]
    return clocks


def frontier_order(seed, goal, pinned, rear=None, dry=None, delay=None):
    """Give each changed cell the time at which the existing front reaches it."""
    travel = np.zeros(goal.shape, dtype='uint16')
    pending = np.uint8(goal & ~pinned)
    wave = np.uint8(seed)
    step = 0
    while cv2.countNonZero(wave):
        wave = cv2.bitwise_and(cv2.dilate(wave, ADJACENT), pending)
        if not cv2.countNonZero(wave):
            break
        step += 1
        travel[wave != 0] = step
        pending = cv2.subtract(pending, wave)
    clocks = np.ones(goal.shape, dtype='float32')
    reached = travel != 0
    if step:
        clocks[reached] = .025 + .96 * (travel[reached] / step) ** .88
    if step and delay is not None:
        from local_timing import stagger_wave
        stagger_wave(clocks, travel, reached, step, delay)
    if rear is not None and np.any(pinned & goal):
        return _open_city_approach(clocks, goal & dry, pinned, rear)
    return clocks
