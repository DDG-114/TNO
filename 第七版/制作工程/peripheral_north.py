"""Dated coastal and Baltic control areas for the fictional campaign."""

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator


LATITUDES = (56.50, 57.21, 57.82, 58.38, 58.9, 59.4, 59.94, 60.29, 60.75, 61.2, 61.8)

# Each row gives the western edge at each latitude, then the maximum
# distance in kilometres from the established prewar Soviet land border.
STAGES = {
    '1975.07.19': ((42.0, 40.0, 38.9, 37.4, 35.8, 34.3, 34.2, 34.8, 35.6, 35.9, 38.0), 38),
    '1975.10.14': ((39.6, 36.9, 35.3, 33.6, 32.3, 31.5, 30.93, 31.38, 32.15, 33.6, 36.4), 335),
    '1976.04.22': ((36.0, 33.8, 32.2, 30.85, 30.18, 29.8, 29.80, 30.12, 31.35, 33.4, 36.4), 450),
    '1976.10.16': ((34.3, 31.18, 27.94, 28.08, 28.49, 28.63, 28.85, 29.68, 31.20, 33.35, 36.4), 585),
}

# Front profiles for individual strips of the Baltic mainland. Changing one
# latitude strip need not advance its neighbours at the same rate.
BALTIC_LAT = (53.8,54.69,54.90,55.48,55.87,56.51,56.95,57.40,57.75,58.377,58.88,59.397,60.25)
BALTIC_EDGE = {
    '1976.12.15': (33,32,31.7,31.3,30.4,29.6,28.7,28.13,27.91,27.77,27.85,28.04,29.1),
    '1977.02.27': (32,31.1,30.6,30.1,29.35,28.53,27.80,27.23,26.91,26.54,26.72,27.03,28.7),
    '1977.03.28': (31.4,30.2,29.9,29.5,28.40,27.14,27.00,26.89,26.47,26.20,26.32,26.48,28.65),
    '1977.04.24': (30.8,29.7,29.43,28.72,27.80,26.65,25.96,25.30,25.18,25.44,25.74,25.91,28.65),
    '1977.05.21': (30.2,28.8,28.43,27.30,26.35,26.00,25.28,24.84,24.58,24.77,25.19,25.33,28.65),
    '1977.06.20': (29.4,27.90,27.60,26.62,25.88,25.22,24.60,24.31,24.10,24.39,24.53,24.60,28.65),
    '1977.07.03': (28.5,26.78,26.68,26.02,25.34,24.67,23.93,23.50,23.30,23.57,23.72,23.95,28.65),
    '1977.07.21': (26.6,25.10,24.92,24.70,24.33,23.56,23.00,22.88,22.65,22.65,22.48,22.68,28.65),
    '1977.08.04': (25.9,24.70,24.56,23.85,22.44,20.93,21.75,22.47,22.40,22.22,22.17,22.10,28.65),
    '1977.08.12': (24.7,23.95,23.75,23.15,21.86,20.83,21.72,21.99,21.87,21.84,21.7,21.8,28.65),
    '1977.08.19': (23.9,23.05,22.87,22.14,21.48,20.78,21.16,21.37,21.30,21.28,21.2,21.2,28.65),
    '1977.08.26': (20.5,20.3,20.1,20.2,20.25,20.26,20.38,20.44,20.48,20.55,20.65,20.72,28.65),
}
NORTH_CITIES = {
    '1976.04.22': ('leningrad',), '1976.10.16': ('pskov',),
    '1976.12.15': ('narva',), '1977.02.27': ('tartu',), '1977.03.28': ('rezekne',),
    '1977.04.24': ('valmiera',), '1977.05.21': ('daugavpils',), '1977.06.20': ('tallinn',),
    '1977.07.03': ('riga',), '1977.07.21': ('vilnius',), '1977.08.04': ('liepaja',),
    '1977.08.12': ('kaunas',), '1977.08.19': ('ventspils',), '1977.08.26': ('palanga',),
}
NORTHERN_DATES = (*STAGES, *BALTIC_EDGE)

# 立陶宛东南的战时接触线跨过行政界。以下是同一镜位在各阶段的南缘，
# 从西端城市近郊到白俄罗斯北部，保留中部德控区与西侧的陆路联系。
SOUTHEAST_LON = (23.6, 24.25, 24.85, 25.30, 25.80, 26.45, 27.15, 27.85, 28.55, 29.25, 30.05, 31.20)
SOUTHEAST_EDGE = {
    '1977.06.20': (56.80,56.55,56.25,56.04,55.90,55.74,55.70,55.64,55.61,55.58,55.52,55.43),
    '1977.07.03': (56.18,55.99,55.68,55.48,55.34,55.26,55.21,55.24,55.30,55.37,55.31,55.18),
    '1977.07.21': (55.78,55.18,54.89,54.57,54.59,54.69,54.82,54.97,55.10,55.27,55.35,55.17),
    '1977.08.04': (55.12,54.91,54.72,54.48,54.46,54.50,54.64,54.82,54.97,55.26,55.33,55.13),
    '1977.08.12': (54.68,54.64,54.50,54.31,54.27,54.39,54.53,54.71,54.85,55.24,55.32,55.10),
    '1977.08.19': (54.45,54.44,54.34,54.22,54.17,54.29,54.44,54.61,54.75,55.23,55.32,55.07),
    '1977.08.26': (54.38,54.32,54.26,54.11,54.09,54.22,54.39,54.53,54.73,55.21,55.32,55.05),
}


def northern_stages(atlas, allied, occupied):
    """Return cumulative areas of occupation that remain connected by land."""
    land = atlas.land > 115
    home = allied & land
    dry_occupied = occupied & land & ~home & ~atlas.domains['reich_1937']
    distance = cv2.distanceTransform(np.uint8(~home), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    distance *= atlas.metres / 1000
    southern_bend = np.interp(atlas.lon, [29, 31.6, 34.0, 36.6, 39.0, 42], [0, -.12, .16, -.16, .12, .03])
    tapered_lat = atlas.lat + southern_bend * np.clip(59.2 - atlas.lat, 0, 1)
    taper = np.interp(tapered_lat, [55.95, 56.48, 56.94, 57.55, 60.60, 61.05, 61.80], [0, .73, .94, 1, 1, .80, 0])
    survey_lat = np.clip(atlas.lat, LATITUDES[0], LATITUDES[-1])
    longitude = atlas.lon + .025 * np.sin(atlas.lat * 9.2 - atlas.lon * .9)
    masks = {}
    previous = np.zeros_like(home)
    baltic = atlas.domains['baltic']
    # The east-bank contact around Narva crosses prewar Russian land. The
    # ceasefire then assigns mainland Baltic districts to their local governments.
    inland = (atlas.domains['rus'] | atlas.domains['blr']) & ~atlas.domains['pol']
    littoral = dry_occupied & ~atlas.domains['memel']
    shoulder_lon = (24.0,25.0,26.0,27.35,28.0,29.0,30.2,31.2,32.3,34.0,36.0)
    spring = (57.4,57.2,56.85,56.41,56.28,56.05,55.83,55.75,55.67,55.58,55.56)
    summer = (54.26,54.48,54.86,55.09,55.15,55.27,55.40,55.34,55.25,55.30,55.30)
    spring_floor = PchipInterpolator(shoulder_lon, spring)(np.clip(atlas.lon,24,36))
    summer_floor = PchipInterpolator(shoulder_lon, summer)(np.clip(atlas.lon,24,36))
    share = dict(zip(BALTIC_EDGE, (-.48,-.17,0,.14,.28,.40,.54,.67,.76,.85,.93,1)))
    relief = .053*np.sin(atlas.lon*1.9 + atlas.lat*1.1) + .028*np.sin(atlas.lon*5.8 - atlas.lat*1.7)
    baltic_survey = np.clip(atlas.lat, BALTIC_LAT[0], BALTIC_LAT[-1])
    for date in NORTHERN_DATES:
        if date in STAGES:
            limits, depth = STAGES[date]
            edge = PchipInterpolator(LATITUDES, limits)(survey_lat)
            candidate = dry_occupied & (longitude >= edge) & (distance <= taper * depth)
        else:
            edge = PchipInterpolator(BALTIC_LAT, BALTIC_EDGE[date])(baltic_survey)
            # A moving shoulder joins the Pskov front to the upper Dnieper.
            # The outside edge is a field boundary, not a horizontal cut along
            # the old Latvian or Russian administrative district line.
            floor = spring_floor + share[date] * (summer_floor-spring_floor)
            shoulder = inland & (atlas.lat + relief >= floor)
            candidate = littoral & (baltic | shoulder) & (longitude >= edge)
            if date in SOUTHEAST_EDGE:
                limit = PchipInterpolator(SOUTHEAST_LON, SOUTHEAST_EDGE[date])(
                    np.clip(atlas.lon, SOUTHEAST_LON[0], SOUTHEAST_LON[-1]))
                weight = np.clip((atlas.lon-23.6)/.65, 0, 1) * np.clip((31.2-atlas.lon)/.8, 0, 1)
                floor = np.where(baltic, 53.65, floor)
                merged = floor + weight*(limit-floor)
                # 同一条野战轮廓跨过立陶宛与白俄罗斯，保留北段与原有海岸战线的衔接。
                survey = (atlas.lon > 23.6) & (atlas.lon < 31.2) & (atlas.lat < 56.8)
                south = atlas.lat + relief - merged
                west = (longitude-edge)*.58
                # 在东西、南北两段交会处展开一段短弧。
                roundness = .14*weight
                overlap = np.maximum(roundness-np.abs(south-west),0)
                rounded = np.minimum(south,west) - .25*overlap**2/np.maximum(roundness,.001)
                allowed = (rounded >= 0) & ((baltic | inland) & ~atlas.domains['pol'])
                candidate = np.where(survey, littoral & allowed, candidate)
        count, components = cv2.connectedComponents(np.uint8(home | previous | candidate), connectivity=8)
        linked = np.zeros(count, dtype=bool)
        linked[np.unique(components[home])] = True
        linked[0] = False
        previous = previous | (candidate & linked[components])
        masks[date] = previous
    return masks
