"""Build the shared Romanian border tile from the film survey and Natural Earth 1:10m."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import eastmap as e


class SurveyAtlas(e.EastMap):
    def apply_romanian_borders(self, owner, ukraine):
        return ukraine


def raster(atlas, geometry):
    mask = np.zeros_like(atlas.land)
    atlas._fill(mask, e.geometry_parts(geometry, 'Polygon'), 255)
    return mask > 0


def build(provinces, output):
    atlas = SurveyAtlas()
    countries = {
        feature['properties']['ADM0_A3']: raster(atlas, feature['geometry'])
        for feature in e.features(e.HERE / 'ne_countries.geojson')
        if feature['properties']['ADM0_A3'] in {'ROU', 'BGR', 'MDA', 'UKR'}
    }
    ro, bg, md, ua = (countries[key] for key in ('ROU', 'BGR', 'MDA', 'UKR'))
    surveyed = atlas.territory
    lat, lon = atlas.lat, atlas.lon
    core = ro | md
    neighbouring_ukraine = ua & ~core & (lon > 21) & (lon < 33) & (lat < 49.57)
    hungarian_romania = ro & (surveyed == e.HUN)
    hungarian_ukraine = neighbouring_ukraine & (surveyed == e.HUN)
    bulgaria = bg & ~core & ~neighbouring_ukraine

    districts = {
        feature['properties']['iso_3166_2']: raster(atlas, feature['geometry'])
        for feature in json.loads(provinces.read_text(encoding='utf-8'))['features']
        if feature['properties'].get('iso_3166_2') in {'UA-77', 'UA-51'}
    }
    # Cover the occupied coast from the Danube to Odessa, including both shores
    # of the liman. The inland cutoff overlaps the established occupation.
    coast = atlas._shape([
        (27.75, 44.98), (28.00, 45.93), (28.53, 46.83), (29.69, 47.16),
        (30.06, 46.95), (30.60, 46.78), (31.12, 46.45), (31.20, 45.96),
        (30.80, 45.26), (28.07, 44.90),
    ])
    eligible = neighbouring_ukraine & ~hungarian_ukraine
    occupied = (surveyed == e.ROM) | districts['UA-77'] | (districts['UA-51'] & coast)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    handover = cv2.morphologyEx(np.uint8(eligible & occupied), cv2.MORPH_CLOSE, kernel) != 0
    handover &= eligible
    # Fill any single-cell gap between Natural Earth's political polygons and its coastal land.
    square = np.ones((3, 3), dtype='uint8')
    shore = (atlas.land >= 115) & (cv2.dilate(np.uint8(ua), square) != 0)
    shore &= ~(ua | core | bulgaria)
    handover |= shore & (cv2.dilate(np.uint8(handover), square) != 0)

    # Feather only beyond the area where the old filmed border is replaced.
    support = core | handover | hungarian_ukraine
    support |= (surveyed == e.ROM) & (lon > 21) & (lon < 33.3) & (lat > 43.2) & (lat < 49.6)
    support |= bulgaria & (lat > 43.25) & (cv2.dilate(np.uint8(ro), np.ones((19, 19), 'uint8')) != 0)
    padded = cv2.dilate(np.uint8(support) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    display = cv2.GaussianBlur(padded, (13, 13), 2.25)
    x, y, width, height = cv2.boundingRect(display)
    tile = np.s_[y:y + height, x:x + width]
    layers = {
        'romania': np.uint8(core),
        'bulgaria': np.uint8(bulgaria),
        'hungarian_romania': np.uint8(hungarian_romania),
        'hungarian_ukraine': np.uint8(hungarian_ukraine),
        'ukraine': np.uint8(neighbouring_ukraine),
        'handover': np.uint8(handover),
        'display': display,
        'land': atlas.land,
        'shallow': atlas.shallow,
        'rivers': atlas.rivers,
        'shade': atlas.shade,
        'grid': atlas.grid,
    }
    np.savez_compressed(
        output, bounds=np.array([x, y, x + width, y + height], dtype='int32'),
        **{key: layer[tile] for key, layer in layers.items()},
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('provinces', type=Path, help='Natural Earth ne_10m_admin_1_states_provinces.geojson')
    parser.add_argument('--output', type=Path, default=e.HERE / 'romania-geography.npz')
    args = parser.parse_args()
    build(args.provinces, args.output)
