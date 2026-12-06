"""构建固定取景使用的自然地理底图；政治归属不取自 Natural Earth。"""
import argparse
import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
from shapely.geometry import box, shape, mapping

HERE = Path(__file__).resolve().parent
REGION = box(2, 37, 74, 72)
BASE = 'https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_'


def read(name):
    r = requests.get(BASE + name + '.geojson', timeout=45)
    r.raise_for_status()
    features = []
    for item in r.json()['features']:
        p = item['properties']
        if name.startswith('rivers') and p.get('scalerank', 8) > 5:
            continue
        g = shape(item['geometry'])
        if not g.is_valid:
            g = g.buffer(0)
        g = g.intersection(REGION)
        if not g.is_empty:
            features.append([p.get('ADM0_A3', ''), mapping(g)])
    return name, features


def save_relief():
    import numpy as np

    sys.path.insert(0, str(HERE.parent / '制作工程'))
    from eastmap import CAUCASUS_VIEW_PAD, EastMap

    overview = EastMap()
    extended = EastMap(overview.width, overview.height + 2 * CAUCASUS_VIEW_PAD)
    shade = extended.shade.astype('int8')
    shade[CAUCASUS_VIEW_PAD:CAUCASUS_VIEW_PAD+overview.height] = overview.shade
    output = HERE.parent / '全长审阅版/地形阴影.npz'
    with TemporaryDirectory(dir=output.parent) as work:
        pending = Path(work) / output.name
        np.savez_compressed(pending, shade=shade)
        pending.replace(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--relief-only', action='store_true', help='从制作工程的自然地形生成地形阴影')
    if parser.parse_args().relief_only:
        save_relief()
    else:
        with ThreadPoolExecutor(3) as pool:
            layers = dict(pool.map(read, ['admin_0_countries','rivers_lake_centerlines','lakes']))
        with gzip.open(HERE/'自然地理.json.gz', 'wt', encoding='utf8') as f:
            json.dump(layers, f, separators=(',',':'))
