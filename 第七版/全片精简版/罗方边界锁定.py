"""Rebuild a previous compact edit with the shared borders and its existing score."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil

from 渲染 import BEGIN, finish, render_chapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'stage', 'reference', 'font', 'outline', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=3)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)

    score = args.source / 'score.m4a'
    if not score.is_file():
        raise FileNotFoundError(score)
    stage = args.stage.resolve() / 'romania-geography'
    stage.mkdir(exist_ok=True, parents=True)
    shutil.copy2(score, stage / 'score.m4a')
    chapters = range(len(BEGIN) - 1)
    jobs = [
        (ch, args.reference, args.font, stage / f'{ch}.mp4', args.outline, True)
        for ch in chapters if not (stage / f'{ch}.mp4').is_file()
    ]
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:
        for chapter in workers.map(render_chapter, jobs):
            print('done', chapter + 1, flush=True)
    finish(stage, output)


if __name__ == '__main__':
    main()
