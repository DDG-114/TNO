"""按本目录年表生成第七版影片，或抽取指定时间的画面。"""
import argparse
from bisect import bisect_right
from decimal import Decimal
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', type=Decimal, metavar='秒数', help='只生成指定放映时间的样帧')
    parser.add_argument('--output', type=Path, metavar='图片.png', help='样帧的保存位置')
    args = parser.parse_args()
    # 历史修订共用启动器。脚本入口所在的目录决定使用哪套地图和年表。
    project = Path(__file__).absolute().parent
    if args.sample is not None:
        sys.path.insert(0, str(project))
        import film6
        tick = int(args.sample * film6.FPS)
        if not 0 <= tick < film6.BEATS[-1].end:
            parser.error('取帧时间超出本版时长')
        shot = film6.SHOTS[bisect_right(film6.SHOT_TIMES, tick) - 1]
        target = args.output or project / f'样帧_{tick}.png'
        target.parent.mkdir(parents=True, exist_ok=True)
        film6.composition(shot, tick).save(target)
        print(target.resolve())
        return
    if args.output is not None:
        parser.error('--output 用于指定 --sample 的图片路径')
    for stage in ('film6.py', 'package6.py'):
        subprocess.run([sys.executable, str(project / stage)], cwd=project, check=True)


if __name__ == '__main__':
    main()
