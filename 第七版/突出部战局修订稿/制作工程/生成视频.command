#!/bin/zsh
set -eu
project=${0:A:h}
cd "$project"
exec "$project/../../../制作工具/运行Python" "$project/生成视频.py" "$@"
