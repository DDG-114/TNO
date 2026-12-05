#!/bin/zsh
set -eu
here=${0:A:h}
cd "$here"
exec "$here/../../../制作工具/运行Python" "$here/街区镜头.py" "$@"
