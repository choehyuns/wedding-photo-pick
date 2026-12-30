#!/bin/zsh
# 맥: 두 번 누르면 선택 화면이 열린다. 이미 켜져 있으면 화면만 연다.
cd "${0:A:h}" || exit 1
P=env/bin/python; [[ -x $P ]] || P=~/PhotoSort/env/bin/python   # 이 폴더에 설치한 파이썬이 먼저
exec $P -B server.py --open
