#!/bin/zsh
# 두 번 누르면 선택 화면이 열린다. 이미 켜져 있으면 화면만 연다.
cd "${0:A:h}" || exit 1
U=$(cat work/url.txt 2>/dev/null)
if [[ -n "$U" ]] && curl -sf -o /dev/null "$U"; then open "$U"; exit; fi
( sleep 3; open "$(cat work/url.txt)" ) &
P=env/bin/python; [[ -x $P ]] || P=~/PhotoSort/env/bin/python   # 이 폴더에 설치한 파이썬이 먼저
exec $P -B server.py
