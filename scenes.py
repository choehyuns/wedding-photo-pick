"""장면별로 나뉘지 않은 사진을 구간으로 자르고 장면 이름을 추천한다. 사진 파일은 옮기지 않는다.

1. 찍은 순서로 늘어놓고, 내용이 가장 크게 바뀌면서 시간도 벌어진 곳부터 자른다.
2. 같은 때 두 카메라가 다른 곳을 찍고 있으면 카메라별로 가른다.
3. 결혼식 순서(scenes.json 의 차례)를 되도록 거스르지 않으면서 구간마다 가장 어울리는 이름을 붙인다."""
import json

import numpy as np

from common import HERE
from vision import encoder

APART = .3                 # 두 카메라의 내용이 이만큼 다르면 다른 곳을 찍은 것으로 본다
SKIP, BACK = .8, 5         # 장면을 건너뛸 때와 앞 장면으로 되돌아갈 때의 감점
PEOPLE = 2                 # 사람 없는 장면(no_people)의 감점. 구간에 얼굴이 찍힌 사진의 비율에 곱한다
UNSURE = .35               # 1위와 2위 이름의 차이가 이보다 작으면 '확인 필요'


def recipe():
    return json.loads((HERE / "scenes.json").read_text(encoding="utf8"))


def split(vectors, when, pieces, shortest):
    """가장 큰 변화부터 하나씩 자른다. (시작, 끝) 목록을 돌려준다."""
    total = np.vstack([np.zeros(vectors.shape[1]), np.cumsum(vectors, 0, dtype=np.float64)])
    pause = np.minimum(np.log1p(np.maximum(np.diff(when, prepend=when[0]), 0) / 10), 3)

    def best(start, end):
        spots = np.arange(start + shortest, end - shortest + 1)
        if not len(spots):
            return 0.0, None
        left, right = total[spots] - total[start], total[end] - total[spots]
        gain = (left ** 2).sum(1) / (spots - start) + (right ** 2).sum(1) / (end - spots) - ((total[end] - total[start]) ** 2).sum() / (end - start)
        gain = gain * (1 + pause[spots] / 2)
        return float(gain.max()), int(spots[gain.argmax()])

    open_pieces = {(0, len(vectors)): best(0, len(vectors))}
    while len(open_pieces) < pieces:
        piece = max(open_pieces, key=lambda key: open_pieces[key][0])
        spot = open_pieces[piece][1]
        if spot is None:
            break
        del open_pieces[piece]
        for part in ((piece[0], spot), (spot, piece[1])):
            open_pieces[part] = best(*part)
    return sorted(open_pieces)


def by_camera(places, vectors, cameras, fewest):
    """한 구간을 카메라별로 가를지 정한다."""
    names = list(dict.fromkeys(cameras[places]))
    groups = [places[cameras[places] == name] for name in names]
    if len(groups) != 2 or min(map(len, groups)) < fewest:
        return [places]
    centers = [vectors[group].mean(0) for group in groups]
    spread = np.mean([((vectors[group] - center) ** 2).sum(1).mean() for group, center in zip(groups, centers)])
    return groups if ((centers[0] - centers[1]) ** 2).sum() > APART * spread else [places]


def name_all(pieces, vectors, peopled, scenes, early):
    """구간마다 (장면 번호, 확실한가). 순서를 지키는 쪽이 유리하되 증거가 뚜렷하면 거스를 수 있다."""
    fit = np.stack([(vectors @ encoder.phrases(scene["looks"]).T).mean(1) for scene in scenes], 1)
    fit = (fit - fit.mean(0)) / (fit.std(0) + 1e-9)
    score = np.array([fit[piece].mean(0) for piece in pieces])
    crowd = np.array([peopled[piece].mean() for piece in pieces])
    for number, scene in enumerate(scenes):
        if scene.get("no_people"):
            score[:, number] -= PEOPLE * crowd
    count = len(scenes)
    move = np.zeros((count, count))
    for now in range(count):
        for then in range(count):
            if then > now:
                move[now, then] = -SKIP / 2 * (then - now - 1)
            elif then < now:
                move[now, then] = -SKIP if now < early else -BACK   # 식전 장면은 서로 오가며 찍는다
    best, trail = score[0] - np.arange(count) * SKIP / 2, []
    for row in score[1:]:
        ways = best[:, None] + move
        trail.append(ways.argmax(0))
        best = ways.max(0) + row
    path = [int(best.argmax())]
    for step in reversed(trail):
        path.append(int(step[path[-1]]))
    path.reverse()
    others = [np.delete(row, chosen).max() for row, chosen in zip(score, path)]
    return [(chosen, bool(row[chosen] - other >= UNSURE)) for row, chosen, other in zip(score, path, others)]


def propose(ids, vectors, when, cameras, peopled):
    """peopled 는 사진마다 얼굴이 찍혔는지. [{"ids": [...], "scene": 장면 id, "sure": bool}] 를 찍은 순서로 돌려준다."""
    if not ids:
        return []
    scenes = recipe()["scenes"]
    order = np.argsort(when, kind="stable")
    ids, vectors, when, cameras, peopled = [ids[i] for i in order], vectors[order], np.asarray(when)[order], np.asarray(cameras)[order], np.asarray(peopled, float)[order]
    pieces, shortest = int(np.clip(len(ids) // 12, 3, 30)), int(np.clip(len(ids) // 500, 2, 8))
    parts = [part for start, end in split(vectors, when, pieces, shortest) for part in by_camera(np.arange(start, end), vectors, cameras, shortest)]
    parts.sort(key=lambda part: np.median(when[part]))
    early = sum(scene["part"] == "식전" for scene in scenes)
    return [{"ids": [ids[i] for i in part], "scene": scenes[chosen]["id"], "sure": sure} for part, (chosen, sure) in zip(parts, name_all(parts, vectors, peopled, scenes, early))]
