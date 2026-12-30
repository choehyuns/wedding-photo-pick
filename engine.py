"""사진 분석 → 연사·겹침 묶기 → 대표 → 후보. 인터넷을 쓰지 않는다."""
import collections, json, subprocess, threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from common import HERE, PREV, SRC, WORK
from vision import encoder, fit, open_photo, outline, to_jpeg

cv2.setNumThreads(2)
TILE, local = 384, threading.local()

def embs(ids, rows): return np.stack([np.frombuffer(rows[k][2], np.float32) for k in ids])


def scenes(ids, rows, spec):
    """장면 이름 추정. 문장마다 평균을 빼서 어떤 사진에나 잘 맞는 문장이 독차지하지 않게 한다."""
    names, V = list(spec), embs(ids, rows); S = []
    for n in names: x = V @ encoder.phrases(spec[n]).T; S.append((x - x.mean(0)).max(1))
    return dict(zip(ids, (names[i] for i in np.argmax(S, 0))))


def pool(rows, idx, spec):
    """표지·엔딩: 분석이 끝난 모든 사진에서 설명에 가장 가까운 사진만 추린다."""
    ids = [k for k in rows if not spec.get("folders") or idx[k]["folder"] in spec["folders"]]
    if "faces" in spec: lo, hi = spec["faces"]; ids = [k for k in ids if lo <= len(main_faces(json.loads(rows[k][1]))) <= hi]
    if not ids: return []
    V = embs(ids, rows); v = (V @ encoder.phrases(spec["want"]).T).max(1) - (V @ encoder.phrases(spec["avoid"]).T).max(1)
    return [ids[i] for i in np.argsort(-v)[:spec["top"]]]


def detail(g):
    """또렷함. 밝기 대비로 나눠서 어두운 얼굴이 손해 보지 않게 하고, 살짝 흐려서 고감도 노이즈를 뺀다."""
    g = cv2.GaussianBlur(g, (3, 3), 0).astype(np.float32)
    return float(cv2.Laplacian(g, cv2.CV_32F).var() / (g.var() + 25))


def mac_vision(prev, strip):
    """맥 내장 Vision 도우미(bin/faces). 스레드마다 하나씩 띄워 두고 계속 쓴다."""
    if getattr(local, "p", None) is None or local.p.poll() is not None:
        local.p = subprocess.Popen([str(HERE / "bin/faces")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf8")
    local.p.stdin.write(f"{prev}\t{strip}\n"); local.p.stdin.flush()
    return json.loads(local.p.stdout.readline())


def find_faces(image):
    """YuNet 얼굴 찾기. 한 줄에 왼쪽, 위, 폭, 높이, 눈·코·입 자리 10개, 확신도가 들어 있다."""
    size = image.shape[1::-1]
    finder = getattr(local, "finder", None)
    if finder is None: finder = local.finder = cv2.FaceDetectorYN.create(model=str(HERE / "models/face.onnx"), config="", input_size=size, score_threshold=.6)
    finder.setInputSize(size)
    _, found = finder.detect(image)
    return [] if found is None else found


def look(k, m):
    """사진 한 장: 미리보기, 얼굴, 눈, 초점, 노출."""
    im = open_photo(SRC / m["path"]); H, W = im.shape[:2]
    pv = fit(im, 2048); h, w = pv.shape[:2]; prev = PREV / f"{k}.jpg"; prev.write_bytes(to_jpeg(pv, 88))
    det = sorted(find_faces(pv), key=lambda b: -b[3])[:40]
    faces, tiles, s = [], [], W / w
    for b in det:
        x, y, bw, bh = [float(v) * s for v in b[:4]]
        a, c = max(0, int(y)), max(0, int(x)); f = im[a:int(y + bh), c:int(x + bw)]
        if min(f.shape[:2]) < 24: continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); core = g[int(g.shape[0] * .15):int(g.shape[0] * .85), int(g.shape[1] * .15):int(g.shape[1] * .85)]
        faces.append(dict(box=[round(v, 4) for v in (x / W, y / H, bw / W, bh / H)], px=int(bh), yn=round(float(b[14]), 2),
                          sharp=detail(cv2.resize(g, (160, 200), interpolation=cv2.INTER_AREA)), luma=float(core.mean()), clip=float((core > 250).mean())))
        side = int(2 * max(bw, bh)); t = cv2.getRectSubPix(im, (side, side), (x + bw / 2, y + bh / 2)) if side < min(H, W) else pv
        tiles.append(cv2.resize(t, (TILE, TILE), interpolation=cv2.INTER_AREA if side > TILE else cv2.INTER_CUBIC))
    strip = "-"
    if tiles: strip = WORK / "tmp" / f"{threading.get_ident()}.jpg"; strip.write_bytes(to_jpeg(np.hstack(tiles), 95))
    v = mac_vision(prev, strip)
    if "error" in v: raise ValueError(f"{k}: {v['error']}")
    for f, x in zip(faces, v["faces"]): f["v"] = x
    g = cv2.cvtColor(pv, cv2.COLOR_BGR2GRAY)
    cells = sorted(detail(c) for r in np.array_split(g, 8) for c in np.array_split(r, 8, 1))
    js = dict(faces=faces, humans=len(v["humans"]), aes=v.get("aes", 0), sharp=float(np.mean(cells[-8:])), luma=float(g.mean()), clip=float((g > 252).mean()), dark=float((g < 12).mean()))
    return js, encoder.prepare(pv), outline(pv), to_jpeg(fit(pv, 560), 82)


def analyze(store, idx, ids, step=8, on=lambda done: None, stop=lambda: False):
    """아직 분석하지 않은 사진만 step 장씩 처리하고, 끝날 때마다 on(누적 수)을 부른다."""
    have = store.get(ids); todo = [k for k in ids if k not in have]
    on(len(have))
    with ThreadPoolExecutor(5) as ex:
        for i in range(0, len(todo), step):
            if stop(): break
            part = todo[i:i + step]; L = list(ex.map(lambda k: look(k, idx[k]), part))
            V = encoder.photos([x[1] for x in L])
            store.put([(k, json.dumps(x[0]), v.tobytes(), x[2].tobytes()) for k, x, v in zip(part, L, V)], [(k, x[3]) for k, x in zip(part, L)])
            on(len(have) + i + len(part))
        def bye():
            p = getattr(local, "p", None)
            if p: p.stdin.close(); p.wait(5); local.p = None
        gate = threading.Barrier(5)   # 다섯 스레드가 각자 자기 도우미를 끄게 한다
        list(ex.map(lambda _: (gate.wait(10), bye()), range(5)))


# ---------- 판정 ----------
EYE_SHUT, EYE_LOW, MIN_PX = .10, .135, 70   # 눈 벌어짐 기준과, 눈을 판정할 수 있는 최소 얼굴 높이(원본 픽셀)


def eyes(f):
    """뜸 / 감음 / 모름. 두 판정기(윤곽, Core Image)가 함께 감았다고 할 때만 '감음'."""
    v = f.get("v")
    if not v or f["px"] < MIN_PX or min(v["L"], v["R"]) < 0: return "모름"
    o, ci = max(v["L"], v["R"]) if abs(v["yaw"]) > .5 else (v["L"] + v["R"]) / 2, v.get("ci")
    shut = bool(ci and ci[0] and ci[1])
    if shut and o < EYE_LOW: return "감음"
    if shut or o < EYE_SHUT: return "모름"
    return "뜸"


def main_faces(js):
    """주인공으로 볼 얼굴: 크고 가운데 있는 얼굴 기준으로 그 절반 크기까지."""
    F = js["faces"]
    if not F: return []
    w = lambda f: f["box"][3] * (1 - .6 * abs(f["box"][0] + f["box"][2] / 2 - .5))
    top = max(map(w, F)); return [f for f in F if w(f) >= top * .5]


def judge(ids, rows, idx):
    """사진마다 점수·이유·확인 필요. 초점과 미적 점수는 같은 카메라·같은 섹션 안에서의 순위로 본다."""
    J = {k: json.loads(rows[k][1]) for k in ids}; M = {k: main_faces(J[k]) for k in ids}
    def rank(val, keys):
        out = {}
        for cam in {idx[k]["cam"] for k in keys}:
            g = sorted((k for k in keys if idx[k]["cam"] == cam), key=val)
            for i, k in enumerate(g): out[k] = (i + .5) / len(g)
        return out
    faced = [k for k in ids if M[k]]; none = [k for k in ids if not M[k]]
    foc = rank(lambda k: float(np.median([f["sharp"] for f in M[k]])), faced) | rank(lambda k: J[k]["sharp"], none)
    aes = rank(lambda k: J[k]["aes"], ids); fq = rank(lambda k: float(np.mean([(f["v"] or {}).get("q", 0) for f in M[k]])), faced)
    out = {}
    for k in ids:
        j, m, good, ask, bad = J[k], M[k], [], [], []
        e = [eyes(f) for f in m]; shut, dim = e.count("감음"), e.count("모름")
        hid = sum(1 for f in m if f["px"] >= MIN_PX and (f["v"] is None or f["yn"] < .75 or f["v"]["lm"] < .6)); side = sum(1 for f in m if f["v"] and abs(f["v"]["yaw"]) > .7)
        n = max(1, len(m)); eye = 1 - shut / n - .3 * dim / n if m else .6; occ = 1 - .5 * hid / n if m else .7
        luma = float(np.median([f["luma"] for f in m])) if m else j["luma"]; clip = max((f["clip"] for f in m), default=0)
        expo = float(np.clip(min((luma - 35) / 55, (245 - luma) / 40), 0, 1)) * (1 - min(1, clip * 4))
        if shut: bad.append(f"눈 감음 {shut}명")
        if m and dim: ask.append("눈: 얼굴이 작거나 판정이 엇갈림")
        if hid: ask.append("얼굴이 가려졌거나 옆·뒤로 돌림")
        if foc[k] < .15: ask.append("초점: 이 섹션에서 흐린 편")
        if luma < 60: ask.append("얼굴이 어두움" if m else "사진이 어두움")
        if clip > .08: ask.append("얼굴이 하얗게 날아감")
        if not m: ask.append("얼굴이 안 보임(뒷모습·전경)")
        if m and not shut and not dim: good.append("눈 뜸")
        if foc[k] > .75: good.append("얼굴 초점 좋음" if m else "선명함")
        if aes[k] > .8: good.append("구도·색 점수 높음")
        if expo > .9 and m: good.append("얼굴 밝기 좋음")
        big = max((f["box"][3] for f in m), default=0); people = max(len(m), 0)
        size = "얼굴 없음" if not m else "클로즈업" if big > .16 else "상반신" if big > .08 else "전신" if big > .035 else "멀리"
        out[k] = dict(score=round(100 * (.28 * eye + .24 * foc[k] + .14 * expo + .12 * occ + .14 * aes[k] + .08 * fq.get(k, .4)), 1), good=good, ask=ask, bad=bad,
                      shape=[size, "세로" if idx[k]["h"] > idx[k]["w"] else "가로", "0" if not people else "1" if people == 1 else "2" if people == 2 else "3-6" if people < 7 else "7+"],
                      faces=[dict(box=f["box"], eye=x) for f, x in zip(m, e)], side=side)
    return out


BURST_GAP, BURST_SPAN, NEARBY = 3, 6, 300     # 이어 찍은 간격, 연사 한 묶음의 길이, 겹침을 찾는 범위(초)
ALIKE, STILL_ALIKE, SAME_FRAME = .93, .89, .85   # 내용이 닮은 짝, 묶음 안에서 가장 덜 닮은 짝, 구도가 같은 짝


def cluster(when, content, frame, upright):
    """한 카메라의 사진을 묶는다. 가장 닮은 짝부터 합치고, 합친 묶음의 모든 짝이 서로 닮았을 때만 받아들인다.
    짧은 순간에 찍은 것은 내용만 닮으면 되고, 시간이 벌어진 것은 구도까지 같아야 한다."""
    gap = np.abs(when[:, None] - when[None]); same_way = upright[:, None] == upright[None]
    linked = (content >= ALIKE) & same_way & ((gap <= BURST_GAP) | ((gap <= NEARBY) & (frame >= SAME_FRAME)))
    a, b = np.nonzero(np.triu(linked, 1)); order = np.argsort(-(content[a, b] + frame[a, b]), kind="stable")
    member, groups = np.arange(len(when)), {i: [i] for i in range(len(when))}
    for i, j in zip(a[order], b[order]):
        x, y = member[i], member[j]
        if x == y: continue
        cross = np.ix_(groups[x], groups[y]); both = groups[x] + groups[y]
        if content[cross].min() < STILL_ALIKE or not same_way[cross].all(): continue
        if np.ptp(when[both]) > BURST_SPAN and frame[cross].min() < SAME_FRAME: continue
        groups[x] = both; member[groups.pop(y)] = x
    return [sorted(g) for g in groups.values()]


def group(ids, rows, idx, window):
    """카메라마다 따로 묶고, 다른 카메라가 비슷한 때 찍은 닮은 묶음은 합치지 않고 서로 이어 준다."""
    ids = sorted(ids, key=lambda k: idx[k]["t"]); t = np.array([idx[k]["t"] for k in ids]); cam = np.array([idx[k]["cam"] for k in ids])
    V = embs(ids, rows); S = V @ V.T
    D = np.stack([np.frombuffer(rows[k][3], np.float32) for k in ids]); up = np.array([idx[k]["h"] > idx[k]["w"] for k in ids]); G = []
    for c in dict.fromkeys(cam):
        w = np.flatnonzero(cam == c)
        G += [[int(w[i]) for i in g] for g in cluster(t[w], S[np.ix_(w, w)], D[w] @ D[w].T, up[w])]
    G.sort(); twin = collections.defaultdict(set)
    for a in range(len(G)):
        for b in range(a + 1, len(G)):
            if cam[G[a][0]] != cam[G[b][0]] and t[G[b][0]] - t[G[a][-1]] <= window and t[G[a][0]] - t[G[b][-1]] <= window and S[np.ix_(G[a], G[b])].max() >= .90: twin[a].add(b); twin[b].add(a)
    return ids, S, t, G, twin


def pick(ids, rows, idx, cfg, count, scene=None):
    """후보 고르기: 점수가 높은 대표부터, 이미 뽑은 것과 장면·구도·인원·폴더가 겹칠수록 감점."""
    if not ids: return dict(cands=[], info={}, groups=[])
    info = judge(ids, rows, idx); tag = scenes(ids, rows, scene) if scene else {}; ids, S, t, G, twin = group(ids, rows, idx, cfg["clock_offset"]["window"])
    reps, groups = [], []
    for g, m in enumerate(G):
        r = max(m, key=lambda i: info[ids[i]]["score"]); reps.append(r)
        groups.append(dict(rep=ids[r], ids=[ids[i] for i in m], twin=[ids[max(G[b], key=lambda i: info[ids[i]]["score"])] for b in sorted(twin[g])]))
        for i in m: info[ids[i]].update(g=g, scene=tag.get(ids[i]))
    lo, hi = np.percentile(S, 5), 1.0; used = collections.Counter(); chosen = []
    left = set(range(len(G))); fold = [idx[ids[r]]["folder"] for r in reps]; have = collections.Counter(fold)
    floor = {f: min(3, n) for f, n in have.items()} if 1 < len(have) * 3 <= count else {}   # 작은 폴더도 후보가 3장은 나오게
    while left and len(chosen) < count:
        def value(g):
            r = reps[g]; k = ids[r]; sc = info[k]["score"] - 25 * bool(info[k]["bad"])
            if chosen:
                o = [reps[c] for c in chosen]; near = np.clip((S[r, o] - lo) / (hi - lo + 1e-6), 0, 1); sc -= 34 * float(near.max()) ** 2
                sc -= 10 * float(np.exp(-np.abs(t[o] - t[r]).min() / 4)) + 14 * any(c in twin[g] for c in chosen)
            s = info[k]["shape"]
            return sc - 14 * sum(used[(j, v)] for j, v in enumerate(s)) / max(1, len(chosen)) - 26 * used[("f", idx[k]["folder"])] / max(1, len(chosen)) - 22 * (used[("s", tag[k])] / max(1, len(chosen)) if tag else 0)
        short = {f: n - used[("f", f)] for f, n in floor.items() if n > used[("f", f)]}
        b = max((g for g in left if fold[g] in short) if sum(short.values()) >= count - len(chosen) else left, key=value); left.remove(b); chosen.append(b); k = ids[reps[b]]
        used.update(list(enumerate(info[k]["shape"])) + [("f", idx[k]["folder"]), ("s", tag.get(k))])
    c = []
    for g in chosen:
        k = groups[g]["rep"]; n = len(groups[g]["ids"]); why = ([f"비슷한 {n}장 중 가장 좋은 컷"] if n > 1 else ["비슷한 사진이 없는 단독 컷"]) + info[k]["good"] + ([f"장면(추정): {tag[k]}"] if tag else [])
        c.append(dict(id=k, g=g, why=why))
    return dict(cands=c, info=info, groups=groups)
