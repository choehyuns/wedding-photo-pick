"""선택 화면. 이 컴퓨터 안(127.0.0.1)에서만 열리고, 주소에 든 열쇠가 있어야 한다. 원본은 읽기만 한다.
실행: python -B server.py          주소를 출력한다
      python -B server.py --open   브라우저도 연다. 이미 켜져 있으면 화면만 연다"""
import json, secrets, shutil, sys, threading, time, traceback, urllib.request, webbrowser
sys.dont_write_bytecode = True
import engine, scenes
from vision import fit, open_photo, to_jpeg
from web import MISSING, Reply, Site
from common import HERE, PREV, SCENE, SPLIT_F, SRC, WORK, Store, config, index, save_json

CFG, IDX, DB, L = config(), index(), Store(), threading.RLock()
SEC = {s["id"]: s for s in CFG["sections"]}
STATE_F = WORK / "state.json"
STATE = json.loads(STATE_F.read_text(encoding="utf8")) if STATE_F.exists() else dict(targets={s["id"]: s["target"] for s in CFG["sections"]}, picks={}, memo={}, saved=None)
SPLIT = json.loads(SPLIT_F.read_text(encoding="utf8")) if SPLIT_F.exists() else dict(done=False, parts=[])
RES, JOB = {}, dict(queue=[], all_done=0, all_total=0, all_t0=0, sec=None, done=0, total=0, note="", error="", t0=0, secs=0, halt=False, stopped=None, had=0, now_had=0)
REV = [1]
for k in SEC:
    f = WORK / f"result_{k}.json"
    if f.exists(): RES[k] = json.loads(f.read_text(encoding="utf8"))


def place():
    """나눈 장면을 사진의 폴더처럼 쓴다. 목록에서만 바꾸고 파일은 옮기지 않는다."""
    if not SPLIT["done"]: return
    names = {s["id"]: s["name"] for s in scenes.recipe()["scenes"]}
    for p in SPLIT["parts"]:
        for k in p["ids"]: IDX[k]["folder"] = SCENE + names.get(p["scene"], "쓰지 않음")


if CFG.get("unsorted"): place()


def ids_of(sec): return [k for k, m in IDX.items() if m["folder"] in SEC[sec].get("folders", [])]


def save(what):
    """누를 때마다 저장한다. 직전 상태는 state.bak.json, 누른 기록은 history.jsonl 에 남는다."""
    if STATE_F.exists(): shutil.copyfile(STATE_F, WORK / "state.bak.json")
    STATE["saved"] = time.strftime("%H:%M:%S"); save_json(STATE_F, STATE); REV[0] += 1
    with open(WORK / "history.jsonl", "a", encoding="utf8") as h: h.write(json.dumps(dict(at=time.strftime("%Y-%m-%d %H:%M:%S"), **what), ensure_ascii=False) + "\n")


def count(sec): return max(SEC[sec].get("cand_min", 0), CFG["candidate_factor"] * max(1, STATE["targets"][sec]))


def halted(): return JOB["halt"]


def already(ids):
    """이어서 할 때, 전에 끝내 둔 장수. 남은 시간은 이번에 본 사진으로만 어림한다."""
    n = len(DB.get(ids))
    with L: JOB["had"] += n


def watching(done, total): return "하던 사진까지만 마치고 멈추는 중" if halted() else "묶고 후보 고르는 중" if done == total else "얼굴·눈·초점·노출 보는 중"


def work(sec, fresh):
    """섹션 하나를 분석한다. 중간에 멈췄으면 False. 그때까지 본 사진은 남아 있어 다시 시작하면 이어서 한다."""
    ids = ids_of(sec); spec = SEC[sec].get("pool")
    if spec:   # 표지·엔딩은 이미 분석한 사진에서 추린다
        rows = DB.get(list(IDX)); ids = engine.pool(rows, IDX, spec); rows = {k: rows[k] for k in ids}; r = engine.pick(ids, rows, IDX, CFG, count(sec))
        with L: RES[sec] = r; JOB.update(total=len(ids), done=len(ids)); REV[0] += 1
    else:
        if fresh: DB.forget(ids)
        def on(done):
            rows = DB.get(ids); r = engine.pick(list(rows), rows, IDX, CFG, count(sec), SEC[sec].get("scenes"))
            with L: RES[sec] = r; JOB.update(done=done, note=watching(done, len(ids)), secs=round(time.time() - JOB["t0"], 1)); REV[0] += 1
        before = JOB["had"]; already(ids); JOB["now_had"] = JOB["had"] - before
        engine.analyze(DB, IDX, ids, max(6, len(ids) // 50), on, halted)
        if len(DB.get(ids)) < len(ids):   # 덜 본 결과는 버리고, 전에 끝낸 결과가 있으면 되돌린다
            old = WORK / f"result_{sec}.json"
            with L:
                RES.pop(sec, None)
                if old.exists(): RES[sec] = json.loads(old.read_text(encoding="utf8"))
            return False
    save_json(WORK / f"result_{sec}.json", RES[sec])
    return True


def run(queue, fresh):
    """섹션을 차례로 분석한다. 한 섹션이 멈춰도 오류를 남기고 다음으로 넘어간다."""
    errors = []
    for sec in queue:
        if halted(): JOB["stopped"] = JOB["stopped"] or sec; break
        n = len(ids_of(sec))
        with L: JOB.update(sec=sec, done=0, total=n, t0=time.time(), secs=0, note="준비 중", queue=JOB["queue"][1:]); REV[0] += 1
        try:
            if not work(sec, fresh):
                with L: JOB.update(last=sec, stopped=sec); REV[0] += 1
                break
        except Exception as e: traceback.print_exc(); errors.append(f"{SEC[sec]['name']}: {e}")
        with L: JOB.update(last=sec, secs=round(time.time() - JOB["t0"], 1), all_done=JOB["all_done"] + n, error=", ".join(errors)); REV[0] += 1
    with L: JOB.update(sec=None, queue=[], all_secs=round(time.time() - JOB["all_t0"], 1)); REV[0] += 1


def sort_all():
    """모든 사진을 분석한 뒤 장면을 추천한다."""
    ids = list(IDX)
    try:
        def on(done):
            with L: JOB.update(done=done, note=watching(done, None), secs=round(time.time() - JOB["t0"], 1)); REV[0] += 1
        already(ids); JOB["now_had"] = JOB["had"]
        engine.analyze(DB, IDX, ids, max(6, len(ids) // 200), on, halted)
        rows = DB.get(ids)
        if len(rows) < len(ids):
            with L: JOB.update(sec=None, last="_sort", stopped="_sort"); REV[0] += 1
            return
        with L: JOB.update(note="장면 나누는 중"); REV[0] += 1
        parts = scenes.propose(ids, engine.embs(ids, rows), [IDX[k]["t"] for k in ids], [IDX[k]["cam"] for k in ids], [engine.peopled(rows[k]) for k in ids])
        with L: SPLIT.update(done=False, parts=parts); save_json(SPLIT_F, SPLIT)
    except Exception as e:
        traceback.print_exc()
        with L: JOB["error"] = str(e)
    with L: JOB.update(sec=None, last="_sort", secs=round(time.time() - JOB["t0"], 1)); REV[0] += 1


def start(target, first, total, everything, args=()):
    JOB.update(sec=first, done=0, total=total, error="", t0=time.time(), all_t0=time.time(), all_done=0, all_total=everything, secs=0, note="준비 중", halt=False, stopped=None, had=0, now_had=0)
    threading.Thread(target=target, args=args, daemon=True).start(); REV[0] += 1


def act_split(b):
    """장면 나누기 화면의 동작. 구간은 첫 사진 id 로 가리켜서, 화면이 낡았으면 엉뚱한 구간을 고치지 않는다."""
    a, P = b["do"], SPLIT["parts"]
    if JOB["sec"]: return dict(error="분석이 끝난 뒤에 고칠 수 있습니다")
    if a == "split_run": start(sort_all, "_sort", len(IDX), len(IDX)); return {}
    if a == "split_again": SPLIT["done"] = False
    elif a == "split_done":
        if not P: return dict(error="먼저 분석을 시작하세요")
        SPLIT["done"] = True; save_json(SPLIT_F, SPLIT); place(); CFG.update(config()); SEC.clear(); SEC.update({s["id"]: s for s in CFG["sections"]})
        if not any(STATE["picks"].values()): STATE["targets"] = {s["id"]: s["target"] for s in CFG["sections"]}
        RES.clear()
        for f in WORK.glob("result_*.json"): f.unlink()   # 분석해서 만든 후보 목록. 다시 뽑는다
        save(b); q = sorted(SEC, key=lambda s: bool(SEC[s].get("pool")))
        JOB["queue"] = q; start(run, q[0], len(ids_of(q[0])), sum(len(ids_of(s)) for s in q), (q, False)); return {}
    else:
        i = next((i for i, p in enumerate(P) if p["ids"][0] == b.get("part")), None)
        if i is None: return dict(error="구간이 바뀌었습니다. 화면을 다시 확인하세요")
        if a == "split_scene":
            if b["scene"] and b["scene"] not in {s["id"] for s in scenes.recipe()["scenes"]}: return dict(error="없는 장면입니다")
            P[i].update(scene=b["scene"], sure=True)
        elif a == "split_cut":
            j = P[i]["ids"].index(b["id"])
            if j: P[i:i + 1] = [dict(P[i], ids=P[i]["ids"][:j]), dict(P[i], ids=P[i]["ids"][j:])]
        elif a == "split_join" and i: P[i - 1]["ids"] = sorted(P[i - 1]["ids"] + P[i]["ids"], key=lambda k: IDX[k]["t"]); del P[i]
    save_json(SPLIT_F, SPLIT); REV[0] += 1; return {}


def act(b):
    """화면에서 온 동작 하나. 돌려주는 msg 는 화면에 잠깐 보인다."""
    a, sec, k = b.get("do"), b.get("sec"), b.get("id")
    if a == "stop":
        if JOB["sec"]: JOB.update(halt=True, note=watching(0, None)); REV[0] += 1
        return {}
    if str(a).startswith("split_"): return act_split(b) if CFG.get("unsorted") else dict(error="장면별 폴더를 쓰고 있습니다")
    if sec is not None and sec not in SEC: return dict(error="없는 섹션입니다")
    if k is not None and k not in IDX: return dict(error="없는 사진입니다")
    P = STATE["picks"]; at = next((s for s, v in P.items() if k in v), None) if k else None; msg = ""
    if a == "pick":
        if at == sec: return {}
        if at: P[at].remove(k); msg = f"'{SEC[at]['name']}'에서 옮겨 왔습니다"
        P.setdefault(sec, []).append(k)
    elif a == "unpick":
        if not at: return {}
        P[at].remove(k)
    elif a == "swap":
        old = b.get("old"); v = P.get(sec, [])
        if old not in v: return dict(error="바꿀 사진이 선택돼 있지 않습니다")
        if at and k != old: return dict(error=f"이미 '{SEC[at]['name']}'에서 고른 사진입니다")
        v[v.index(old)] = k
    elif a == "order":
        v, i = P.get(sec, []), int(b["to"])
        if at != sec: return dict(error="선택된 사진이 아닙니다")
        v.remove(k); v.insert(max(0, i), k)
    elif a == "fill":
        taken = {x for v in P.values() for x in v}; v = P.setdefault(sec, [])
        for c in RES.get(sec, {}).get("cands", []):
            if len(v) >= STATE["targets"][sec]: break
            if c["id"] not in taken: v.append(c["id"])
    elif a == "target": STATE["targets"][sec] = max(0, min(80, int(b["n"])))
    elif a == "memo": STATE["memo"][k] = str(b.get("text", ""))[:500]
    elif a in ("run", "runall"):
        if JOB["sec"]: return dict(error="이미 분석하고 있습니다")
        q = [sec] if a == "run" else sorted((s for s in SEC if s not in RES or SEC[s].get("pool")), key=lambda s: bool(SEC[s].get("pool")))
        if a == "run" and SEC[sec].get("pool") and not all(s in RES for s in SEC if not SEC[s].get("pool")): return dict(error="이 섹션은 전체 분석 뒤에 후보를 뽑습니다")
        JOB.update(sec=q[0], queue=q, done=0, total=len(ids_of(q[0])), error="", t0=time.time(), all_t0=time.time(), all_done=0, all_total=sum(len(ids_of(s)) for s in q), secs=0, note="준비 중", halt=False, stopped=None, had=0, now_had=0)
        if b.get("fresh"): RES.pop(sec, None)
        threading.Thread(target=run, args=(q, bool(b.get("fresh"))), daemon=True).start(); REV[0] += 1; return {}
    else: return dict(error="모르는 동작입니다")
    save(b); return dict(msg=msg)


def photo_page(size):
    """사진을 원본·미리보기·작은 그림으로 보여 준다. 분석하지 않은 사진은 그때그때 줄인다."""
    def shrink_original(k, longest, quality): return to_jpeg(fit(open_photo(SRC / IDX[k]["path"]), longest), quality)
    def original(k): return (SRC / IDX[k]["path"]).read_bytes()
    def preview(k):
        ready = PREV / f"{k}.jpg"
        return ready.read_bytes() if ready.exists() else shrink_original(k, 2048, 88)
    def thumb(k):
        ready = DB.thumb(k)
        if ready is None: ready = shrink_original(k, 560, 82); DB.put_thumb(k, ready)
        return ready
    make = dict(orig=original, prev=preview, thumb=thumb)[size]
    return lambda rest, query: Reply(make(rest[0]), "image/jpeg", keep=3600) if rest and rest[0] in IDX else MISSING


def show_screen(rest, query): return Reply((HERE / "page.html").read_bytes(), "text/html; charset=utf-8")


def show_boot(rest, query):
    photos = [[k, *(m[x] for x in ("folder", "cam", "shot", "t", "w", "h"))] for k, m in IDX.items()]
    return Reply.data(dict(scenes=[[s["id"], s["name"]] for s in scenes.recipe()["scenes"]] if CFG.get("unsorted") else None, names=CFG.get("camera_names", {}), sections=CFG["sections"], total=CFG["total"], factor=CFG["candidate_factor"], photos=photos))


def show_state(rest, query):
    with L:
        if query.get("rev") == str(REV[0]): return Reply.data(dict(rev=REV[0]))
        have = {s: dict(cands=len(r["cands"]), seen=len(r["info"]), groups=len(r["groups"])) for s, r in RES.items()}
        return Reply.data(dict(rev=REV[0], **STATE, job=JOB, have=have, split=dict(done=SPLIT["done"], ready=bool(SPLIT["parts"])) if CFG.get("unsorted") else None))


def show_section(rest, query):
    with L: return Reply.data(RES.get(query.get("id"), dict(cands=[], info={}, groups=[])))


def show_split(rest, query):
    with L: return Reply.data(SPLIT["parts"])


def show_album(rest, query):
    """고른 사진들의 판정만 모아서."""
    with L: return Reply.data({k: {"bad": info["bad"], "ask": info["ask"]} for sec, v in STATE["picks"].items() for k in v if (info := RES.get(sec, {}).get("info", {}).get(k))})


def receive(sent):
    with L: return Reply.data(act(sent))


def already_open():
    """켜져 있는 화면의 주소. 없으면 None."""
    try:
        address = (WORK / "url.txt").read_text()
        with urllib.request.urlopen(address + "state", timeout=3): return address
    except (OSError, ValueError): return None


def main():
    show = "--open" in sys.argv
    if show and (address := already_open()): webbrowser.open(address); return
    saved = WORK / "key"
    if not saved.exists(): saved.write_text(secrets.token_hex(16))
    pages = {"": show_screen, "boot": show_boot, "state": show_state, "section": show_section, "split": show_split, "album": show_album} | {size: photo_page(size) for size in ("orig", "prev", "thumb")}
    server, address = Site(saved.read_text(), pages, receive).open(preferred=8780)
    (WORK / "url.txt").write_text(address)
    print(f"선택 화면: {address}", flush=True)
    if show: webbrowser.open(address)
    server.serve_forever()


if __name__ == "__main__":
    main()
