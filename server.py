"""선택 화면. 이 컴퓨터 안(127.0.0.1)에서만 열리고, 주소에 든 열쇠가 있어야 한다. 원본은 읽기만 한다.
실행: python -B server.py          주소를 출력한다
      python -B server.py --open   브라우저도 연다. 이미 켜져 있으면 화면만 연다"""
import json, secrets, shutil, sys, threading, time, traceback, urllib.request, webbrowser
sys.dont_write_bytecode = True
import engine
from vision import fit, open_photo, to_jpeg
from web import MISSING, Reply, Site
from common import HERE, PREV, SRC, WORK, Store, config, index, save_json

CFG, IDX, DB, L = config(), index(), Store(), threading.RLock()
SEC = {s["id"]: s for s in CFG["sections"]}
STATE_F = WORK / "state.json"
STATE = json.loads(STATE_F.read_text(encoding="utf8")) if STATE_F.exists() else dict(targets={s["id"]: s["target"] for s in CFG["sections"]}, picks={}, memo={}, saved=None)
RES, JOB = {}, dict(queue=[], all_done=0, all_total=0, all_t0=0, sec=None, done=0, total=0, note="", error="", t0=0, secs=0)
REV = [1]
for k in SEC:
    f = WORK / f"result_{k}.json"
    if f.exists(): RES[k] = json.loads(f.read_text(encoding="utf8"))


def ids_of(sec): return [k for k, m in IDX.items() if m["folder"] in SEC[sec].get("folders", [])]


def save(what):
    """누를 때마다 저장한다. 직전 상태는 state.bak.json, 누른 기록은 history.jsonl 에 남는다."""
    if STATE_F.exists(): shutil.copyfile(STATE_F, WORK / "state.bak.json")
    STATE["saved"] = time.strftime("%H:%M:%S"); save_json(STATE_F, STATE); REV[0] += 1
    with open(WORK / "history.jsonl", "a", encoding="utf8") as h: h.write(json.dumps(dict(at=time.strftime("%Y-%m-%d %H:%M:%S"), **what), ensure_ascii=False) + "\n")


def count(sec): return max(SEC[sec].get("cand_min", 0), CFG["candidate_factor"] * max(1, STATE["targets"][sec]))


def work(sec, fresh):
    ids = ids_of(sec); spec = SEC[sec].get("pool")
    if spec:   # 표지·엔딩은 이미 분석한 사진에서 추린다
        rows = DB.get(list(IDX)); ids = engine.pool(rows, IDX, spec); rows = {k: rows[k] for k in ids}; r = engine.pick(ids, rows, IDX, CFG, count(sec))
        with L: RES[sec] = r; JOB.update(total=len(ids), done=len(ids)); REV[0] += 1
    else:
        if fresh: DB.forget(ids)
        def on(done):
            rows = DB.get(ids); r = engine.pick(list(rows), rows, IDX, CFG, count(sec), SEC[sec].get("scenes"))
            with L: RES[sec] = r; JOB.update(done=done, note="묶고 후보 고르는 중" if done == len(ids) else "얼굴·눈·초점·노출 보는 중", secs=round(time.time() - JOB["t0"], 1)); REV[0] += 1
        engine.analyze(DB, IDX, ids, max(6, len(ids) // 50), on)
    save_json(WORK / f"result_{sec}.json", RES[sec])


def run(queue, fresh):
    """섹션을 차례로 분석한다. 한 섹션이 멈춰도 오류를 남기고 다음으로 넘어간다."""
    errors = []
    for sec in queue:
        n = len(ids_of(sec))
        with L: JOB.update(sec=sec, done=0, total=n, t0=time.time(), secs=0, note="준비 중", queue=JOB["queue"][1:]); REV[0] += 1
        try: work(sec, fresh)
        except Exception as e: traceback.print_exc(); errors.append(f"{SEC[sec]['name']}: {e}")
        with L: JOB.update(last=sec, secs=round(time.time() - JOB["t0"], 1), all_done=JOB["all_done"] + n, error=", ".join(errors)); REV[0] += 1
    with L: JOB.update(sec=None, queue=[], all_secs=round(time.time() - JOB["all_t0"], 1)); REV[0] += 1


def act(b):
    """화면에서 온 동작 하나. 돌려주는 msg 는 화면에 잠깐 보인다."""
    a, sec, k = b.get("do"), b.get("sec"), b.get("id")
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
        JOB.update(sec=q[0], queue=q, done=0, total=len(ids_of(q[0])), error="", t0=time.time(), all_t0=time.time(), all_done=0, all_total=sum(len(ids_of(s)) for s in q), secs=0, note="준비 중")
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
    return Reply.data(dict(names=CFG.get("camera_names", {}), sections=CFG["sections"], total=CFG["total"], factor=CFG["candidate_factor"], photos=photos))


def show_state(rest, query):
    with L:
        if query.get("rev") == str(REV[0]): return Reply.data(dict(rev=REV[0]))
        have = {s: dict(cands=len(r["cands"]), seen=len(r["info"]), groups=len(r["groups"])) for s, r in RES.items()}
        return Reply.data(dict(rev=REV[0], **STATE, job=JOB, have=have))


def show_section(rest, query):
    with L: return Reply.data(RES.get(query.get("id"), dict(cands=[], info={}, groups=[])))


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
    pages = {"": show_screen, "boot": show_boot, "state": show_state, "section": show_section} | {size: photo_page(size) for size in ("orig", "prev", "thumb")}
    server, address = Site(saved.read_text(), pages, receive).open(preferred=8780)
    (WORK / "url.txt").write_text(address)
    print(f"선택 화면: {address}", flush=True)
    if show: webbrowser.open(address)
    server.serve_forever()


if __name__ == "__main__":
    main()
