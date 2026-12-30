"""경로·설정·저장소. 원본 폴더는 읽기만 한다. 만드는 파일은 모두 이 폴더의 work 안에 둔다."""
import datetime, json, os, pathlib, sqlite3, sys, threading, unicodedata

for stream in (sys.stdout, sys.stderr): stream.reconfigure(encoding="utf8", errors="replace")   # 윈도우 명령 창에서 한글 때문에 멈추지 않게

HERE = pathlib.Path(__file__).resolve().parent
CFG0 = json.loads((HERE / "sections.json").read_text(encoding="utf8"))
SRC, WORK = HERE.parent / CFG0.get("photos", "본식 사진"), HERE / "work"   # 사진 폴더는 이 폴더 옆에 둔다
PREV = WORK / "preview"
for p in (PREV, WORK / "tmp"): p.mkdir(parents=True, exist_ok=True)
nfc = lambda s: unicodedata.normalize("NFC", s)   # 맥 폴더 이름은 자모가 풀려 있을 수 있어 비교할 때만 합친다


def save_json(path, data):
    """임시 파일에 다 쓴 뒤 바꿔치기해서, 도중에 꺼져도 이전 내용이 남는다."""
    t = path.with_name(path.name + ".tmp")
    with open(t, "w", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1); f.flush(); os.fsync(f.fileno())
    os.replace(t, path)


def share_out(total, shares):
    """전체 장수를 비율대로 나눈다. 남는 장수는 소수점이 큰 쪽부터 준다."""
    whole = sum(shares.values()) or 1; exact = {k: total * v / whole for k, v in shares.items()}; out = {k: int(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: out[k] - exact[k])[:max(0, total - sum(out.values()))]: out[k] += 1
    return out


SPLIT_F, SCENE = WORK / "scenes.json", "장면/"


def config():
    """섹션 설정. unsorted 이면 folders 대신 scenes.json 의 장면으로 섹션을 만든다. 사진이 없는 장면에는 장수를 주지 않는다."""
    cfg = json.loads((HERE / "sections.json").read_text(encoding="utf8"))
    if not cfg.get("unsorted"): return cfg
    r = json.loads((HERE / "scenes.json").read_text(encoding="utf8")); saved = json.loads(SPLIT_F.read_text(encoding="utf8")) if SPLIT_F.exists() else {}
    used = {p["scene"] for p in saved["parts"]} if saved.get("done") else {s["id"] for s in r["scenes"]}
    ends = r["first"]["target"] + r["last"]["target"]; n = share_out(max(0, cfg["total"] - ends), {s["id"]: s["share"] for s in r["scenes"] if s["id"] in used})
    cfg["sections"] = [r["first"], *(dict(id=s["id"], part=s["part"], name=s["name"], target=n.get(s["id"], 0), folders=[SCENE + s["name"]]) for s in r["scenes"]), r["last"]]
    return cfg


def index():
    """사진 목록 {id: {path, folder, cam, t, w, h}}. '._' 파일과 icon 은 뺀다. 파일 이름이 전부 달라 이름을 id 로 쓴다."""
    f = WORK / "index.json"
    if f.exists(): return json.loads(f.read_text(encoding="utf8"))
    from PIL import Image
    if not SRC.is_dir(): raise SystemExit(f"사진 폴더가 없습니다: {SRC}\nsections.json 의 photos 를 확인하세요")
    off, out = config()["clock_offset"], {}
    for d, ds, fs in os.walk(SRC):
        ds.sort()
        for n in sorted(fs):
            if n.startswith("._") or not n.lower().endswith((".jpg", ".jpeg")): continue
            p = os.path.join(d, n); im = Image.open(p); e = im.getexif(); x = e.get_ifd(0x8769); k = nfc(os.path.splitext(n)[0])
            base, i = k, 2
            while k in out: k = f"{base}~{i}"; i += 1   # 다른 폴더에 같은 이름의 사진이 있을 때
            try: t = datetime.datetime.strptime(x[36867], "%Y:%m:%d %H:%M:%S").timestamp() + float("0." + ((x.get(37521) or "").strip() or "0"))
            except (KeyError, ValueError): t, x = os.path.getmtime(p), None   # 찍은 시각이 없으면 파일 시각으로 대신한다
            cam = str(e.get(272, "")).strip()
            size = im.size[::-1] if e.get(274, 1) >= 5 else im.size   # 옆으로 누워 저장된 사진
            out[k] = dict(path=os.path.relpath(p, SRC), folder=nfc(pathlib.Path(d).relative_to(SRC).as_posix()), cam=cam, t=t + off.get(cam, 0), shot=datetime.datetime.fromtimestamp(t).strftime("%H:%M:%S"), w=size[0], h=size[1], **({} if x else {"guess": True}))
    save_json(f, out)
    return out


class Store:
    """분석 결과와 작은 그림을 담는 sqlite 파일 하나."""
    def __init__(self):
        self.c = sqlite3.connect(WORK / "feat.db", check_same_thread=False); self.l = threading.Lock()
        self.c.execute("create table if not exists photo(id text primary key, js text, emb blob, frame blob)")
        self.c.execute("create table if not exists thumb(id text primary key, jpg blob)")
    def put(self, rows, thumbs):
        with self.l, self.c:
            self.c.executemany("insert or replace into photo values(?,?,?,?)", rows); self.c.executemany("insert or replace into thumb values(?,?)", thumbs)
    def get(self, ids):
        with self.l: return {r[0]: r for i in range(0, len(ids), 500) for r in self.c.execute(f"select * from photo where id in ({','.join('?' * len(ids[i:i + 500]))})", ids[i:i + 500])}
    def forget(self, ids):
        with self.l, self.c: self.c.executemany("delete from photo where id=?", [(i,) for i in ids])
    def thumb(self, k):
        with self.l: r = self.c.execute("select jpg from thumb where id=?", (k,)).fetchone()
        return r and r[0]
    def put_thumb(self, k, b):
        with self.l, self.c: self.c.execute("insert or replace into thumb values(?,?)", (k, b))
