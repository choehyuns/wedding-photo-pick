"""확정한 사진을 섹션별로 복사하고 업체용 CSV 를 만든 뒤 원본과 대조한다. 원본은 읽기만 하고, 이미 있는 폴더에는 쓰지 않는다.
실행: python -B export.py            검사만 한다
      python -B export.py --write    보정본_80장 폴더를 만든다"""
import csv, hashlib, json, re, shutil, sys
from common import HERE, SRC, WORK, config, index


def digest(p):
    with open(p, "rb") as f: return hashlib.file_digest(f, "sha256").hexdigest()


def safe(name):
    """윈도우에서 폴더 이름에 쓸 수 없는 글자를 바꾼다."""
    return re.sub(r'[\\/:*?"<>|\x00-\x1f]', "-", name).rstrip(". ") or "섹션"


def check(state, cfg, idx):
    bad, allp = [], [k for s in cfg["sections"] for k in state["picks"].get(s["id"], [])]
    if len(allp) != cfg["total"]: bad.append(f"고른 사진이 {len(allp)}장입니다({cfg['total']}장이어야 함)")
    for s in cfg["sections"]:
        n, t = len(state["picks"].get(s["id"], [])), state["targets"][s["id"]]
        if n != t: bad.append(f"{s['name']}: {n}/{t}장")
    twice = {k for k in allp if allp.count(k) > 1}
    if twice: bad.append(f"두 번 고른 사진: {', '.join(sorted(twice))}")
    seen = {}
    for k in allp:
        if k in idx: seen.setdefault(digest(SRC / idx[k]["path"]), set()).add(k)
        else: bad.append(f"원본을 찾을 수 없음: {k}")
    bad += [f"파일 이름만 다르고 내용이 같은 사진: {', '.join(sorted(v))}" for v in seen.values() if len(v) > 1]
    return bad


def export(state, cfg, idx, out):
    if out.exists(): raise SystemExit(f"이미 있는 폴더라 덮어쓰지 않았습니다: {out}")
    out.mkdir()
    rows = []
    for i, s in enumerate((s for s in cfg["sections"] if state["picks"].get(s["id"])), 1):   # 빈 섹션은 번호도 건너뛴다
        v = state["picks"][s["id"]]
        d = out / f"{i:02d}_{safe(s['name'])}"; d.mkdir()
        for n, k in enumerate(v, 1):
            src = SRC / idx[k]["path"]; dst = d / src.name
            if dst.exists(): dst = d / f"{k}{src.suffix}"   # 폴더가 달라 이름만 같은 사진
            shutil.copy2(src, dst)
            if digest(src) != digest(dst): raise SystemExit(f"복사본이 원본과 다릅니다: {dst}")
            rows.append([s["name"], n, dst.name, state["memo"].get(k, "")])
    with open(out / "보정_목록.csv", "w", encoding="utf-8-sig", newline="") as f: csv.writer(f).writerows([["섹션", "순번", "원본 파일명", "메모"], *rows])
    n = sum(1 for p in out.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg") and not p.name.startswith("._"))
    if n != len(rows): raise SystemExit(f"복사된 사진이 {n}장입니다({len(rows)}장이어야 함)")
    return n


if __name__ == "__main__":
    st, cfg, idx = json.loads((WORK / "state.json").read_text(encoding="utf8")), config(), index()
    bad = check(st, cfg, idx)
    if bad: sys.exit("아직 내보낼 수 없습니다.\n- " + "\n- ".join(bad))
    print("검사 통과: 장수, 섹션별 목표, 중복")
    if "--write" in sys.argv:
        out = HERE.parent / cfg.get("output", "보정본_80장"); print(f"{export(st, cfg, idx, out)}장 복사, 원본과 모두 일치: {out}")
