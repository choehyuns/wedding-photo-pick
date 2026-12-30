"""설치부터 내보내기까지 한 번 돌려 본다. 공개된 인물 사진(NASA, scikit-image 에 들어 있음)을 늘려서 쓴다.
실행: python tests/smoke.py     requirements.txt 와 scikit-image 가 필요하다"""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from PIL import Image, ImageEnhance
from skimage import data

REPO = pathlib.Path(__file__).resolve().parent.parent
KEEP_OUT = shutil.ignore_patterns("work", "env", ".git", "bin", "__pycache__", "._*")
for stream in (sys.stdout, sys.stderr):
    stream.reconfigure(encoding="utf8")


def photos(folder):
    """사진 24장: 두 폴더, 카메라 두 대, 조금씩 다른 구도와 밝기. 1장은 촬영 정보가 없고 1장은 옆으로 누워 있다."""
    face = Image.fromarray(data.astronaut()).resize((2400, 2400), Image.Resampling.LANCZOS)
    for number in range(24):
        place = folder / ("입장, 행진" if number < 12 else "가족")
        place.mkdir(parents=True, exist_ok=True)
        shift = number // 3 * 60
        shot = face.crop((shift, 0, 1600 + shift, 2400)) if number % 2 else face.crop((0, shift, 2400, 1600 + shift))
        shot = ImageEnhance.Brightness(shot).enhance(.8 + number % 5 * .1)
        facts = Image.Exif()
        if number:
            facts[272] = "Camera A" if number % 2 else "Camera B"
            facts.get_ifd(0x8769)[36867] = f"2026:01:01 12:{number // 3:02d}:{number % 3:02d}"
        if number == 5:
            shot, facts[274] = shot.rotate(90, expand=True), 6
        shot.save(place / f"사진 {number:02d}.jpg", quality=90, exif=facts)
    (folder / "가족" / "._사진 12.jpg").write_bytes(b"skip")


def run(tool, *command):
    done = subprocess.run([sys.executable, "-B", *command], cwd=tool, capture_output=True, encoding="utf8")
    print(done.stdout, done.stderr, sep="", flush=True)
    return done


def main(unsorted=False):
    root = pathlib.Path(tempfile.mkdtemp()) / "결혼 사진 고르기"
    tool = root / "도구"
    shutil.copytree(REPO, tool, ignore=KEEP_OUT)
    photos(root / "우리 사진")
    originals = {path: path.read_bytes() for path in (root / "우리 사진").rglob("*.jpg")}
    (tool / "sections.json").write_text(json.dumps({
        "photos": "우리 사진", "output": "보정본", "total": 3, "candidate_factor": 3, "clock_offset": {"window": 8},
        "sections": [
            {"id": "cover", "part": "표지", "name": "표지", "target": 1, "from_all": True, "pool": {"want": ["a portrait"], "avoid": ["an empty hall"], "top": 20}},
            {"id": "in", "part": "본식", "name": "입장: 신랑/신부?", "target": 1, "folders": ["입장, 행진"]},
            {"id": "family", "part": "식후", "name": "가족", "target": 1, "folders": ["가족"], "scenes": {"독사진": ["a portrait of a woman"], "단체": ["a group photo"]}},
        ], "unsorted": unsorted}, ensure_ascii=False), encoding="utf8")
    ready = run(tool, "setup.py")
    assert ready.returncode == 0 and "준비 완료" in ready.stdout, "설치 확인 실패"

    log = open(root / "server.log", "w", encoding="utf8")
    server = subprocess.Popen([sys.executable, "-B", "server.py"], cwd=tool, stdout=log, stderr=log)
    try:
        note = tool / "work" / "url.txt"
        for _ in range(60):
            if note.exists() and note.read_text():
                break
            time.sleep(1)
        site = note.read_text()

        def ask(page, sent=None):
            body = json.dumps(sent).encode() if sent else None
            with urllib.request.urlopen(site + page, body, timeout=60) as reply:
                return reply.read()

        for _ in range(30):   # 주소를 적은 뒤 문을 열기까지 잠깐 걸린다
            try:
                ask("state")
                break
            except urllib.error.URLError:
                time.sleep(1)
        begin = {"do": "split_run" if unsorted else "runall"}
        ask("act", begin)
        ask("act", {"do": "stop"})   # 중간에 멈췄다가 이어서 한다
        while (state := json.loads(ask("state")))["job"]["sec"]:
            time.sleep(1)
        assert state["job"]["stopped"] and not state["job"]["error"] and not state["have"], state["job"]
        print("멈춤", state["job"]["stopped"], state["job"]["done"])
        ask("act", begin)
        if unsorted:   # 장면 추천을 받고, 나누고 합치고 이름을 바꾼 뒤 고르기로 넘어간다
            while json.loads(ask("state"))["job"]["sec"]:
                time.sleep(1)
            parts = json.loads(ask("split"))
            assert sum(len(part["ids"]) for part in parts) == 24, parts
            big = max(parts, key=lambda part: len(part["ids"]))
            ask("act", {"do": "split_cut", "part": big["ids"][0], "id": big["ids"][1]})
            assert len(json.loads(ask("split"))) == len(parts) + 1
            for part in json.loads(ask("split"))[1:]:
                ask("act", {"do": "split_join", "part": part["ids"][0]})
            whole, = json.loads(ask("split"))
            ask("act", {"do": "split_cut", "part": whole["ids"][0], "id": whole["ids"][12]})
            for part, scene in zip(json.loads(ask("split")), ("groom_in", "group")):
                ask("act", {"do": "split_scene", "part": part["ids"][0], "scene": scene})
            ask("act", {"do": "split_done"})
        while (state := json.loads(ask("state")))["job"]["sec"]:
            assert server.poll() is None, "서버가 꺼짐"
            time.sleep(1)
        assert not state["job"]["error"], state["job"]["error"]
        assert state["job"]["all_done"] == 24, state["job"]
        found = {}
        for section in ("groom_in", "group") if unsorted else ("in", "family", "cover"):
            answer = json.loads(ask(f"section?id={section}"))
            assert answer["cands"], f"{section}: 후보 없음"
            for facts in answer["info"].values():
                for face in facts["faces"]:
                    found[face["eye"]] = found.get(face["eye"], 0) + 1
            ask("act", {"do": "fill", "sec": section})
        assert found.get("뜸", 0) > sum(found.values()) / 2, f"눈 판정이 이상함: {found}"
        for size in ("thumb", "prev", "orig"):
            assert ask(f"{size}/%EC%82%AC%EC%A7%84%2005")[:2] == b"\xff\xd8"
        print("눈 판정", found, "| 묶음", {name: value["groups"] for name, value in state["have"].items()})
        opened = subprocess.run([sys.executable, "-B", "-c", "import server; print(server.already_open())"], cwd=tool, capture_output=True, encoding="utf8")
        assert site in opened.stdout, opened.stderr
    finally:
        server.terminate()
        server.wait(20)
        log.close()
        print((root / "server.log").read_text(encoding="utf8"))
    if unsorted:
        chosen = json.loads((tool / "work" / "state.json").read_text(encoding="utf8"))
        assert sum(chosen["targets"].values()) == 3 and chosen["picks"]["group"], chosen
        shutil.rmtree(root.parent, ignore_errors=True)
        return print("장면 나누기 통과")
    out = run(tool, "export.py", "--write")
    assert out.returncode == 0, "내보내기 실패"
    assert len(list((root / "보정본").rglob("*.jpg"))) == 3 and (root / "보정본" / "보정_목록.csv").exists()
    assert run(tool, "export.py", "--write").returncode != 0, "이미 있는 폴더를 덮어씀"
    assert all(path.read_bytes() == before for path, before in originals.items()), "원본이 바뀜"
    if os.environ.get("CI"):
        print(f"::notice::{sys.platform} 통과: 눈 판정 {found}")
    print("모두 통과")
    shutil.rmtree(root.parent, ignore_errors=True)


if __name__ == "__main__":
    main(unsorted=True)
    main()
