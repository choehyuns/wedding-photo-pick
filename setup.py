"""처음 한 번: 분석 모델을 받고(약 215MB) 사진 폴더와 설정이 맞는지 알려 준다.
맥에서는 더 정확한 Vision 도우미도 만든다.
실행: python -B setup.py          이미 받은 모델은 건너뛴다"""
import collections
import hashlib
import json
import pathlib
import platform
import shutil
import subprocess
import urllib.request

ROOT = pathlib.Path(__file__).parent.resolve()
MODELS = json.loads((ROOT / "models.json").read_text(encoding="utf8"))


def stop(reason):
    raise SystemExit(reason)


def fingerprint(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def get_model(model):
    target = ROOT / "models" / model["name"]
    if target.is_file() and fingerprint(target) == model["sha256"]:
        return print(f"  {model['name']}: 이미 있음")
    print(f"  {model['name']}: {model['megabytes']}MB 받는 중", flush=True)
    arriving = target.with_suffix(".받는중")
    with urllib.request.urlopen(model["url"], timeout=60) as remote, arriving.open("wb") as local:
        shutil.copyfileobj(remote, local, 1 << 20)
    if fingerprint(arriving) != model["sha256"]:
        arriving.unlink()
        stop(f"{model['name']} 파일이 예상과 다릅니다. 인터넷 연결을 확인하고 다시 실행하세요")
    arriving.replace(target)


def build_helper():
    """맥 전용. 만들 수 없으면 윈도우와 같은 방법으로 판정한다."""
    if platform.system() != "Darwin":
        return print("얼굴 판정: 공통 모델")
    if int(platform.mac_ver()[0].partition(".")[0]) < 15 or shutil.which("swiftc") is None:
        return print("얼굴 판정: 공통 모델 (macOS 15 이상에서 xcode-select --install 을 하고 다시 실행하면 더 정확한 맥 Vision 을 씁니다)")
    command = ["swiftc", "-O", ROOT / "faces.swift", "-o", ROOT / "bin" / "faces"]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        stop("맥 Vision 도우미를 만들지 못했습니다\n" + result.stderr)
    print("얼굴 판정: 맥 Vision")


def report():
    """폴더별 장수와 카메라를 보여 주고, 설정에 적힌 폴더가 실제로 있는지 본다."""
    from common import SRC, config, index
    if not SRC.is_dir():
        stop(f"설치는 끝났지만 사진 폴더가 없습니다: {SRC}\nsections.json 의 photos 를 고치세요")
    settings, photos = config(), index().values()
    folders, cameras = (collections.Counter(photo[key] for photo in photos) for key in ("folder", "cam"))
    if settings.get("unsorted"):
        print(f"사진 {len(photos)}장, 고를 장수 {settings['total']}장. 폴더와 상관없이 화면에서 장면을 나눕니다")
    wanted = {folder for section in settings["sections"] for folder in section.get("folders", [])}
    if not settings.get("unsorted"):
        print(f"사진 {len(photos)}장, 섹션 장수 합계 {sum(section['target'] for section in settings['sections'])}/{settings['total']}")
    for name, count in cameras.most_common():
        shots = sorted(photo["shot"] for photo in photos if photo["cam"] == name)
        print(f"  카메라 {name or '(정보 없음)'}: {count}장, {shots[0]}~{shots[-1]}")
    unknown = sum(photo.get("guess", False) for photo in photos)
    if unknown:
        print(f"  찍은 시각이 없는 사진 {unknown}장: 파일 시각으로 대신했습니다" + (". 장면 나누기가 부정확할 수 있습니다" if settings.get("unsorted") else ""))
    for name, count in sorted(folders.items()):
        print(f"  폴더 {name}: {count}장" + ("" if name in wanted or settings.get("unsorted") else "  <- 어느 섹션에도 없음"))
    absent = [] if settings.get("unsorted") else sorted(wanted - folders.keys())
    if absent and len(folders) <= 2:
        print("  사진이 장면별 폴더로 나뉘어 있지 않다면 sections.json 에 \"unsorted\": true 를 넣으세요")
    if absent:
        stop("설정에 적혔지만 없는 폴더: " + " / ".join(absent) + "\nsections.json 의 folders 를 고친 뒤 다시 실행하세요")
    print("준비 완료")


def main():
    import common   # 명령 창 글자 설정
    for folder in ("models", "bin"):
        (ROOT / folder).mkdir(exist_ok=True)
    print("분석 모델")
    for model in MODELS:
        get_model(model)
    build_helper()
    from vision import encoder
    encoder.phrases(["a photo"])
    report()


main()
