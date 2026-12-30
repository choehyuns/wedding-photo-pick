"""얼굴마다 눈·방향·상태를 본다.

- MacFaces: 맥 내장 Vision(faces.swift 로 만든 bin/faces). 더 정확해서 쓸 수 있으면 이것을 쓴다.
- CommonFaces: 윈도우를 포함해 어디서나 되는 방법. 작은 눈 판정 모델과 눈·코 자리로 어림한다.

둘 다 review() 가 {"faces": [얼굴마다 dict 또는 None], "humans": 수, "aes": 미적 점수 또는 None} 을 돌려준다."""
import json
import os
import platform
import subprocess
import threading

import cv2
import numpy as np
import onnxruntime

from common import HERE, WORK
from vision import MODEL_DIR, to_jpeg

HELPER = HERE / "bin" / "faces"
TILE = 384              # 맥 도우미에 넘기는 얼굴 조각 크기
EYE, EYE_REACH = 32, 1.2   # 눈 모델 입력 크기, 두 눈 사이 거리의 몇 배를 잘라 볼지
TURN = 1.6              # 코가 가운데서 벗어난 정도를 고개 돌린 각도(라디안)로 바꾸는 값


class MacFaces:
    """도우미를 스레드마다 하나씩 띄워 두고 계속 쓴다."""

    def __init__(self):
        self.mine = threading.local()

    def helper(self):
        running = getattr(self.mine, "helper", None)
        if running is None or running.poll() is not None:
            pipe = subprocess.PIPE
            running = self.mine.helper = subprocess.Popen([HELPER], stdin=pipe, stdout=pipe, stderr=subprocess.DEVNULL, encoding="utf8")
        return running

    @staticmethod
    def tile(image, box):
        left, top, width, height = box
        side = int(2 * max(width, height))
        if side < min(image.shape[:2]):
            image = cv2.getRectSubPix(image, (side, side), (left + width / 2, top + height / 2))
        return cv2.resize(image, (TILE, TILE), interpolation=cv2.INTER_AREA if side > TILE else cv2.INTER_CUBIC)

    def review(self, image, preview, boxes, marks):
        strip = "-"
        if boxes:
            strip = WORK / "tmp" / f"{threading.get_ident()}.jpg"
            strip.write_bytes(to_jpeg(np.hstack([self.tile(image, box) for box in boxes]), 95))
        helper = self.helper()
        helper.stdin.write(f"{preview}\t{strip}\n")
        helper.stdin.flush()
        seen = json.loads(helper.stdout.readline())
        if "error" in seen:
            raise ValueError(f"{preview.stem}: {seen['error']}")
        return {"faces": seen["faces"], "humans": len(seen["humans"]), "aes": seen.get("aes")}

    def close(self):
        running = getattr(self.mine, "helper", None)
        if running:
            running.stdin.close()
            running.wait(5)
            self.mine.helper = None


class CommonFaces:
    def __init__(self):
        self.model = onnxruntime.InferenceSession(MODEL_DIR / "eyes.onnx", providers=["CPUExecutionProvider"])

    def shut(self, image, eyes):
        """두 눈이 감겼을 가능성(0~1). 얼굴이 기울었으면 바로 세워서 본다."""
        across = eyes[1] - eyes[0]
        apart = max(float(np.hypot(*across)), 1.0)
        tilt = float(np.degrees(np.arctan2(across[1], across[0])))
        answers = []
        for x, y in eyes:
            turn = cv2.getRotationMatrix2D((float(x), float(y)), tilt, EYE / (apart * EYE_REACH))
            turn[:, 2] += EYE / 2 - x, EYE / 2 - y
            patch = cv2.warpAffine(image, turn, (EYE, EYE), flags=cv2.INTER_AREA).astype(np.float32)
            answers.append(self.model.run(None, {"input.1": (patch.transpose(2, 0, 1)[None] - 127) / 255})[0].ravel()[0])
        return float(np.mean(answers))

    def review(self, image, preview, boxes, marks):
        faces = []
        for points in marks:
            eyes, nose = points[:2], points[2]
            across = eyes[1] - eyes[0]
            aside = float((nose - eyes.mean(0)) @ across / max(float(across @ across), 1.0))
            faces.append({"yaw": aside * TURN, "lm": 1, "q": 1 - abs(aside * TURN), "shut": self.shut(image, eyes)})
        return {"faces": faces, "humans": len(faces), "aes": None}

    def close(self):
        """따로 띄운 것이 없다."""


def choose():
    """WEDDING_FACES=common 으로 맥에서도 윈도우 방식을 시험할 수 있다."""
    use_mac = platform.system() == "Darwin" and HELPER.exists() and os.environ.get("WEDDING_FACES") != "common"
    return MacFaces() if use_mac else CommonFaces()
