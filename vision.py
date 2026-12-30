"""사진 읽기와 특징 계산.

- Encoder: 사진과 영어 문장을 같은 공간의 벡터로 바꾼다(SigLIP). 내용이 비슷하면 값이 가깝다.
- outline: 윤곽선이 어느 자리에 어느 방향으로 놓였는지를 적은 벡터. 밝기나 색이 조금 달라도 같은 구도를 알아본다."""
import functools
import io

import cv2
import numpy as np
import onnxruntime
from PIL import Image, ImageOps

from common import HERE

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)   # 쓰지 않는 가속 장치 안내는 숨긴다
MODEL_DIR = HERE / "models"
CELLS, BINS = 8, 8          # 사진을 8x8 칸으로 나누고 칸마다 윤곽선 방향 8가지를 센다


def open_photo(path):
    """회전 정보를 반영한 BGR 배열."""
    with Image.open(path) as photo:
        upright = ImageOps.exif_transpose(photo).convert("RGB")
    return cv2.cvtColor(np.asarray(upright), cv2.COLOR_RGB2BGR)


def fit(image, longest):
    height, width = image.shape[:2]
    if max(height, width) <= longest:
        return image
    ratio = longest / max(height, width)
    return cv2.resize(image, (round(width * ratio), round(height * ratio)), interpolation=cv2.INTER_AREA)


def to_jpeg(image, quality):
    buffer = io.BytesIO()
    Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


def unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-9)


def outline(image):
    gray = cv2.cvtColor(cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (0, 0), 1.2).astype(np.float32)
    dx, dy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    strength, angle = cv2.cartToPolar(dx, dy)
    direction = np.floor(np.mod(angle, np.pi) / np.pi * BINS).astype(int) % BINS
    row, col = np.indices(gray.shape) * CELLS // 128
    slot = (row * CELLS + col) * BINS + direction
    histogram = np.bincount(slot.ravel(), strength.ravel(), CELLS * CELLS * BINS).reshape(-1, BINS)
    histogram = np.sqrt(histogram / (histogram.sum(1, keepdims=True) + histogram.sum() / CELLS ** 2 * .3 + 1e-6))
    return unit((histogram - histogram.mean()).ravel()).astype(np.float32)


class Encoder:
    SIDE, WORDS = 224, 64   # 모델이 정해 둔 입력 크기

    def __init__(self):
        self._phrases = {}

    @functools.cached_property
    def _eye(self):
        return self._load("vision_model_quantized.onnx", threads=6)

    def _load(self, name, threads=0):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        return onnxruntime.InferenceSession(MODEL_DIR / name, options, providers=["CPUExecutionProvider"])

    def _ask(self, model, batch):
        return unit(model.run(["pooler_output"], {model.get_inputs()[0].name: batch})[0]).astype(np.float32)

    def prepare(self, image):
        """사진 한 장을 모델 입력으로. 값은 -1~1, 순서는 색(RGB)·세로·가로."""
        return cv2.dnn.blobFromImage(cv2.resize(image, (self.SIDE, self.SIDE), interpolation=cv2.INTER_AREA), 1 / 127.5, mean=(127.5,) * 3, swapRB=True)

    def photos(self, prepared):
        return self._ask(self._eye, np.concatenate(prepared))

    def phrases(self, sentences):
        missing = sorted(set(sentences) - self._phrases.keys())
        if missing:
            import tokenizers
            splitter = tokenizers.Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
            splitter.enable_truncation(self.WORDS)
            splitter.enable_padding(length=self.WORDS, pad_id=1, pad_token="</s>")
            batch = np.array([found.ids for found in splitter.encode_batch(missing)], dtype=np.int64)
            self._phrases |= dict(zip(missing, self._ask(self._load("text_model_quantized.onnx"), batch)))
        return np.array([self._phrases[sentence] for sentence in sentences])


encoder = Encoder()
