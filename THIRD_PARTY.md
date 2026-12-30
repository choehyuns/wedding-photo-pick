# 함께 쓰는 외부 자료

저장소에는 넣지 않고, `setup.py` 와 `requirements.txt` 로 각자 내려받는다.

| 자료 | 쓰는 곳 | 사용 조건 |
|---|---|---|
| [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (OpenCV Zoo) | 얼굴 찾기 | MIT |
| [open-closed-eye-0001](https://github.com/openvinotoolkit/open_model_zoo/tree/master/models/public/open-closed-eye-0001) (Intel Open Model Zoo) | 눈 감음 판정(맥 Vision 을 못 쓸 때) | Apache 2.0 |
| [SigLIP base patch16-224](https://huggingface.co/google/siglip-base-patch16-224) (Google), [ONNX 변환본](https://huggingface.co/Xenova/siglip-base-patch16-224) | 사진·문장 비교 | Apache 2.0 |
| numpy, opencv-python-headless, onnxruntime, tokenizers, Pillow | 계산과 사진 읽기 | 각 패키지의 라이선스 |
