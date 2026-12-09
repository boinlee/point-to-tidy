# Point-to-Tidy 프로토타입

박스를 가리키면서 "이거 치워줘" 또는 "이거 (여기다) 담아줘"라고 말하면, 그 박스의 윤곽이 빛나며 대상으로 고정되고 정리 동작이 시작됩니다. 손바닥을 펴면 멈춥니다.
박스가 트레이 안에 들어가면 "정리 완료"를 표시합니다.

| 기능 | 모델 |
|---|---|
| 손 모양(가리키기 / 손바닥) | MediaPipe Gesture Recognizer (CPU) |
| 음성 "이거 치워줘" + '이거'를 말한 시각 | [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano), 한국어, 단어 타임스탬프 |
| 박스·트레이 찾기 | [Grounding DINO tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) (기본) 또는 YOLO11n 박스 검출기(같은 환경 200장으로 학습) |
| 박스 윤곽 | [BEN3](https://huggingface.co/PramaLLC/BEN3) 전경 분할 → 가장 큰 윤곽 → 빛나는 선 |

대상 고정 규칙: 음성에서 '이거'를 말한 시각 ±1.5초 안에 손끝이 가리키던 박스를 고릅니다. 트레이 안에 이미 있는 박스는 후보에서 뺍니다.

## 실행

```bash
cd /home/lerobot/Downloads/vision_task1/point_tidy_demo
.venv/bin/python point_tidy.py --source 0
```

- `q` 종료 · `r` 초기화 · `s` 수동 시작 (인식이 안 될 때 시연을 이어가는 비상용)
- 손짓만 쓰기: `--trigger gesture` (가리키기를 0.8초 유지하면 시작)
- 로봇 정책과 연결: `--on-start "실행 명령"`. 대상이 고정되면 이 명령을 실행하고, 손바닥을 펴면 그 프로세스에 SIGINT → SIGTERM을 보냅니다.
- 트레이가 보라색 수납함이면: `--tray-prompt "a purple storage bin."`
- 화면 저장: `--save out.mp4`

녹화 영상에 인식 결과 입히기 (최종 시연 영상):

```bash
.venv/bin/python point_tidy.py --source /home/lerobot/Downloads/KakaoTalk_20261125_130652094.mp4 \
  --trigger gesture --auto-target --no-window --save demo_overlay_raw.mp4
```

영상 파일에는 손이 없으므로 `--auto-target`이 "다음 정리 대상"을 자동으로 표시합니다. 화면에는 "녹화 영상에 인식 결과를 덧씌운 화면 (실시간 아님)"이 항상 표시됩니다.

손짓과 말이 담긴 영상 파일은 `--auto-target` 없이 그대로 넣으면 됩니다. 영상의 소리를 받아써서, 명령을 다 말한 영상 시각에 실시간과 같은 규칙(‘이거’ ±1.5초의 손끝 → 대상, ‘여기’ 때 손끝이 올라간 트레이 → 담을 곳)으로 판단합니다.

```bash
.venv/bin/python point_tidy.py --source pointing_example_src.mp4 --no-window --stride 2 --save out.mp4
```

녹화 영상을 앱 화면처럼 그리기 (박스·트레이 인식, 상태, 개수). 검출은 JSON에 저장해 두고 그리기만 다시 할 수 있습니다:

```bash
.venv/bin/python app_view.py --source demo.mp4 --cache dets.json --stride 3 --detect-only
.venv/bin/python app_view.py --source demo.mp4 --cache dets.json --save app_view.mp4
```

## 시연 순서 (제안)

1. **실시간 트리거 (웹캠):** 책상에 박스를 두고 `--source 0`으로 실행합니다. 가리키며 "이거 치워줘" → 박스 윤곽이 초록으로 빛나며 "치울 대상 고정" → 손바닥을 펴면 "정지". `--save live_trigger.mp4`로 녹화해 둡니다.
2. **로봇 정리 영상:** 시연 영상에 인식 결과를 입힌 화면입니다. 다음 정리 대상 하이라이트 → 트레이 안 개수 증가 → "정리 완료".
3. **설명할 때:** "손짓·음성으로 대상을 고정하는 부분(1)과, 로봇 정리 장면을 인식·추적하는 부분(2)을 각각 시연했다. 로봇 정책은 학습된 동작 하나(박스를 집어 트레이에 담기)이고, 두 부분을 `--on-start`로 잇는 실물 연결은 다음 단계"라고 말합니다. 2의 로봇 동작이 1의 손짓으로 시작된 것처럼 이어 붙이지 마세요.

## 환경

새 PC에서는:

```bash
python3 -m venv .venv
.venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -r requirements.txt
./setup.sh   # MediaPipe 손 모양 모델 다운로드
```

개발한 노트북에서는 `.venv`가 이 폴더 전용입니다. torch는 `/home/lerobot/models/pick_box_only1_bbox_work/venv`와 `/opt/physical-labs/venv`의 것을 읽기만 합니다(`zz_reuse_bbox_work_venv.pth`). 새로 설치한 것(mediapipe, transformers main, torchaudio, librosa)은 이 `.venv`에만 있고, 다른 환경은 바꾸지 않았습니다.

- 마이크는 PortAudio가 없어 `arecord`(ALSA)로 받습니다. 장치가 다르면 `--mic hw:3,0`처럼 지정하세요 (`arecord -l`로 확인).
- `third_party/ben3/ben3.py`는 BEN3 공식 코드 복사본입니다. 최신 transformers에서 가중치 이름이 바뀐 부분만 고쳤습니다(주석 `point_tidy_demo 수정`).
- GPU 메모리: 음성 약 1GB + Grounding DINO + BEN3. RTX 5070 Laptop 8GB에서 동작합니다.

## 확인한 것 / 하지 않은 것

- 확인: 로봇 정면 카메라 녹화와 위 시연 영상에서 박스·트레이 검출, BEN3 윤곽, 담긴 개수 세기. 음성 모델 로드와 단어 타임스탬프(영어 예제), '이거/치워' 판정 로직.
- 확인(2026-12-09): 웹캠 실시간으로 가리키며 "이거 담아줘" → 대상 고정, 손바닥 → 정지 (1회, `submission/03_결과데모_제출용/결과데모_웹캠실시간_손짓음성트리거.mp4`).
- **하지 않음:** 로봇 정책 연결(`--on-start`) 시험, 여러 번 반복한 성공률 측정.
- 시연 영상에는 사람의 손짓과 음성 명령이 없습니다. 영상 속 로봇 동작은 이 프로그램이 시작시킨 것이 아니므로, 손짓 트리거는 웹캠 실시간 화면으로 따로 보여 주세요.
- 손바닥 STOP은 프로그램이 실행한 프로세스만 멈춥니다. 로봇의 물리적 비상 정지를 대신하지 않습니다.
