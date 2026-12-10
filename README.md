# Point-to-Tidy

**앱 바로가기: https://point-to-tidy.vercel.app**

## 시연영상 (지시 → 앱 화면 → 로봇 연동)

[![시연영상: 지시 → 앱 화면 → 로봇 연동](demo/demo_preview.jpg)](demo/demo_instruction_app_robot.mp4)

▶ [시연영상 보기 (55초, 무음)](demo/demo_instruction_app_robot.mp4)

1. **지시** — 박스를 가리키며 "이거 여기다 담아줘"라고 말하면 대상 박스와 담을 트레이가 선택됩니다.
2. **앱 화면** — 집을 박스 순서와 추천 동작(트레이 들기)을 고르고 계획을 확정합니다.
3. **로봇 연동** — 확정한 순서대로 로봇이 박스를 트레이에 담고 "정리 완료"를 표시합니다.

> 사람 얼굴이 나오는 웹캠 시연 영상·사진과 발표자료의 웹캠 슬라이드는 공개 저장소에서 뺐습니다.

---

# 현재 앱: 웹캠 지시 · 동작 선택

웹캠 켜기 → 손짓·음성 지시 → 동작 선택 → 트레이 들기 추가 → 박스 순서 변경 → 계획 확정.
로봇 실행 영상은 앱 내 플레이어에서 재생하지 않고 별도 촬영본으로 관리합니다.
브라우저 손짓 모델과 WASM은 ZIP에 포함되어 있습니다. 실제 카메라 및 마이크 권한은 사용자가 허용해야 합니다.
음성은 브라우저 Web Speech API이며 지원 브라우저와 인터넷 연결이 필요할 수 있습니다.
브라우저 손짓 추적과 Python 물체 검출 파이프라인의 차이, 구현 범위와 출처는 CAMERA_STUDIO.md를 확인하세요.

실행: `python web_server.py --port 8783` → http://127.0.0.1:8783/

---

# Point-to-Tidy 소스코드

## 실행
point-to-tidy 폴더에서 python web_server.py --port 8783 실행 후 http://127.0.0.1:8783 접속.
Windows에서는 웹 UI와 결과 재생이 가능합니다. 실시간 인식에는 requirements.txt의 패키지와 모델 파일이 필요하며 기존 음성 입력은 Linux ALSA arecord를 사용합니다.
시연 화면은 결과 재생 모드입니다. 실제 로봇 실행부 연결은 point_tidy.py의 --on-start 훅을 사용합니다.

## 코드 구성
- point_tidy.py, gesture.py, voice.py, highlight.py: 장면·손짓·음성 인식과 지시 결합.
- web_server.py, web/: 로컬 앱과 결과 영상. 최신 시연 목록 반영.
- video_processing/: 추가 촬영 영상의 인식·렌더링 코드와 로그.
- training/original/: 실제 사용한 데이터 제작·라벨 검수·학습·검증 원본 코드 12개.
- training/args.yaml: YOLO11n 학습 설정 기록.

## 학습 데이터와 재실행 경로
원본 pick_box_only1 100에피소드 중 20개에서 200장 추출.
학습 15에피소드·150장 / 검증 5에피소드·50장. 서로 다른 에피소드로 분할했습니다.
COCO 사전학습 YOLO11n의 백본과 검출부를 box/pallet 2개 클래스에 100에포크 전이학습했습니다.
별도 6에피소드·48장은 정답 기반 점수 없이 시각 검토했습니다.
학습 이미지·라벨·가중치·로그는 함께 제출하는 07_학습데이터.zip에 들어 있습니다.
압축을 풀면 Point-to-Tidy_학습데이터/01_학습데이터_200장 아래 images, labels, data.yaml을 확인할 수 있습니다.
training/original은 실제 실험 코드로 Linux의 /home/lerobot/... 경로를 보존했습니다. 다른 PC에서 실행할 때 train_detector.py의 data와 project, data.yaml의 데이터 루트를 압축을 푼 위치로 변경해야 합니다.
학습에는 ultralytics와 GPU에 맞는 PyTorch가 필요합니다. 가중치와 로그는 데이터 ZIP의 04_학습결과_YOLO11n 폴더에 있습니다.

## 모델 원문
- https://huggingface.co/IDEA-Research/grounding-dino-tiny
- https://huggingface.co/Ultralytics/YOLO11
- https://huggingface.co/PramaLLC/BEN3
- https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano
- https://huggingface.co/Systran/faster-whisper-small
- https://github.com/google-ai-edge/mediapipe
- https://huggingface.co/docs/lerobot/index

추가 시연 영상은 Whisper small의 음성 전사와 해당 영상 조건에 맞춘 손끝 추정을 사용했습니다. 기존 라이브 파이프라인과 구분합니다.


## 작업 순서 변경 기능
작업 순서 탭에서 화면 기준 왼쪽/오른쪽 박스를 우선 선택하거나 순서를 맞바꿀 수 있습니다. 수정 취소와 확정, 새로고침 후 유지, JSON 내려받기를 지원합니다.
GET /api/plan, POST /api/plan. 서버 .web-runtime/order_plan.json에 저장합니다. 순서 중복과 알 수 없는 ID, 오래된 revision을 거절합니다. 현재 인식 프로세스가 실행 중이면 저장을 거절합니다.
actions는 pick_and_place와 object_id, destination_id를 순서대로 담습니다. 이것은 작업계획 저장 기능이며 실제 로봇으로 실행 명령을 보내지 않습니다. 실행부가 이 배열을 읽어 처리하는 연동은 별도로 필요합니다.
examples/order_left_first.json에서 출력 예시를 확인할 수 있습니다.
추가 10초 데모는 실제 앱을 조작한 전·후·저장 화면 캡처를 연결한 영상이며 실제 로봇의 왼쪽 우선 집기 검증 영상이 아닙니다.
