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
