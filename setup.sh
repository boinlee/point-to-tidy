#!/usr/bin/env bash
# MediaPipe 손 모양 모델을 받습니다. 나머지 모델(Hugging Face)은 처음 실행할 때 자동으로 받습니다.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p models
curl -fL -o models/gesture_recognizer.task \
  https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task
echo "models/gesture_recognizer.task 준비 완료"
