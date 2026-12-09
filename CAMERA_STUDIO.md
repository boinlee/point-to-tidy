# 웹캠 지시 · 동작 선택 스튜디오

## 실행
`python web_server.py --port 8783` 실행 후 http://127.0.0.1:8783/ 를 Chrome 또는 Edge에서 엽니다.
1. 웹캠 켜기 → 카메라 권한 허용. 실제 `getUserMedia` 영상만 표시합니다.
2. 손을 보여 손끝 표시를 확인합니다. 음성으로 지시 버튼 → 마이크 허용 → 문장 확인.
3. 지시를 동작에 반영하거나 먼저 집을 박스를 직접 선택합니다.
4. 추천 동작 **트레이 들기**를 체크하면 마지막 단계에 추가됩니다.
5. 박스 순서 바꾸기 → 이 순서로 확정. 새로고침해도 계획은 유지됩니다.

앱에는 로봇 결과 영상을 자동 재생하는 버튼이 없습니다. 로봇 촬영본은 별도 MP4로 관리합니다.

## 구현 범위와 모델
- 브라우저: MediaPipe GestureRecognizer `0.10.22-rc.20250304`. 번들/WASM/공식 gesture_recognizer.task를 web/vendor에 포함. 21개 손 관절과 손짓을 실제 카메라 프레임에서 추론하고 검지 끝을 표시합니다.
- 음성: 브라우저 Web Speech API의 한국어 인식. 지원 여부를 확인하고, 권한·네트워크·무음 오류를 표시합니다. 브라우저의 인식 서비스가 인터넷을 사용할 수 있습니다. 기존 Python Cohere/Whisper 파이프라인과 별개의 브라우저 입력 기능입니다.
- 명령 반영: 한국어 좌/우 우선 문장과 트레이 들기 추가/제외를 처리하는 규칙입니다. 불분명한 “이거”의 물체를 손 좌표만으로 자동 확정하지 않으며, 사용자가 계획에서 대상을 선택합니다. 브라우저 손 모델은 박스·트레이 검출기가 아닙니다.
- 기존 Grounding DINO/YOLO 물체 검출, 학습 코드, Python 손짓·음성 결합 코드는 보존했습니다. 새 브라우저 카메라 화면에서 YOLO 검출이 자동 실행되는 것은 아닙니다.
- 저장: `/api/plan`, `.web-runtime/order_plan.json`. 두 박스 순서와 트레이 들기를 저장합니다. lift는 두 pick_and_place 단계 다음에 옵니다. 기존 robot_dispatched=false의 의미는 유지합니다. 계획 저장 자체는 로봇에 전송하거나 실제 수행을 검증하지 않습니다.
- 좌우 반전은 화면 표시만 바꿉니다. 실제 로봇 좌표계로 자동 변환하지 않습니다.

## 촬영 구성
앱 녹화: 웹캠 켜기 → 지시 → 왼쪽 먼저 선택 → 트레이 들기 추가 → 박스 순서 바꾸기 → 오른쪽/왼쪽/트레이 최종 계획 확정.
로봇 촬영: 오른쪽 박스 → 왼쪽 박스 → 트레이 들기 순서의 별도 촬영본 사용. 앱 녹화와 로봇 영상을 구분해 보관합니다. 새 통합 시험 성적으로 기존 촬영본을 집계하지 않습니다.

## 출처
- MediaPipe 공식 문서: https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer/web_js
- MediaPipe GitHub: https://github.com/google-ai-edge/mediapipe
- 브라우저 번들: https://www.npmjs.com/package/@mediapipe/tasks-vision/v/0.10.22-rc.20250304
- 모델: https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task
- Web Speech API: https://developer.mozilla.org/en-US/docs/Web/API/SpeechRecognition

## 모바일 화면
760px 이하에서 지시하기 / 동작 선택의 2단계 화면으로 전환됩니다. 모바일 데모는 390×844 레이아웃의 실제 조작 화면을 1080×1920 세로 영상으로 구성했습니다. 별도 휴대폰 접속용 공개 서버를 열지는 않습니다. localhost 웹캠 권한 환경에서 실행하며 모바일 레이아웃은 브라우저의 기기 미리보기로 확인할 수 있습니다.
