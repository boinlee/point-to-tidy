# [제출용] Point-to-Tidy — 가리키고 말하면 로봇이 치운다

LeKiwi 박스 정리 로봇에 손짓·음성 트리거와 대상 윤곽 하이라이트를 붙인 비전 프로젝트 프로토타입입니다.
박스를 가리키며 "이거 치워줘"라고 말하면 그 박스를 대상으로 고정하고, 윤곽을 빛나게 표시합니다. 박스가 트레이에 담기면 "정리 완료"를 보여 줍니다.

| 항목 | 위치 |
|---|---|
| 01 소스코드 | `01_소스코드_제출용.zip` (커밋 335da93) · 저장소 https://github.com/boinlee/point-to-tidy (비공개) |
| 02 데이터셋 경로 | `02_데이터셋_경로_제출용.md` |
| 03 결과 데모 | `03_결과데모_제출용/` — 웹캠 실시간 트리거 영상, 휴대폰 “이거 여기다 담아줘” 예시 영상, 인식 오버레이 영상 2편, 정지 화면 11장, 설명 |
| 04 발표자료 | `04_발표자료_제출용/` — 원본 링크와 미리보기 PDF |
| 05 앱 화면 | `05_앱화면_제출용/` — 명령 애니메이션과 결과 영상을 묶은 앱 화면 · https://claude.ai/artifact/9TZKuTecqdjmUEJQiZYuaf |

## 실행 요약

```bash
unzip 01_소스코드_제출용.zip && cd point-to-tidy
python3 -m venv .venv
.venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -r requirements.txt
./setup.sh
.venv/bin/python point_tidy.py --source 0          # 웹캠 실시간
```

## 결과 요약

- 웹캠 영상은 실시간 실행을 그대로 녹화했습니다. 가리키며 "이거 담아줘" → 대상 고정 → 손바닥 정지까지 1회 확인했습니다.
- 휴대폰 지시 영상: "이거 여기다 담아줘"에서 박스와 담을 트레이를 함께 고정했습니다.
- 로봇 정리·정면 카메라 영상: 로봇 제어 연결 전 녹화본에 인식을 적용해 다음 대상 윤곽, 트레이 안 개수, "정리 완료"를 표시했습니다.
- 다음 단계: 학습한 정리 정책 연결(`--on-start`), 자동 라벨로 검출 모델 LoRA 미세조정, 반복 시험으로 성공률 측정.
