"""화면에 보이는 문구·색·글꼴을 한곳에 모았다. UI를 손볼 때는 이 파일만 고치면 된다.

색은 OpenCV 순서(B, G, R)다.
"""

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_SMALL = 18  # 640px 너비 기준. 큰 화면에서는 자동으로 키운다(최대 2.2배).
FONT_BANNER = 40

COLORS = {
    "box": (200, 200, 200),       # 아직 치우지 않은 박스 테두리
    "candidate": (80, 220, 255),  # 가리킨 박스 / 다음 정리 대상 (빛나는 윤곽)
    "locked": (60, 255, 120),     # 고정된 대상, 트레이 안 박스, 완료 배너
    "stop": (60, 60, 255),        # 정지
    "tray": (255, 200, 120),      # 트레이 테두리
}

TEXT = {
    "window": "Point-to-Tidy",
    "ready": "준비 완료. 가리키면서 \"이거 담아줘\"라고 말하세요. (q 종료 · r 초기화 · s 수동 시작)",
    "counts": "남은 박스 {out}개 · 트레이 안 {inside}개",
    "status": "상태: {state} · 손: {pose} · 트리거: {trigger}",
    "voice": "음성: {text}",
    "voice_wait": "(대기 중)",
    "voice_error": "음성 오류: {error}",
    "recorded": "녹화 영상에 인식 결과를 덧씌운 화면 (실시간 아님)",
    "tray": "트레이 · 담긴 박스 {n}개",
    "place": "여기 · 담을 곳",
    "pointed": "가리킨 박스",
    "next": "다음 정리 대상",
    "banner_start": "치울 대상 고정 · START",
    "banner_start_action": "치울 대상 고정 · 정리 시작",
    "banner_stop": "정지",
    "banner_done": "정리 완료",
}

POSE_NAMES = {"point": "가리키기", "palm": "손바닥(정지)", "none": "손", None: "손 없음"}
STATE_NAMES = {"idle": "대기", "running": "실행 중", "stopped": "정지", "done": "완료"}
