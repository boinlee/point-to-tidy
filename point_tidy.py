"""가리키고 "이거 치워줘"(또는 "이거 여기다 담아줘") → 대상 박스 윤곽이 빛나고 → 정리 동작 시작. 손바닥을 펴면 정지.

예)  .venv/bin/python point_tidy.py --source 0
     .venv/bin/python point_tidy.py --source 0 --on-start "bash run_policy.sh"
     .venv/bin/python point_tidy.py --source 영상.mp4   # 영상 파일의 소리도 받아써서 같은 규칙으로 판단
키:  q 종료 · r 초기화 · s 수동 시작(현재 후보 또는 가장 확실한 박스)
"""
import argparse
import collections
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gesture import HandReader
from highlight import BoxFinder, Outliner, draw_glow, in_tray, iou, pick_target
from ui_config import COLORS, FONT, FONT_BANNER, FONT_SMALL, POSE_NAMES, STATE_NAMES, TEXT

HERE = Path(__file__).parent


class Perception:
    """최신 프레임에서 박스를 찾고, 후보/고정 대상의 윤곽을 만든다. 라이브에서는 별도 스레드로 돈다."""

    def __init__(self, finder, outliner, auto_target=False):
        self.finder, self.outliner, self.auto_target = finder, outliner, auto_target
        self.result = {"boxes": [], "outside": [], "inside": [], "trays": [], "candidate": None, "target": None,
                       "contour": None, "frame_id": -1}
        self._auto_prev = None
        self._input = None
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._halt = False

    def submit(self, frame_rgb, frame_id, hand, locked):
        with self._lock:
            self._input = (frame_rgb, frame_id, hand, locked)
        self._wake.set()

    def step(self, frame_rgb, frame_id, hand, locked):
        boxes, trays = self.finder.detect(frame_rgb)
        # 이미 트레이에 담긴 박스는 치울 대상에서 뺀다.
        flags = [in_tray(b, trays, frame_rgb) for b in boxes]
        inside = [b for b, f in zip(boxes, flags) if f]
        outside = [b for b, f in zip(boxes, flags) if not f]
        pointing = hand if hand is not None and hand["pose"] == "point" else None
        candidate = pick_target(outside, hand=pointing)
        if candidate is None and self.auto_target and outside and locked is None:
            # 점검/녹화 영상용: 직전 후보를 유지하고, 없으면 가장 확실한 박스.
            candidate = pick_target(outside, previous=self._auto_prev) or max(outside, key=lambda b: b[4])
        self._auto_prev = candidate
        target = pick_target(boxes, previous=locked) if locked is not None else None
        focus = target or (locked if locked is not None else candidate)
        contour = self.outliner(frame_rgb, focus) if focus is not None else None
        result = {"boxes": boxes, "outside": outside, "inside": inside, "trays": trays, "candidate": candidate,
                  "target": target, "contour": contour, "frame_id": frame_id}
        self.result = result
        return result

    def loop(self):
        while not self._halt:
            self._wake.wait(0.2)
            self._wake.clear()
            with self._lock:
                job, self._input = self._input, None
            if job is not None:
                self.step(*job)

    def stop(self):
        self._halt = True
        self._wake.set()


class Action:
    """--on-start 명령을 새 프로세스 그룹으로 실행하고, 정지 시 그룹 전체에 SIGINT → SIGTERM을 보낸다."""

    def __init__(self, command):
        self.command, self.proc = command, None

    def start(self):
        if self.command and not self.running():
            self.proc = subprocess.Popen(self.command, shell=True, start_new_session=True)

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if not self.running():
            return
        for sig, wait in ((signal.SIGINT, 3.0), (signal.SIGTERM, 2.0)):
            os.killpg(self.proc.pid, sig)
            try:
                self.proc.wait(wait)
                return
            except subprocess.TimeoutExpired:
                pass
        os.killpg(self.proc.pid, signal.SIGKILL)


def draw_hud(frame_bgr, lines, banner=None, banner_color=(60, 255, 120), labels=None):
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    # 폰 세로 영상(1080×1920)에서도 읽히게 글자를 키운다. 640×480 웹캠은 1배.
    s = min(2.2, max(1.0, img.width / 640, img.height / 800))
    small, big = ImageFont.truetype(FONT, int(FONT_SMALL * s)), ImageFont.truetype(FONT, int(FONT_BANNER * s))
    y = 8 * s
    for text in lines:
        d.text((10 * s, y), text, font=small, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        y += 24 * s
    for text, (x, ty), color in labels or []:
        d.text((x, ty - 26 * s), text, font=small, fill=color[::-1], stroke_width=2, stroke_fill=(0, 0, 0))
    if banner:
        w = d.textlength(banner, font=big)
        x, by = (img.width - w) / 2, img.height - 70 * s
        d.rounded_rectangle((x - 18 * s, by - 8 * s, x + w + 18 * s, by + 52 * s), radius=int(14 * s), fill=(0, 0, 0))
        d.text((x, by), banner, font=big, fill=banner_color[::-1])
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="웹캠 번호 또는 영상 파일 경로")
    ap.add_argument("--detector", choices=["gdino", "yolo"], default="gdino",
                    help="gdino: 처음 보는 화면용(기본) · yolo: 로봇 정면 카메라용 YOLO11n 검출기")
    ap.add_argument("--trigger", choices=["gesture+voice", "gesture", "voice"], default="gesture+voice")
    ap.add_argument("--hold", type=float, default=0.8, help="gesture 모드: 가리키기를 유지해야 하는 초")
    ap.add_argument("--pair-window", type=float, default=1.5, help="'이거' 시각과 가리키기 시각의 허용 차이(초)")
    ap.add_argument("--on-start", default="", help="대상이 고정되면 실행할 명령 (예: 정책 실행 스크립트)")
    ap.add_argument("--auto-target", action="store_true", help="손이 없어도 가장 확실한 박스를 후보로 표시(점검용)")
    ap.add_argument("--save", default="", help="화면을 mp4로 저장")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--mic", default="default", help="arecord 장치 이름")
    ap.add_argument("--box-prompt", default="a small cardboard box.", help="gdino: 치울 물체 설명(영어)")
    ap.add_argument("--tray-prompt", default="a gray plastic tray.", help="gdino: 담을 곳 설명(영어)")
    ap.add_argument("--caption", default="", help="화면 위쪽에 고정으로 띄울 설명")
    ap.add_argument("--stride", type=int, default=3, help="영상 파일: 몇 프레임마다 인식할지 (클수록 빠름)")
    ap.add_argument("--web-output", default="", help="Local web telemetry directory")
    args = ap.parse_args()
    from web_output import WebOutput
    web = WebOutput(args.web_output)

    live = args.source.isdigit()
    cap = cv2.VideoCapture(int(args.source) if live else args.source)
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없습니다: {args.source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    print("모델 불러오는 중...", flush=True)
    hands = HandReader(HERE / "models" / "gesture_recognizer.task")
    finder = BoxFinder(args.detector, box_prompt=args.box_prompt, tray_prompt=args.tray_prompt)
    perception = Perception(finder, Outliner(), auto_target=args.auto_target)
    voice, file_events = None, []
    if args.trigger != "gesture":
        from voice import VoiceTrigger
        voice = VoiceTrigger(device=args.mic)
        if live:
            voice.start()
        else:
            # 영상 파일: 소리를 미리 받아쓰고, 명령을 다 말한 영상 시각에 하나씩 내보낸다.
            file_events = voice.events_from_file(args.source)
            for e in file_events:
                print(f"[음성] {e['said_at']:.2f}초 \"{e['text']}\"", flush=True)
    if live:
        threading.Thread(target=perception.loop, daemon=True).start()
    action = Action(args.on_start)
    writer = None
    print(TEXT["ready"], flush=True)

    # 시각: 라이브는 벽시계, 영상 파일은 영상 안의 시각(초). 음성 시각과 같은 기준이어야 짝을 맞출 수 있다.
    clock = time.time if live else (lambda: frame_id / fps)
    frame_id = 0
    state, locked, state_since = "idle", None, clock()
    point_since, history, tips, last_voice, place_tray = None, [], [], None, None
    counts = collections.deque(maxlen=9)  # (밖, 안) 개수. 팔에 가려 순간적으로 흔들리는 값을 중앙값으로 누른다.
    cleared_since, counted_id = None, -1
    while True:
        if web.stopped():
            break
        ok, frame = cap.read()
        if not ok:
            break
        now = clock()
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        stamp_ms = now * 1000 if live else frame_id * 1000.0 / fps
        hand = hands.read(frame_rgb, stamp_ms)

        if live:
            perception.submit(frame_rgb, frame_id, hand, locked)
            res = perception.result
        else:
            res = perception.step(frame_rgb, frame_id, hand, locked) if frame_id % args.stride == 0 else perception.result
        candidate = res["candidate"]
        if res["frame_id"] != counted_id:  # 새 인식 결과가 나왔을 때만 센다.
            counted_id = res["frame_id"]
            counts.append((len(res["outside"]), len(res["inside"])))
        n_out, n_in = (int(np.median([c[k] for c in counts])) for k in (0, 1)) if counts else (0, 0)
        cleared_since = (cleared_since or now) if n_out == 0 and n_in > 0 else None
        cleared = cleared_since is not None and now - cleared_since >= 1.0

        # 가리킨 대상 기록: '이거'를 말한 순간의 대상을 찾기 위해 최근 5초를 보관한다.
        if hand is not None and hand["pose"] == "point" and candidate is not None:
            history.append((now, candidate))
        history = [h for h in history if now - h[0] < 5.0]
        # 손끝 위치 기록: '여기'를 말한 순간 손끝이 어느 트레이 위에 있었는지 찾는다.
        if hand is not None and hand["pose"] == "point":
            tips.append((now, hand["tip"]))
        tips = [t for t in tips if now - t[0] < 5.0]
        while file_events and file_events[0]["said_at"] <= now:
            voice.last_text = file_events[0]["text"]
            voice.events.put(file_events.pop(0))
        point_since = (point_since or now) if hand is not None and hand["pose"] == "point" else None

        # ---- 상태 전환 ----
        def lock(box, why):
            nonlocal state, locked, state_since
            state, locked, state_since = "running", box, now
            print(f"[START] {why} 대상={tuple(round(v) for v in box[:4])}", flush=True)
            action.start()

        def place_of(event):
            """'여기'를 말한 시각에 손끝이 올라가 있던 트레이. 없으면 None."""
            if not event.get("place_t"):
                return None
            near = [t for t in tips if abs(t[0] - event["place_t"]) <= args.pair_window]
            if not near:
                return None
            x, y = min(near, key=lambda t: abs(t[0] - event["place_t"]))[1]
            return next((t for t in res["trays"] if t[0] <= x <= t[2] and t[1] <= y <= t[3]), None)

        event = None
        if voice is not None:
            while not voice.events.empty():
                event = voice.events.get()
                last_voice = event
        # 로봇 동작이 돌고 있지 않으면 새 음성 명령으로 대상을 바꿀 수 있다.
        ready = state == "idle" or (event is not None and state == "running" and not action.running())
        if hand is not None and hand["pose"] == "palm" and state == "running":
            action.stop()
            state, state_since = "stopped", now
            print("[STOP] 손바닥", flush=True)
        elif ready:
            if state == "idle" and args.trigger == "gesture" and point_since and now - point_since >= args.hold and candidate:
                lock(candidate, "가리키기 유지")
            elif event is not None:
                near = [h for h in history if abs(h[0] - event["t"]) <= args.pair_window]
                if near:
                    best = min(near, key=lambda h: abs(h[0] - event["t"]))
                    place_tray = place_of(event)
                    lock(best[1], f"음성 '{event['deixis'] or event['keyword']}' + 가리키기")
                    if place_tray is not None:
                        print(f"[담을 곳] 음성 '{event['place']}' + 가리키기 → 트레이", flush=True)
                elif args.trigger == "voice" and len(res["boxes"]) == 1:
                    lock(res["boxes"][0], "음성 (박스 1개)")
                else:
                    print(f"[무시] 음성은 들었지만 그 순간 가리킨 박스가 없음: {event['text']}", flush=True)
        elif state == "running" and res["target"] is not None and any(iou(res["target"], b) > 0.5 for b in res["inside"]):
            state, state_since = "done", now
            print("[DONE] 대상 박스가 트레이 안에 있음", flush=True)
        elif state == "running" and action.command and not action.running() and now - state_since > 1.0:
            state, state_since = "done", now
        if state in ("stopped", "done") and now - state_since > 2.5:
            state, locked, place_tray = "idle", None, None
        if state == "running" and res["target"] is not None:
            locked = res["target"]

        # ---- 그리기 ----
        view = frame.copy()
        lw = max(1, view.shape[1] // 400)
        labels = []
        rect = lambda b, c, t: cv2.rectangle(view, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), c, t, cv2.LINE_AA)
        for t in res["trays"]:
            # '여기'로 고른 트레이는 담을 곳 색으로 굵게 표시한다.
            chosen = state == "running" and place_tray is not None and iou(t, place_tray) > 0.3
            rect(t, COLORS["candidate"] if chosen else COLORS["tray"], lw * (4 if chosen else 2))
            name = TEXT["place"] if chosen else TEXT["tray"].format(n=n_in)
            labels.append((name, (t[0], t[1]), COLORS["candidate"] if chosen else COLORS["tray"]))
        for b in res["outside"]:
            rect(b, COLORS["box"], lw)
        for b in res["inside"]:
            rect(b, COLORS["locked"], lw)
        if state == "running":
            view = draw_glow(view, res["contour"], COLORS["locked"], 1.3, pulse_t=now - state_since)
        elif state == "stopped":
            view = draw_glow(view, res["contour"], COLORS["stop"], 1.0)
        elif candidate is not None:
            view = draw_glow(view, res["contour"], COLORS["candidate"], 0.9 if args.auto_target else 0.6,
                             pulse_t=now if args.auto_target else None)
            name = TEXT["pointed"] if hand is not None and hand["pose"] == "point" else TEXT["next"]
            labels.append((name, (candidate[0], candidate[1]), COLORS["candidate"]))
        if hand is not None:
            for x, y in hand["points"]:
                cv2.circle(view, (int(x), int(y)), 2, (255, 255, 255), -1, cv2.LINE_AA)
            tx, ty = map(int, hand["tip"])
            cv2.circle(view, (tx, ty), 7, COLORS["candidate"] if hand["pose"] == "point" else (200, 200, 200), 2)

        pose_name = POSE_NAMES.get(hand["pose"] if hand else None, "")
        lines = [args.caption] if args.caption else []
        lines.append(TEXT["counts"].format(out=n_out, inside=n_in))
        if live or hand is not None:
            lines.append(TEXT["status"].format(state=STATE_NAMES.get(state, state), pose=pose_name, trigger=args.trigger))
        if voice is not None:
            lines.append(TEXT["voice"].format(text=voice.last_text or TEXT["voice_wait"]) if not voice.error
                         else TEXT["voice_error"].format(error=voice.error))
        if not live:
            lines.append(TEXT["recorded"])
        banner, color = None, COLORS["locked"]
        if state == "running":
            banner = TEXT["banner_start_action"] if action.command else TEXT["banner_start"]
        elif state == "stopped":
            banner, color = TEXT["banner_stop"], COLORS["stop"]
        elif state == "done" or cleared:
            banner = TEXT["banner_done"]
        view = draw_hud(view, lines, banner, color, labels)
        web.write(view, phase=state, pose=pose_name, outside=int(n_out), inside=int(n_in),
                  transcript=voice.last_text if voice else '', voice_error=voice.error if voice else '',
                  target_selected=locked is not None, destination_selected=place_tray is not None,
                  robot_connected=bool(action.command), frame_id=int(frame_id))

        if args.save:
            if writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (view.shape[1], view.shape[0]))
            writer.write(view)
        if not args.no_window:
            cv2.imshow(TEXT["window"], view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                action.stop()
                state, locked, history, place_tray = "idle", None, [], None
            if key == ord("s") and state == "idle":
                pick = candidate or (max(res["outside"], key=lambda b: b[4]) if res["outside"] else None)
                if pick is not None:
                    lock(pick, "수동(s 키)")
        frame_id += 1
        if args.max_frames and frame_id >= args.max_frames:
            break

    action.stop()
    perception.stop()
    if voice is not None:
        voice.stop()
    hands.close()
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
