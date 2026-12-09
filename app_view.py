"""녹화 영상을 앱 화면처럼 그린다: 박스·트레이 인식(모서리 표시 + 이름표), 상태 표시줄, 개수.

1) 검출: 프레임 stride마다 Grounding DINO로 박스·트레이를 찾아 JSON에 저장 (중간부터 이어서 가능)
2) 그리기: 검출을 추적해 사이 프레임은 보간하고, 앱과 같은 색·모양으로 덧씌운다.

    .venv/bin/python app_view.py --source demo.mp4 --cache dets.json --stride 3 --detect-only
    .venv/bin/python app_view.py --source demo.mp4 --cache dets.json --stride 3 --save app_view.mp4
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from highlight import in_tray, iou

FONT_B = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_R = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

# 앱(index.html)의 색
BG = (10, 12, 22)
SURFACE = (18, 22, 41)
FG = (236, 238, 249)
MUTED = (144, 151, 186)
ACCENT = (140, 123, 255)
AMBER = (255, 200, 87)
OK = (91, 227, 160)
DET_BOX = (255, 212, 82)
DET_IN = (124, 240, 106)
DET_TRAY = (124, 203, 255)


def refine_tray(args):
    """저장된 검출에 트레이 안 박스만 다시 찾아 더한다 (전체를 다시 돌리지 않고)."""
    import torch
    from highlight import BoxFinder, nms
    cache = Path(args.cache)
    data = json.loads(cache.read_text())
    finder = BoxFinder(tray_prompt=args.tray_prompt)
    cap = cv2.VideoCapture(args.source)
    i = 0
    with torch.inference_mode():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            v = data["frames"].get(str(i))
            if v and v["trays"]:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                extra = [b for t in v["trays"] for b in finder.boxes_in_tray(rgb, t)]
                boxes = nms([tuple(b) for b in v["boxes"]] + extra)
                v["boxes"] = [list(b) for b in boxes]
                v["in"] = [in_tray(b, v["trays"], rgb) for b in boxes]
            i += 1
    cache.write_text(json.dumps(data))
    print(f"트레이 안 다시 찾기 완료 → {cache}")


def detect(args):
    from highlight import BoxFinder
    cache = Path(args.cache)
    data = json.loads(cache.read_text()) if cache.exists() else {"stride": args.stride, "frames": {}}
    finder = BoxFinder(tray_prompt=args.tray_prompt)
    cap = cv2.VideoCapture(args.source)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start, i = time.time(), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % args.stride == 0 and str(i) not in data["frames"]:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes, trays = finder.detect(rgb)
            data["frames"][str(i)] = {"boxes": [list(b) for b in boxes], "trays": [list(t) for t in trays],
                                      "in": [in_tray(b, trays, rgb) for b in boxes]}
            if len(data["frames"]) % 20 == 0:
                cache.write_text(json.dumps(data))
                print(f"{i}/{n} 프레임 · {time.time() - start:.0f}s", flush=True)
            if time.time() - start > args.budget:
                break
        i += 1
    cache.write_text(json.dumps(data))
    print(f"검출 {len(data['frames'])}개 저장 → {cache}")


class Tracks:
    """키프레임 검출을 IoU로 이어 붙인다. 잠깐 놓친 것은 유지하고, 한 번만 보인 것은 버린다."""

    def __init__(self, keyframes, hold=3, min_hits=2):
        self.tracks = []  # 각 트랙: {kf: (box, inside)}
        for kf in sorted(keyframes):
            dets = keyframes[kf]
            used = set()
            for t in sorted(self.tracks, key=lambda t: -max(t["seen"])):
                last_kf = max(t["seen"])
                if not (0 < kf - last_kf <= hold * self.step(keyframes)):
                    continue
                last = t["seen"][last_kf][0]
                best = max(((iou(d[0], last), j) for j, d in enumerate(dets) if j not in used), default=(0, None))
                if best[0] > 0.2:
                    t["seen"][kf] = dets[best[1]]
                    used.add(best[1])
            for j, d in enumerate(dets):
                if j not in used:
                    self.tracks.append({"seen": {kf: d}})
        self.tracks = [t for t in self.tracks if len(t["seen"]) >= min_hits]
        for k, t in enumerate(self.tracks):
            t["kfs"] = sorted(t["seen"])
            t["id"] = k

    @staticmethod
    def step(keyframes):
        ks = sorted(keyframes)
        return ks[1] - ks[0] if len(ks) > 1 else 1

    def at(self, f):
        out = []
        for t in self.tracks:
            kfs = t["kfs"]
            if f < kfs[0] or f > kfs[-1]:
                continue
            j = int(np.searchsorted(kfs, f))
            if kfs[j] == f:
                box, inside = t["seen"][f]
            else:
                a, b = kfs[j - 1], kfs[j]
                w = (f - a) / (b - a)
                box = [(1 - w) * p + w * q for p, q in zip(t["seen"][a][0], t["seen"][b][0])]
                inside = t["seen"][a][1] if w < 0.5 else t["seen"][b][1]
            out.append((t["id"], box, inside))
        return out


def corners(d, box, color, width, k):
    x1, y1, x2, y2 = box[:4]
    k = min(k, (x2 - x1) / 3, (y2 - y1) / 3)
    for (x, y, sx, sy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        d.line([(x, y + sy * k), (x, y), (x + sx * k, y)], fill=color, width=width, joint="curve")


def pill(d, xy, text, font, fg, bg, pad):
    x, y = xy
    w = d.textlength(text, font=font)
    h = font.size
    d.rounded_rectangle((x, y, x + w + 2 * pad, y + h + 1.2 * pad), radius=(h + 1.2 * pad) / 2, fill=bg)
    d.text((x + pad, y + 0.45 * pad), text, font=font, fill=fg)
    return w + 2 * pad


def render(args):
    data = json.loads(Path(args.cache).read_text())
    frames = {int(k): v for k, v in data["frames"].items()}
    box_kf = {k: [(b, ins) for b, ins in zip(v["boxes"], v["in"])] for k, v in frames.items()}
    tray_kf = {k: [(t, False) for t in v["trays"]] for k, v in frames.items()}
    boxes, trays = Tracks(box_kf), Tracks(tray_kf, hold=8, min_hits=8)
    ks = sorted(frames)

    def counts(f):
        # 키프레임 몇 개를 모아 다수결로 센다 (한 프레임 놓침에 숫자가 튀지 않게).
        near = [k for k in ks if abs(k - f) <= 4 * data["stride"]] or [ks[0]]
        inside = [sum(v for _, _, v in boxes.at(k) if v) for k in near]
        out = [sum(1 for _, _, v in boxes.at(k) if not v) for k in near]
        return int(np.median(out)), int(np.median(inside))

    cap = cv2.VideoCapture(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    ok, frame = cap.read()  # 휴대폰 영상은 회전 정보가 있어 실제 프레임 크기를 쓴다.
    H, W = frame.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    s = min(W, H) / 1080 * 1.6
    f_title, f_lab, f_small, f_big = (ImageFont.truetype(FONT_B, int(30 * s)), ImageFont.truetype(FONT_B, int(19 * s)),
                                      ImageFont.truetype(FONT_R, int(15 * s)), ImageFont.truetype(FONT_B, int(34 * s)))
    done_from = None
    f = 0
    while True:
        ok, frame = cap.read()
        if not ok or (args.max_frames and f >= args.max_frames):
            break
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
        over = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        left, inside = counts(f)
        if left == 0 and inside > 0 and done_from is None and f > fps * 5:
            done_from = f
        if done_from is not None and left > 0:
            done_from = None
        state = ("정리 완료", OK) if done_from is not None else ("인식 중", ACCENT)

        # 트레이
        lw = max(3, int(3 * s))
        # 트레이는 하나: 여러 개가 겹쳐 보이면 가장 오래 추적된 것만 쓴다.
        for _, t, _ in sorted(trays.at(f), key=lambda x: -len(trays.tracks[x[0]]["kfs"]))[:1]:
            d.rectangle(t[:4], fill=DET_TRAY + (28,))
            corners(d, t, DET_TRAY + (255,), lw, 28 * s)
            pill(d, (t[0], t[1] - f_lab.size - 22 * s), f"트레이 · 담긴 박스 {inside}개", f_lab, BG, DET_TRAY + (255,), 10 * s)
        # 박스
        for k, (_, b, ins) in enumerate(sorted(boxes.at(f), key=lambda x: x[1][0])):
            color = DET_IN if ins else DET_BOX
            d.rectangle(b[:4], fill=color + (34,))
            corners(d, b, color + (255,), lw, 18 * s)
            if not ins:  # 트레이 안 박스는 트레이 이름표가 개수를 대신 말한다.
                pill(d, (b[0], b[1] - f_lab.size - 20 * s), f"박스 {b[4]:.2f}", f_lab, BG, color + (255,), 9 * s)

        # 위쪽 상태 표시줄
        m = 24 * s
        d.rounded_rectangle((m, m, W - m, m + 92 * s), radius=int(20 * s), fill=SURFACE + (225,),
                            outline=(150, 160, 255, 60), width=max(1, int(s)))
        d.ellipse((m + 22 * s, m + 22 * s, m + 46 * s, m + 46 * s), fill=ACCENT + (255,))
        d.text((m + 60 * s, m + 14 * s), "Point-to-Tidy", font=f_title, fill=FG)
        d.text((m + 60 * s, m + 56 * s), "입력: 영상 파일 · Grounding DINO", font=f_small, fill=MUTED)
        label, color = state
        tw = d.textlength(label, font=f_lab)
        px2 = W - m - 20 * s
        px1 = px2 - tw - 58 * s
        d.rounded_rectangle((px1, m + 22 * s, px2, m + 70 * s), radius=int(24 * s), fill=BG + (255,),
                            outline=color + (140,), width=max(1, int(1.5 * s)))
        pulse = 0.5 + 0.5 * np.sin(f / fps * 2 * np.pi * 1.2)
        r = 7 * s
        cx, cy = px1 + 24 * s, m + 46 * s
        if state[0] != "정리 완료":
            d.ellipse((cx - r - 5 * s * pulse, cy - r - 5 * s * pulse, cx + r + 5 * s * pulse, cy + r + 5 * s * pulse),
                      fill=color + (60,))
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color + (255,))
        d.text((px1 + 40 * s, m + 32 * s), label, font=f_lab, fill=FG)

        # 아래쪽 개수
        by = H - m - 88 * s
        d.rounded_rectangle((m, by, W - m, H - m), radius=int(20 * s), fill=SURFACE + (225,),
                            outline=(150, 160, 255, 60), width=max(1, int(s)))
        half = (W - 2 * m) / 2
        for j, (name, val, color) in enumerate((("남은 박스", left, DET_BOX), ("트레이 안", inside, DET_IN))):
            x = m + j * half + 30 * s
            d.text((x, by + 14 * s), name, font=f_small, fill=MUTED)
            d.text((x, by + 36 * s), f"{val}개", font=f_big, fill=color)
        d.line((m + half, by + 18 * s, m + half, H - m - 18 * s), fill=(150, 160, 255, 50), width=max(1, int(s)))

        if done_from is not None:
            a = min(1.0, (f - done_from) / (fps * 0.4))
            text = "정리 완료 · 모든 박스가 트레이 안"
            tw = d.textlength(text, font=f_lab)
            cy = m + 120 * s
            d.rounded_rectangle(((W - tw) / 2 - 26 * s, cy - 12 * s, (W + tw) / 2 + 26 * s, cy + f_lab.size + 16 * s),
                                radius=int(24 * s), fill=OK + (int(235 * a),))
            d.text(((W - tw) / 2, cy - 2 * s), text, font=f_lab, fill=BG + (int(255 * a),))

        img = Image.alpha_composite(img, over).convert("RGB")
        writer.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))
        f += 1
    writer.release()
    print(f"{f} 프레임 → {args.save}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--tray-prompt", default="a gray plastic tray.")
    p.add_argument("--budget", type=float, default=540, help="검출 한 번에 쓸 최대 초 (넘으면 저장하고 멈춤)")
    p.add_argument("--detect-only", action="store_true")
    p.add_argument("--refine-tray", action="store_true", help="저장된 검출에 트레이 안 박스만 다시 찾기")
    p.add_argument("--save")
    p.add_argument("--max-frames", type=int, default=0)
    a = p.parse_args()
    if a.detect_only:
        detect(a)
    elif a.refine_tray:
        refine_tray(a)
    else:
        render(a)
