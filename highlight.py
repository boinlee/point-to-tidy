"""박스 찾기(Grounding DINO 또는 YOLO11n) + BEN3로 박스 윤곽 따기 + 빛나는 윤곽선 그리기."""
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent / "third_party" / "ben3"))
from ben3 import BEN3  # noqa: E402

YOLO_DEFAULT = "/home/lerobot/models/pick_box_only1_bbox_work/detector/box_pallet_best.pt"


class BoxFinder:
    """프레임 → (박스 목록, 트레이 목록). 각 항목은 (x1, y1, x2, y2, score) 픽셀 좌표."""

    def __init__(self, kind="gdino", box_prompt="a small cardboard box.", tray_prompt="a gray plastic tray.",
                 box_threshold=0.3, tray_threshold=0.4, yolo_path=YOLO_DEFAULT):
        self.kind, self.box_prompt, self.tray_prompt = kind, box_prompt, tray_prompt
        self.box_threshold, self.tray_threshold = box_threshold, tray_threshold
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if kind == "yolo":
            from ultralytics import YOLO
            self.model = YOLO(yolo_path)
        else:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            self.processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
                "IDEA-Research/grounding-dino-tiny").to(self.device).eval()

    def _ask(self, image_rgb, prompt, threshold, offset=(0, 0)):
        h, w = image_rgb.shape[:2]
        inputs = self.processor(images=Image.fromarray(image_rgb), text=prompt, return_tensors="pt").to(self.device)
        det = self.processor.post_process_grounded_object_detection(
            self.model(**inputs), inputs.input_ids, threshold=threshold, text_threshold=threshold,
            target_sizes=[(h, w)])[0]
        ox, oy = offset
        return [(b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy, float(s))
                for b, s in zip(det["boxes"].tolist(), det["scores"])]

    @torch.inference_mode()
    def detect(self, frame_rgb):
        h, w = frame_rgb.shape[:2]
        if self.kind == "yolo":
            res = self.model.predict(frame_rgb[:, :, ::-1], conf=self.box_threshold, verbose=False)[0]
            found = {"box": [], "pallet": []}
            for b in res.boxes:
                found.setdefault(res.names[int(b.cls)], []).append((*b.xyxy[0].tolist(), float(b.conf)))
            return found["box"], found["pallet"][:1]

        # 작은 박스를 놓치지 않도록 전체 + 긴 변 기준 두 조각에서 따로 찾고 합친다.
        boxes = self._ask(frame_rgb, self.box_prompt, self.box_threshold)
        if h > w:
            boxes += self._ask(frame_rgb[: h // 2 + w // 4], self.box_prompt, self.box_threshold)
            boxes += self._ask(frame_rgb[h // 2 - w // 4:], self.box_prompt, self.box_threshold, (0, h // 2 - w // 4))
        else:
            boxes += self._ask(frame_rgb[:, : w // 2 + h // 4], self.box_prompt, self.box_threshold)
            boxes += self._ask(frame_rgb[:, w // 2 - h // 4:], self.box_prompt, self.box_threshold, (w // 2 - h // 4, 0))
        trays = sorted(self._ask(frame_rgb, self.tray_prompt, self.tray_threshold), key=lambda b: -b[4])[:1]
        # 트레이 안에 붙어 있는 박스는 전체 화면에서 하나로 잡히기 쉬워, 트레이 부분만 잘라 다시 찾는다.
        for t in trays:
            pad = 0.1 * max(t[2] - t[0], t[3] - t[1])
            x1, y1 = int(max(0, t[0] - pad)), int(max(0, t[1] - pad))
            x2, y2 = int(min(w, t[2] + pad)), int(min(h, t[3] + pad))
            boxes += [b for b in self._ask(frame_rgb[y1:y2, x1:x2], self.box_prompt, self.box_threshold - 0.1, (x1, y1))
                      if (b[2] - b[0]) < 0.7 * (t[2] - t[0])]

        # 트레이·로봇 팔처럼 크거나 갈색이 아닌 것은 박스에서 뺀다.
        limit = 0.35 * min(h, w)
        boxes = [b for b in boxes if max(b[2] - b[0], b[3] - b[1]) < limit and _is_brown(frame_rgb, b)
                 and not any(iou(b, t) > 0.5 for t in trays)]
        for t in trays:
            boxes += self.boxes_in_tray(frame_rgb, t)
        return nms(boxes), trays

    def boxes_in_tray(self, frame_rgb, tray):
        """조명에 하얗게 찍힌 박스는 갈색 검사에 걸리므로, 트레이 안에서는 밝기로 따로 찾는다."""
        h, w = frame_rgb.shape[:2]
        tw, th = tray[2] - tray[0], tray[3] - tray[1]
        x1, y1 = int(max(0, tray[0] - 0.1 * tw)), int(max(0, tray[1] - 0.1 * th))
        x2, y2 = int(min(w, tray[2] + 0.1 * tw)), int(min(h, tray[3] + 0.1 * th))
        floor = _luma(frame_rgb, tray[0] + tw * 0.3, tray[1] + th * 0.3, tray[2] - tw * 0.3, tray[3] - th * 0.3)
        found = []
        for b in self._ask(frame_rgb[y1:y2, x1:x2], "a square block.", 0.25, (x1, y1)):
            bw, bh = b[2] - b[0], b[3] - b[1]
            inside = (b[0] >= tray[0] - 0.05 * tw and b[2] <= tray[2] + 0.05 * tw
                      and b[1] >= tray[1] - 0.05 * th and b[3] <= tray[3] + 0.05 * th)
            sized = 0.15 * tw < bw < 0.6 * tw and 0.6 < bw / max(bh, 1) < 1.6
            bright = floor is not None and (_luma(frame_rgb, *b[:4]) or 0) > floor + 30
            if inside and sized and (bright or _is_brown(frame_rgb, b)):
                found.append(b)
        return found

    def __call__(self, frame_rgb):
        return self.detect(frame_rgb)[0]


def nms(boxes, thresh=0.4):
    kept = []
    for b in sorted(boxes, key=lambda b: -b[4]):
        if all(iou(b, k) < thresh for k in kept):
            kept.append(b)
    return kept


def _luma(frame_rgb, x1, y1, x2, y2, hole=None):
    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
    patch = frame_rgb[y1:y2, x1:x2].astype(np.float32).mean(axis=2)
    if hole is not None:  # 박스 자체는 빼고 둘레만 본다.
        mask = np.ones(patch.shape, bool)
        hx1, hy1, hx2, hy2 = (int(v) for v in hole[:4])
        mask[max(0, hy1 - y1):max(0, hy2 - y1), max(0, hx1 - x1):max(0, hx2 - x1)] = False
        patch = patch[mask]
    return float(np.median(patch)) if patch.size else None


def in_tray(box, trays, frame_rgb=None):
    """박스 중심이 트레이 상자 안이면 트레이 안. 프레임을 주면 박스 둘레가 트레이 바닥색인지도 본다.

    비스듬히 놓인 트레이는 검출 상자 모서리에 바깥 책상이 들어가므로, 둘레가 트레이 가운데보다
    훨씬 밝으면(흰 책상) 바깥으로 본다.
    """
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    for t in trays:
        if not (t[0] <= cx <= t[2] and t[1] <= cy <= t[3]):
            continue
        if frame_rgb is None:
            return True
        bw, bh = box[2] - box[0], box[3] - box[1]
        ring = _luma(frame_rgb, box[0] - bw * 0.3, box[1] - bh * 0.3, box[2] + bw * 0.3, box[3] + bh * 0.3, hole=box)
        tw, th = t[2] - t[0], t[3] - t[1]
        floor = _luma(frame_rgb, t[0] + tw * 0.3, t[1] + th * 0.3, t[2] - tw * 0.3, t[3] - th * 0.3)
        if ring is None or floor is None or ring < floor + 45:
            return True
    return False


def _is_brown(frame_rgb, box):
    x1, y1, x2, y2 = (int(v) for v in box[:4])
    mx, my = (x2 - x1) // 4, (y2 - y1) // 4  # 가장자리 배경이 섞이지 않게 가운데만 본다.
    patch = frame_rgb[y1 + my:y2 - my, x1 + mx:x2 - mx].reshape(-1, 3)
    if len(patch) == 0:
        return False
    r, g, b = np.median(patch, axis=0)
    # 골판지는 조명에 따라 갈색~거의 흰색으로 찍힌다. 보라(로봇 팔)·회색/파랑(트레이)만 거른다.
    return r > b + 5 and r >= g


def pick_target(boxes, hand=None, previous=None):
    """가리키는 손이 있으면 손끝 방향에 가장 가까운 박스, 없으면 직전 대상과 가장 많이 겹치는 박스."""
    if not boxes:
        return None
    if hand is not None:
        (tx, ty), (dx, dy) = hand["tip"], hand["dir"]
        norm = math.hypot(dx, dy) or 1.0
        dx, dy = dx / norm, dy / norm

        def cost(b):
            if b[0] <= tx <= b[2] and b[1] <= ty <= b[3]:
                return 0.0
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            along = (cx - tx) * dx + (cy - ty) * dy
            if along < 0:  # 손끝 뒤쪽 박스는 손끝까지 거리만 본다.
                return math.hypot(cx - tx, cy - ty) * 2
            return abs((cx - tx) * dy - (cy - ty) * dx) + 0.25 * along

        return min(boxes, key=cost)
    if previous is not None:
        best = max(boxes, key=lambda b: iou(b, previous))
        return best if iou(best, previous) > 0.1 else None
    return None


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Outliner:
    """박스 주변을 잘라 BEN3로 전경 마스크를 만들고, 박스 영역 안의 가장 큰 윤곽을 돌려준다."""

    def __init__(self, image_size=512):
        weights = hf_hub_download("PramaLLC/BEN3", "ben3.pth")
        self.model = BEN3(weights, image_size=image_size)

    def __call__(self, frame_rgb, box, pad=0.15):
        h, w = frame_rgb.shape[:2]
        x1, y1, x2, y2 = box[:4]
        px, py = (x2 - x1) * pad, (y2 - y1) * pad
        cx1, cy1 = int(max(0, x1 - px)), int(max(0, y1 - py))
        cx2, cy2 = int(min(w, x2 + px)), int(min(h, y2 + py))
        if cx2 - cx1 < 8 or cy2 - cy1 < 8:
            return _rect(box)
        mask = self.model.predict_masks([Image.fromarray(frame_rgb[cy1:cy2, cx1:cx2])])[0]
        mask = (mask > 127).astype(np.uint8)
        # 검출 박스 밖(약간의 여유 포함)은 버린다. 이웃 물체가 같이 잡히는 것을 막는다.
        keep = np.zeros_like(mask)
        m = 0.06
        kx1, ky1 = int(x1 - cx1 - (x2 - x1) * m), int(y1 - cy1 - (y2 - y1) * m)
        kx2, ky2 = int(x2 - cx1 + (x2 - x1) * m), int(y2 - cy1 + (y2 - y1) * m)
        keep[max(0, ky1):ky2, max(0, kx1):kx2] = 1
        contours, _ = cv2.findContours(mask * keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return _rect(box)
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < 0.25 * (x2 - x1) * (y2 - y1):  # 마스크가 빈약하면 사각형으로 대신한다.
            return _rect(box)
        return c + np.array([[cx1, cy1]], dtype=c.dtype)


def _rect(box):
    x1, y1, x2, y2 = (int(v) for v in box[:4])
    return np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.int32)


def draw_glow(frame_bgr, contour, color=(80, 220, 255), strength=1.0, pulse_t=None):
    """윤곽 바깥으로 번지는 빛 + 또렷한 선. pulse_t를 주면 밝기가 숨 쉬듯 변한다."""
    if contour is None:
        return frame_bgr
    k = strength * (0.75 + 0.25 * math.sin(pulse_t * 4.0)) if pulse_t is not None else strength
    glow = np.zeros_like(frame_bgr)
    for thickness in (22, 12, 6):
        cv2.drawContours(glow, [contour], -1, color, thickness, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), 9)
    out = cv2.addWeighted(frame_bgr, 1.0, glow, 0.9 * k, 0)
    cv2.drawContours(out, [contour], -1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.drawContours(out, [contour], -1, color, 1, cv2.LINE_AA)
    return out
