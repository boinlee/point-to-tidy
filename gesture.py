"""손 모양 판정: 검지만 편 '가리키기'와 다섯 손가락을 편 '손바닥(정지)'."""
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

TIP = {"index": 8, "middle": 12, "ring": 16, "pinky": 20}
PIP = {"index": 6, "middle": 10, "ring": 14, "pinky": 18}


def _extended(lm, finger, ratio=1.15):
    # 손가락 끝이 둘째 마디보다 손목에서 충분히 멀면 편 손가락으로 본다. 손 방향과 무관하다.
    w = lm[0]
    dist2 = lambda p: (p.x - w.x) ** 2 + (p.y - w.y) ** 2
    return dist2(lm[TIP[finger]]) > dist2(lm[PIP[finger]]) * ratio ** 2


class HandReader:
    def __init__(self, model_path):
        options = vision.GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
        )
        self.recognizer = vision.GestureRecognizer.create_from_options(options)

    def read(self, frame_rgb, timestamp_ms):
        """손이 없으면 None. 있으면 pose('point'|'palm'|'none'), 손끝 좌표, 가리키는 방향을 돌려준다."""
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self.recognizer.recognize_for_video(image, int(timestamp_ms))
        if not result.hand_landmarks:
            return None
        lm = result.hand_landmarks[0]
        label = result.gestures[0][0].category_name if result.gestures and result.gestures[0] else "None"
        ext = {f: _extended(lm, f) for f in TIP}

        if label == "Open_Palm" or all(ext.values()):
            pose = "palm"
        elif label == "Pointing_Up" or (ext["index"] and not (ext["middle"] or ext["ring"] or ext["pinky"])):
            pose = "point"
        else:
            pose = "none"

        h, w = frame_rgb.shape[:2]
        tip = (lm[8].x * w, lm[8].y * h)
        knuckle = (lm[5].x * w, lm[5].y * h)
        return {
            "pose": pose,
            "label": label,
            "tip": tip,
            "dir": (tip[0] - knuckle[0], tip[1] - knuckle[1]),
            "points": [(p.x * w, p.y * h) for p in lm],
        }

    def close(self):
        self.recognizer.close()
