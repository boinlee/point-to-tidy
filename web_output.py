"""File-based, local-only telemetry from the actual perception loop."""
import json
import os
import time
from pathlib import Path
import cv2

class WebOutput:
    def __init__(self, directory):
        self.root = Path(directory) if directory else None
        self.last = 0
        if self.root:
            self.root.mkdir(parents=True, exist_ok=True)

    def stopped(self):
        return self.root is not None and (self.root / 'STOP').exists()

    def write(self, frame, **status):
        if not self.root or time.time() - self.last < .15:
            return
        self.last = time.time()
        ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            tmp = self.root / 'frame.tmp'
            tmp.write_bytes(encoded.tobytes())
            os.replace(tmp, self.root / 'frame.jpg')
        status['updated_at'] = self.last
        tmp = self.root / 'status.tmp'
        tmp.write_text(json.dumps(status, ensure_ascii=False), encoding='utf-8')
        os.replace(tmp, self.root / 'status.json')
