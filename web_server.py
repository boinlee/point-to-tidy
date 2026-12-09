"""Local UI and a constrained launcher. No robot command is exposed over HTTP."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from order_plan import read_plan, save_plan
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent
WEB = ROOT / 'web'
RUN = ROOT / '.web-runtime'
process = None
logfile = None
guard = threading.Lock()

def status():
    missing = [m for m in ('torch', 'transformers', 'mediapipe', 'cv2') if importlib.util.find_spec(m) is None]
    if not (ROOT / 'models/gesture_recognizer.task').exists():
        missing.append('models/gesture_recognizer.task')
    if not shutil.which('arecord'):
        missing.append('arecord (Linux ALSA 음성 입력)')
    alive = process is not None and process.poll() is None
    data = dict(running=alive, missing=missing, phase='loading' if alive else 'offline', robot_connected=False)
    if alive and (RUN / 'status.json').exists():
        try:
            data.update(json.loads((RUN / 'status.json').read_text(encoding='utf-8')))
        except (OSError, ValueError):
            pass
    if process is not None and not alive:
        data['exit_code'] = process.returncode
        if process.returncode and (RUN / 'worker.log').exists():
            data['error'] = (RUN / 'worker.log').read_text(encoding='utf-8', errors='replace')[-1800:]
    return data

class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def reply(self, value, code=200):
        body = json.dumps(value, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split('?')[0] == '/api/plan':
            with guard:
                return self.reply(read_plan(RUN / 'order_plan.json'))
        if self.path.split('?')[0] == '/api/status':
            return self.reply(status())
        if self.path.split('?')[0] == '/api/frame.jpg':
            try:
                body = (RUN / 'frame.jpg').read_bytes()
            except FileNotFoundError:
                return self.send_error(404)
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def do_POST(self):
        global process, logfile
        host = f'127.0.0.1:{self.server.server_port}'
        if self.headers.get('Host') != host or self.headers.get('Origin') != f'http://{host}':
            return self.reply({'error': 'Local same-origin requests only'}, 403)
        if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
            return self.reply({'error': 'JSON required'}, 415)
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= 1024:
                raise ValueError()
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError()
        except (ValueError, TypeError):
            return self.reply({'error': 'Invalid request'}, 400)
        with guard:
            if self.path == '/api/plan':
                if process is not None and process.poll() is None:
                    return self.reply({'error': '인식을 종료한 뒤 작업 순서를 변경하세요.'}, 409)
                try:
                    return self.reply(save_plan(RUN / 'order_plan.json', data))
                except ValueError as exc:
                    return self.reply({'error': str(exc)}, 400)
                except RuntimeError as exc:
                    return self.reply({'error': str(exc)}, 409)
            if self.path == '/api/stop':
                RUN.mkdir(exist_ok=True)
                (RUN / 'STOP').touch()
                # Also stop a worker still downloading/loading, before its loop starts.
                if process is not None and process.poll() is None:
                    worker = process
                    def stop_later():
                        try:
                            worker.wait(timeout=8)
                        except subprocess.TimeoutExpired:
                            worker.terminate()
                    threading.Thread(target=stop_later, daemon=True).start()
                return self.reply({'ok': True})
            if self.path != '/api/start':
                return self.reply({'error': 'Unknown endpoint'}, 404)
            camera = data.get('camera', 0)
            if type(camera) is not int or not 0 <= camera <= 9:
                return self.reply({'error': 'Camera must be an integer from 0 to 9'}, 400)
            if process is not None and process.poll() is None:
                return self.reply({'error': 'Already running'}, 409)
            missing = status()['missing']
            if missing:
                return self.reply({'error': '실행 환경 준비가 필요합니다: ' + ', '.join(missing)}, 503)
            RUN.mkdir(exist_ok=True)
            for name in ('STOP', 'status.json', 'frame.jpg'):
                (RUN / name).unlink(missing_ok=True)
            if logfile:
                logfile.close()
            logfile = (RUN / 'worker.log').open('w', encoding='utf-8')
            process = subprocess.Popen([sys.executable, '-u', str(ROOT / 'point_tidy.py'), '--source', str(camera), '--trigger', 'gesture+voice', '--no-window', '--web-output', str(RUN)], cwd=ROOT, stdout=logfile, stderr=subprocess.STDOUT, env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
            return self.reply({'ok': True})

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8783)
    args = ap.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'Point-to-Tidy: http://127.0.0.1:{args.port}', flush=True)
    try:
        server.serve_forever()
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
        server.server_close()
