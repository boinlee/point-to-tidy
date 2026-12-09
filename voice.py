"""마이크에서 "이거 치워줘"를 듣고, '이거'를 말한 시각을 알려 주는 백그라운드 스레드.

PortAudio 없이 동작하도록 ALSA의 arecord로 16 kHz 모노 PCM을 받는다.
"이거 여기다 담아줘"처럼 '여기'를 함께 말하면 그 시각도 알려 준다(담을 곳을 가리킨 순간).
영상 파일은 events_from_file()로 소리 전체를 한 번에 받아쓴다.
"""
import collections
import queue
import subprocess
import threading
import time

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
RATE = 16000


class VoiceTrigger(threading.Thread):
    def __init__(self, keywords=("치워", "치어", "치우", "담아", "담어", "넣어"), deixis=("이거", "이것", "요거", "저거", "이걸"),
                 places=("여기", "저기", "거기"),
                 window_s=3.0, hop_s=1.0, min_rms=0.01, cooldown_s=3.0, device="default", language="ko"):
        super().__init__(daemon=True)
        self.language = language
        self.keywords, self.deixis, self.places = keywords, deixis, places
        self.window_s, self.hop_s, self.min_rms, self.cooldown_s = window_s, hop_s, min_rms, cooldown_s
        self.device = device
        self.events = queue.Queue()
        self.last_text = ""
        self.error = None
        self._halt = threading.Event()
        self._proc = None

        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            MODEL_ID, device_map="cuda" if torch.cuda.is_available() else "cpu",
            dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        ).eval()

    def transcribe(self, audio):
        """16 kHz float32 배열 → (문장, [(단어, 시작초, 끝초), ...])."""
        inputs = self.processor.apply_transcription_request(audio, language=self.language).to(
            self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            out = self.model.generate(**inputs, return_alignment_logits=True)
        text = self.processor.decode(out.sequences, skip_special_tokens=True)
        stamps = self.processor.align_word_timestamps(
            text, out.alignment_logits, inputs["attention_mask"], language=self.language,
            audio_chunk_index=inputs["audio_chunk_index"])
        words = [(c["text"], *c["timestamp"]) for c in stamps[0]["chunks"]]
        return text[0], words

    def _commands(self, words, base):
        """단어 목록을 키워드('담아' 등)로 끝나는 명령 단위로 나눠 이벤트 목록을 만든다.

        t: '이거'(없으면 키워드)를 말한 시각 · place_t: '여기'를 말한 시각 · said_at: 명령을 다 말한 시각.
        """
        events, start = [], 0
        for i, (word, _, end) in enumerate(words):
            if not any(k in word for k in self.keywords):
                continue
            part, start = words[start:i + 1], i + 1
            dx = next((w for w in part if any(d in w[0] for d in self.deixis)), None)
            place = next((w for w in part if any(p in w[0] for p in self.places)), None)
            anchor = dx or part[-1]
            events.append({"t": base + anchor[1], "deixis": dx[0] if dx else None, "keyword": word,
                           "place": place[0] if place else None, "place_t": base + place[1] if place else None,
                           "said_at": base + end, "text": " ".join(w[0] for w in part)})
        return events

    def _match(self, words, wall_start):
        """키워드가 있으면 이벤트를 만든다. 시각은 '이거'(없으면 키워드) 단어의 시작 시각(벽시계)."""
        events = self._commands(words, wall_start)
        return events[0] if events else None

    def events_from_file(self, path, chunk_s=25.0):
        """영상 파일의 소리를 받아써서 명령 이벤트 목록을 돌려준다. 시각은 영상 시작 기준 초."""
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(RATE),
                              "-f", "f32le", "-"], capture_output=True, check=True).stdout
        audio = np.frombuffer(raw, dtype=np.float32)
        events, step = [], int(chunk_s * RATE)
        for i in range(0, len(audio), step):
            piece = audio[i:i + step]
            if len(piece) < RATE // 2 or np.sqrt(np.mean(piece ** 2)) < self.min_rms:
                continue
            _, words = self.transcribe(piece)
            events += self._commands(words, i / RATE)
        return events

    def run(self):
        hop_bytes = int(self.hop_s * RATE) * 2
        ring = collections.deque(maxlen=int(self.window_s / self.hop_s))
        last_event = 0.0
        try:
            self._proc = subprocess.Popen(
                ["arecord", "-q", "-D", self.device, "-f", "S16_LE", "-r", str(RATE), "-c", "1", "-t", "raw"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            while not self._halt.is_set():
                chunk = self._proc.stdout.read(hop_bytes)
                if not chunk:
                    raise RuntimeError("arecord stopped")
                ring.append(np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0)
                audio = np.concatenate(ring)
                wall_start = time.time() - len(audio) / RATE
                if np.sqrt(np.mean(audio ** 2)) < self.min_rms or time.time() - last_event < self.cooldown_s:
                    continue
                text, words = self.transcribe(audio)
                self.last_text = text
                event = self._match(words, wall_start)
                if event:
                    self.events.put(event)
                    last_event = time.time()
                    ring.clear()
        except Exception as exc:  # 화면에 표시하고 손짓만으로 계속 쓸 수 있게 한다.
            self.error = repr(exc)
        finally:
            if self._proc and self._proc.poll() is None:
                self._proc.terminate()

    def stop(self):
        self._halt.set()
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
