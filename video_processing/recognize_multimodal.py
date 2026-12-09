"""Recognize recorded video; save original model outputs, without scripted labels."""
from pathlib import Path
import os, sys, json, argparse
ROOT = Path(__file__).resolve().parent
os.environ['HF_HOME'] = str(ROOT/'hf-cache')
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
SOURCE = ROOT.parent/'이거 담아줘 영상.mp4'

def speech():
    import subprocess, numpy as np
    from faster_whisper import WhisperModel
    model = WhisperModel('small', device='cpu', compute_type='int8', cpu_threads=4, download_root=str(ROOT/'models'))
    pcm = subprocess.run(['ffmpeg','-v','error','-i',str(SOURCE),'-f','f32le','-ac','1','-ar','16000','pipe:1'],check=True,capture_output=True).stdout
    segments, info = model.transcribe(np.frombuffer(pcm,dtype=np.float32).copy(), language='ko', beam_size=5, word_timestamps=True, vad_filter=False)
    rows = [dict(start=s.start,end=s.end,text=s.text,words=[dict(start=w.start,end=w.end,word=w.word,probability=w.probability) for w in (s.words or [])]) for s in segments]
    data = dict(model='Systran/faster-whisper-small',language=info.language,segments=rows)
    (ROOT/'speech.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(data,ensure_ascii=False),flush=True)

def hands():
    import cv2
    sys.path.insert(0,str(ROOT.parent))
    from gesture import HandReader
    reader = HandReader(ROOT/'models/gesture_recognizer.task', min_detection_confidence=0.25, max_image_size=960)
    cap=cv2.VideoCapture(str(SOURCE));fps=cap.get(cv2.CAP_PROP_FPS);rows=[];i=0
    while True:
        ok,fr=cap.read()
        if not ok:break
        # Crop the lower interaction area and pad the cut-off wrist boundary.
        y0=fr.shape[0]//2
        crop=cv2.copyMakeBorder(fr[y0:],100,200,150,150,cv2.BORDER_CONSTANT,value=(180,180,180))
        row=reader.read(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB),round(1000*i/fps))
        if row:
            row['tip']=(row['tip'][0]-150,row['tip'][1]+y0-100)
            row['points']=[(x-150,y+y0-100) for x,y in row['points']]
        rows.append(row);i+=1
    reader.close();cap.release()
    (ROOT/'gestures.json').write_text(json.dumps(dict(model='MediaPipe GestureRecognizer',fps=fps,frames=rows),ensure_ascii=False),encoding='utf-8')
    from collections import Counter
    print('HAND RESULTS',Counter('no_hand' if r is None else r['pose'] for r in rows),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['speech','hands']);args=parser.parse_args()
    {'speech':speech,'hands':hands}[args.mode]()
