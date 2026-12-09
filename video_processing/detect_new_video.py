from pathlib import Path
import os,json,time
ROOT=Path(__file__).resolve().parent
os.environ['HF_HOME']=str(ROOT/'hf-cache')
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING']='1'
import torch,cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection

torch.set_num_threads(4)
MODEL='IDEA-Research/grounding-dino-tiny'
print('Loading Grounding DINO tiny',flush=True)
processor=AutoProcessor.from_pretrained(MODEL)
model=AutoModelForZeroShotObjectDetection.from_pretrained(MODEL).eval()
prompt='a small cardboard box. a gray plastic tray.'

def iou(a,b):
 x=max(0,min(a[2],b[2])-max(a[0],b[0]));y=max(0,min(a[3],b[3])-max(a[1],b[1]));it=x*y
 return it/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-it)
@torch.inference_mode()
def detect(frame):
 h,w=frame.shape[:2];rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB);found=[]
 for y0,y1 in [(h//2,h)]:
  im=Image.fromarray(rgb[y0:y1]);inputs=processor(images=im,text=prompt,return_tensors='pt',size={'shortest_edge':600,'longest_edge':1000})
  res=processor.post_process_grounded_object_detection(model(**inputs),inputs.input_ids,threshold=.20,text_threshold=.22,target_sizes=[(y1-y0,w)])[0]
  labels=res.get('text_labels',res.get('labels'))
  for b,sc,label in zip(res['boxes'].tolist(),res['scores'].tolist(),labels):
   kind='tray' if 'tray' in label else 'box' if 'box' in label else None
   if not kind:continue
   b=[max(0,b[0]),max(0,b[1]+y0),min(w,b[2]),min(h,b[3]+y0)]
   if kind=='box' and max(b[2]-b[0],b[3]-b[1])>.35*w:continue
   if kind=='box':
    x1,y1b,x2,y2=map(int,b);mx=(x2-x1)//4;my=(y2-y1b)//4
    patch=rgb[y1b+my:y2-my,x1+mx:x2-mx]
    if patch.size==0:continue
    r,g,bl=np.median(patch.reshape(-1,3),axis=0)
    if not (r>bl+5 and r>=g):continue
   found.append({'kind':kind,'box':b,'score':sc,'label':label})
 kept=[]
 for d in sorted(found,key=lambda x:-x['score']):
  if all(d['kind']!=k['kind'] or iou(d['box'],k['box'])<.4 for k in kept):kept.append(d)
 return kept

def draw(frame,ds):
 im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));d=ImageDraw.Draw(im);w,h=im.size
 font=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',max(18,w//30))
 small=ImageFont.truetype('C:/Windows/Fonts/malgun.ttf',max(16,w//40))
 for obj in ds:
  x1,y1,x2,y2=obj['box'];c='#52d5ff' if obj['kind']=='tray' else '#ffdb56';name='트레이' if obj['kind']=='tray' else '박스'
  d.rectangle((x1,y1,x2,y2),outline=c,width=max(3,w//200));label=f'{name} {obj["score"]:.2f}'
  bb=d.textbbox((0,0),label,font=font);tw=bb[2];th=bb[3]+10;ly=max(5,y1-th)
  d.rectangle((x1,ly,x1+tw+14,ly+th),fill='#13201b');d.text((x1+7,ly+2),label,font=font,fill=c)
 d.rounded_rectangle((14,14,w-14,95),radius=10,fill='#13201b')
 d.text((28,24),'지시 영상 · 박스 / 트레이 인식',font=font,fill='white')
 d.text((28,65),'Grounding DINO tiny · 영상 후처리',font=small,fill='#b0c7bc')
 return cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR)

if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--probe',action='store_true');args=ap.parse_args()
 source=ROOT.parent/'이거 담아줘 영상.mp4';cap=cv2.VideoCapture(str(source));fps=cap.get(cv2.CAP_PROP_FPS)
 if args.probe:
  cap.set(cv2.CAP_PROP_POS_MSEC,2000);ok,fr=cap.read();assert ok
  ds=detect(fr);(ROOT/'probe-detections.json').write_text(json.dumps(ds,ensure_ascii=False,indent=2),encoding='utf-8');Image.fromarray(cv2.cvtColor(draw(fr,ds),cv2.COLOR_BGR2RGB)).save(ROOT/'probe-overlay.jpg');print(json.dumps(ds),flush=True)
 else:
  frames=[]
  while True:
   ok,fr=cap.read()
   if not ok:break
   frames.append(fr)
  samples={};start=time.time()
  for i in range(0,len(frames),12):
   samples[i]=detect(frames[i]);Image.fromarray(cv2.cvtColor(draw(frames[i],samples[i]),cv2.COLOR_BGR2RGB)).save(ROOT/f'check-{i}.jpg');print(f'Frame {i}/{len(frames)}: '+','.join(d['kind'] for d in samples[i])+f' ({time.time()-start:.1f}s)',flush=True)
  if len(frames)-1 not in samples:samples[len(frames)-1]=detect(frames[-1])
  (ROOT/'detections.json').write_text(json.dumps({'model':MODEL,'fps':fps,'stride':12,'frames':samples},ensure_ascii=False),encoding='utf-8')
  # Interpolate same-class overlapping boxes between actual model detections.
  keys=sorted(samples);writer=cv2.VideoWriter(str(ROOT/'new-detected-silent.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(frames[0].shape[1],frames[0].shape[0]))
  assert writer.isOpened(), 'Video writer failed'
  for i,fr in enumerate(frames):
   left=max(k for k in keys if k<=i);right=min(k for k in keys if k>=i);alpha=(i-left)/(right-left) if right>left else 0;ds=[]
   for a in samples[left]:
    candidates=[b for b in samples[right] if b['kind']==a['kind'] and iou(a['box'],b['box'])>.2]
    if candidates:
     b=max(candidates,key=lambda b:iou(a['box'],b['box']));ds.append({**a,'box':[(1-alpha)*x+alpha*y for x,y in zip(a['box'],b['box'])],'score':a['score']*(1-alpha)+b['score']*alpha})
    else:ds.append(a)
   writer.write(draw(fr,ds))
  writer.release();print('RENDERED',flush=True)
 cap.release()
