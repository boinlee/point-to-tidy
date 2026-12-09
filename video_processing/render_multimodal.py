"""Render actual cached detections, speech and measured hand region.

The skin-region fallback is calibrated for this clip, not a general hand pose model.
It does not invent 21 joints when MediaPipe fails.
"""
from pathlib import Path
import json,cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
from probe_skin import hand_region
R=Path(__file__).parent
cache=json.loads((R/'detections.json').read_text(encoding='utf-8'))
speech=json.loads((R/'speech.json').read_text(encoding='utf-8'))
hands=json.loads((R/'gestures.json').read_text(encoding='utf-8'))['frames']
samples={int(k):v for k,v in cache['frames'].items()};keys=sorted(samples)
font=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',34)
small=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',28)
voicefont=ImageFont.truetype('C:/Windows/Fonts/malgunbd.ttf',43)
def iou(a,b):
 it=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
 return it/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-it)
def objects(i):
 left=max(k for k in keys if k<=i);right=min(k for k in keys if k>=i);a=(i-left)/(right-left) if right>left else 0;out=[]
 for p in samples[left]:
  matches=[b for b in samples[right] if b['kind']==p['kind'] and iou(p['box'],b['box'])>.2]
  q=max(matches,key=lambda b:iou(p['box'],b['box'])) if matches else p
  out.append({**p,'box':[(1-a)*x+a*y for x,y in zip(p['box'],q['box'])]})
 return out
def label(d,xy,text,color='#ffffff',f=small):
 x,y=xy;bb=d.textbbox((0,0),text,font=f);w=bb[2]+24;h=bb[3]+16
 x=min(max(12,x),1080-w-12);y=min(max(100,y),1920-h-130)
 d.rounded_rectangle((x,y,x+w,y+h),radius=8,fill='#13201b');d.text((x+12,y+5),text,font=f,fill=color)
cap=cv2.VideoCapture(str(R.parent/'이거 담아줘 영상.mp4'));fps=cap.get(cv2.CAP_PROP_FPS)
out=cv2.VideoWriter(str(R/'multimodal-silent.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1080,1920));assert out.isOpened()
rows=[];i=0;previous=None
while True:
 ok,fr=cap.read()
 if not ok:break
 ds=objects(i);hand=hand_region(fr);target=None;tip=None;direction=None
 if hand:
  pts=np.array(hand['contour']);tip=np.array(hand['tip']);direction=np.array(hand['direction'])
  # A narrow protruding finger is required. Reject broad palm fragments.
  top=tip[1];upper=pts[(pts[:,1]>top+15)&(pts[:,1]<top+95)]
  width=float(np.ptp(upper[:,0])) if len(upper)>1 else 1000
  if width>155 or direction[1]>-.35:hand=None;tip=None
 if hand:
  if previous is not None and np.linalg.norm(tip-previous)<150:tip=.65*tip+.35*previous
  previous=tip.copy()
  # Prefer proximity to the fingertip; then a short forward pointing cone.
  candidates=[]
  for idx,obj in enumerate(ds):
   x1,y1,x2,y2=obj['box'];near=np.array([np.clip(tip[0],x1,x2),np.clip(tip[1],y1,y2)])
   distance=np.linalg.norm(tip-near);delta=np.array([(x1+x2)/2,(y1+y2)/2])-tip
   along=float(delta@direction);perp=abs(float(delta[0]*direction[1]-delta[1]*direction[0]))
   if distance<115:candidates.append((distance,idx))
   elif 0<along<330 and perp<70:candidates.append((distance+120,idx))
  if candidates:target=min(candidates)[1]
 else:previous=None
 im=Image.fromarray(cv2.cvtColor(fr,cv2.COLOR_BGR2RGB));d=ImageDraw.Draw(im)
 for idx,obj in enumerate(ds):
  b=obj['box'];c='#53d6ef' if obj['kind']=='tray' else '#ffdc65'
  d.rectangle(b,outline='#a8ffba' if idx==target else c,width=8 if idx==target else 4)
  name='트레이' if obj['kind']=='tray' else '박스'
  label(d,(b[0],b[1]-53),name+(' · 선택' if idx==target else ''),c)
 if hand:
  points=[tuple(p) for p in hand['contour']]
  d.line(points+[points[0]],fill='#9cffb2',width=3)
  end=tip+direction*200
  d.line([tuple(tip),tuple(end)],fill='#9cffb2',width=6)
  side=np.array([-direction[1],direction[0]])
  d.polygon([tuple(end),tuple(end-direction*24+side*11),tuple(end-direction*24-side*11)],fill='#9cffb2')
  x,y=tip;d.ellipse((x-12,y-12,x+12,y+12),fill='#9cffb2',outline='#13201b',width=3)
  label(d,(x+45,y+65),'가리키기','#9cffb2')
 # Keep only the requested count line at the top.
 trays=[o['box'] for o in ds if o['kind']=='tray'];boxes=[o['box'] for o in ds if o['kind']=='box'];inside=0
 for b in boxes:
  cx=(b[0]+b[2])/2;cy=(b[1]+b[3])/2
  if any(t[0]<cx<t[2] and t[1]<cy<t[3] for t in trays):inside+=1
 d.rounded_rectangle((18,18,1062,91),radius=14,fill='#13201b')
 d.text((38,31),f'남은 박스 {len(boxes)-inside}개 · 트레이 안 {inside}개',font=font,fill='white')
 t=i/fps;text=''
 for seg in speech['segments']:
  if seg['start']<=t:
   text=''.join(w['word'] for w in seg['words'] if w['end']<=t).strip()
 if text:
  d.rounded_rectangle((48,1780,1032,1883),radius=20,fill='#13201b')
  d.text((78,1804),'음성  '+text,font=voicefont,fill='white')
 rows.append(dict(frame=i,hand=hand,selected_kind=ds[target]['kind'] if target is not None else None))
 if i in (20,60,100,120,140):im.save(R/f'multimodal-{i}.jpg')
 out.write(cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR));i+=1
cap.release();out.release()
(R/'hand_tracking.json').write_text(json.dumps({'method':'color segmentation + fingertip geometry; clip-specific fallback','frames':rows},ensure_ascii=False),encoding='utf-8')
print('RENDERED',i,'hand frames',sum(r['hand'] is not None for r in rows),'selected frames',sum(r['selected_kind'] is not None for r in rows),flush=True)
