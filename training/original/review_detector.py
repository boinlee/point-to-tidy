import argparse,json,pathlib
from PIL import Image,ImageDraw
from ultralytics import YOLO
p=argparse.ArgumentParser();p.add_argument('--model',required=True);a=p.parse_args();b=pathlib.Path(__file__).resolve().parent;src=b/'unseen_review';rs=json.loads((src/'manifest.json').read_text());m=YOLO(a.model);out=[]
for r in rs:
 result=m.predict(str(src/(r['name']+'.jpg')),conf=.3,verbose=False,device=0)[0]
 im=Image.open(src/(r['name']+'.jpg'));draw=ImageDraw.Draw(im);r['detections']=[]
 for bb in result.boxes:
  cls=int(bb.cls[0]);xy=bb.xyxy[0].tolist();score=float(bb.conf[0]);draw.rectangle(xy,outline=['red','lime'][cls],width=3);draw.text((xy[0],xy[1]),f'{m.names[cls]} {score:.2f}',fill='white');r['detections'].append({'class':cls,'xyxy':xy,'confidence':score})
 im.save(src/(r['name']+'_pred.jpg'));out.append(r)
(src/'predictions.json').write_text(json.dumps(out,indent=2))
for cam in ['front','wrist']:
 rows=[r for r in out if r['camera']==cam];canvas=Image.new('RGB',(1280,260*6))
 for i,r in enumerate(rows):
  im=Image.open(src/(r['name']+'_pred.jpg')).resize((320,240));x=i%4*320;y=i//4*260;canvas.paste(im,(x,y));ImageDraw.Draw(canvas).text((x,y+240),r['name'],fill='white')
 canvas.save(src/(cam+'_predictions.jpg'))
print('REVIEW READY',len(out))
