import json,pathlib,cv2,numpy as np,shutil
from PIL import Image,ImageDraw
b=pathlib.Path('/home/lerobot/models/pick_box_only1_bbox_work');src=b/'annotation_draft';dst=b/'annotation_review';dst.mkdir(exist_ok=True)
m=json.loads((src/'manifest.json').read_text());changes=[]
for idx,r in enumerate(m['records']):
 im=np.array(Image.open(src/'images'/r['split']/(r['name']+'.jpg'))); hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV); ds=[]
 for d in r['detections']:
  x1,y1,x2,y2=d['xyxy']; xx1,yy1,xx2,yy2=(int(x1*640),int(y1*480),int(x2*640),int(y2*480));crop=hsv[yy1:yy2,xx1:xx2]
  if not crop.size:continue
  purple=((crop[:,:,0]>100)&(crop[:,:,0]<165)&(crop[:,:,1]>85)).mean();dark=(crop[:,:,2]<95).mean();ratio=(x2-x1)*640/max((y2-y1)*480,1)
  cls=d['class']
  if r['camera']=='front':
   if ratio>1.65 and dark>.22:cls=1
   elif cls==1 and dark<.12:continue
  elif cls==1:
   if purple>.08 or dark<.28:continue
  if cls==0 and purple>.22:continue
  d=dict(d,**{'class':cls});ds.append(d)
 # same-class NMS; remove enclosing duplicate box around pallet
 ds.sort(key=lambda d:d['score'],reverse=True);keep=[]
 for d in ds:
  a=np.array(d['xyxy']);area=(a[2]-a[0])*(a[3]-a[1]);dup=False
  for q in keep:
   bb=np.array(q['xyxy']);inter=np.prod(np.maximum(0,np.minimum(a[2:],bb[2:])-np.maximum(a[:2],bb[:2])));aa=(bb[2]-bb[0])*(bb[3]-bb[1]);iou=inter/(area+aa-inter+1e-8)
   if d['class']==q['class'] and iou>.45:dup=True
  if not dup:keep.append(d)
 if keep!=r['detections']:changes.append(idx)
 r['detections']=keep;r['reviewed']=False;r['review_index']=idx
 for f in ['images','labels']:(dst/f/r['split']).mkdir(parents=True,exist_ok=True)
 shutil.copy2(src/'images'/r['split']/(r['name']+'.jpg'),dst/'images'/r['split']/(r['name']+'.jpg'))
 lines=[]
 for d in keep:
  x1,y1,x2,y2=d['xyxy'];lines.append(f"{d['class']} {(x1+x2)/2} {(y1+y2)/2} {x2-x1} {y2-y1}")
 (dst/'labels'/r['split']/(r['name']+'.txt')).write_text('\n'.join(lines)+'\n')
(dst/'manifest.json').write_text(json.dumps(m,indent=2));(dst/'data.yaml').write_text(f'path: {dst}\ntrain: images/train\nval: images/val\nnames:\n  0: box\n  1: pallet\n')
for cam in ['front','wrist']:
 rs=[r for r in m['records'] if r['camera']==cam]
 for page in range(4):
  canvas=Image.new('RGB',(1600,1300))
  for i,r in enumerate(rs[page*25:(page+1)*25]):
   im=Image.open(dst/'images'/r['split']/(r['name']+'.jpg'));d=ImageDraw.Draw(im)
   for n,box in enumerate(r['detections']):
    x1,y1,x2,y2=box['xyxy'];d.rectangle((x1*640,y1*480,x2*640,y2*480),outline=['red','lime'][box['class']],width=3);d.text((x1*640,y1*480),str(n),fill='white')
   im=im.resize((320,240));x=i%5*320;y=i//5*260;canvas.paste(im,(x,y));ImageDraw.Draw(canvas).text((x,y+240),str(r['review_index'])+' '+r['name'],fill='white')
  canvas.save(dst/f'{cam}_{page}.jpg')
print('Refined',len(changes),'of',len(m['records']))
