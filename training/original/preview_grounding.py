import torch,json
from PIL import Image,ImageDraw
from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
root='/home/lerobot/models/pick_box_only1_bbox_work/'
p=AutoProcessor.from_pretrained('IDEA-Research/grounding-dino-tiny',local_files_only=True)
m=AutoModelForZeroShotObjectDetection.from_pretrained('IDEA-Research/grounding-dino-tiny',local_files_only=True).cuda().eval()
canvas=Image.open(root+'samples.jpg');draw=ImageDraw.Draw(canvas);out=[]
for j in range(2):
 for k in range(2):
  im=canvas.crop((j*640,k*480,(j+1)*640,(k+1)*480))
  x=p(images=im,text='a brown box. a black pallet.',return_tensors='pt').to('cuda')
  with torch.inference_mode(): y=m(**x)
  r=p.post_process_grounded_object_detection(y,x.input_ids,threshold=.25,text_threshold=.2,target_sizes=[(480,640)])[0]
  for b,s,l in zip(r['boxes'].tolist(),r['scores'].tolist(),r['text_labels']):
   out.append(dict(camera=['front','wrist'][j],sample=k,box=b,score=s,label=l))
   x1,y1,x2,y2=b;draw.rectangle((x1+j*640,y1+k*480,x2+j*640,y2+k*480),outline='red',width=3);draw.text((x1+j*640,y1+k*480),l,fill='red')
canvas.save(root+'grounding_preview.jpg');open(root+'grounding_preview.json','w').write(json.dumps(out,indent=2))
print('Preview saved',len(out))
