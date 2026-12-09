import av,json,pathlib,numpy as np,pyarrow.parquet as pq,torch
from PIL import ImageDraw,Image
from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
base=pathlib.Path('/home/lerobot/models/pick_box_only1_bbox_work');out=base/'annotation_draft';out.mkdir(exist_ok=True)
root=pathlib.Path('/home/lerobot/.cache/huggingface/lerobot/dino0322/pick_box_only1')
eps=sorted([r for f in (root/'meta/episodes').rglob('*.parquet') for r in pq.read_table(f).to_pylist()],key=lambda r:r['episode_index'])
selected=eps[::5]; jobs={}
for e in selected:
 for cam in ['front','wrist']:
  key='observation.images.'+cam;pfx='videos/'+key
  path=root/'videos'/key/f"chunk-{e[pfx+'/chunk_index']:03d}"/f"file-{e[pfx+'/file_index']:03d}.mp4"
  for frac in [.05,.3,.55,.8,.95]:
   fi=min(e['length']-1,int(e['length']*frac));sec=e[pfx+'/from_timestamp']+fi/30
   jobs.setdefault(path,[]).append((sec,e['episode_index'],fi,cam))
p=AutoProcessor.from_pretrained('IDEA-Research/grounding-dino-tiny',local_files_only=True)
m=AutoModelForZeroShotObjectDetection.from_pretrained('IDEA-Research/grounding-dino-tiny',local_files_only=True).cuda().eval();records=[];thumbs=[]
for path,js in sorted(jobs.items()):
 js.sort();idx=0
 with av.open(str(path)) as cont:
  for frame in cont.decode(video=0):
   t=float(frame.time)
   while idx<len(js) and t>=js[idx][0]-1/60:
    sec,ep,fi,cam=js[idx];idx+=1
    if abs(t-sec)>.05:raise RuntimeError(f'Frame mismatch {t} {sec}')
    im=frame.to_image();x=p(images=im,text='a brown box. a black plastic pallet.',return_tensors='pt',size={'shortest_edge':384,'longest_edge':640}).to('cuda')
    with torch.inference_mode():r=m(**x)
    r=p.post_process_grounded_object_detection(r,x.input_ids,threshold=.3,text_threshold=.25,target_sizes=[(480,640)])[0]
    split='val' if ep%20==0 else 'train';name=f'ep{ep:03d}_{cam}_{fi:05d}';lines=[];dets=[];vis=im.copy();draw=ImageDraw.Draw(vis)
    for b,s,l in zip(r['boxes'].tolist(),r['scores'].tolist(),r['text_labels']):
     cls=1 if ('pallet' in l or 'black' in l) else (0 if ('brown' in l or 'box' in l) else None)
     if cls is None:continue
     x1,y1,x2,y2=np.clip(np.array(b)/[640,480,640,480],0,1)
     if x2<=x1 or y2<=y1:continue
     lines.append(f'{cls} {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}')
     dets.append({'class':cls,'score':s,'xyxy':[float(v) for v in (x1,y1,x2,y2)]})
     draw.rectangle((x1*640,y1*480,x2*640,y2*480),outline=['red','lime'][cls],width=3)
    for folder in ['images','labels','previews']:(out/folder/split).mkdir(parents=True,exist_ok=True)
    im.save(out/'images'/split/(name+'.jpg'),quality=95);vis.save(out/'previews'/split/(name+'.jpg'))
    (out/'labels'/split/(name+'.txt')).write_text('\n'.join(lines)+'\n')
    records.append(dict(name=name,split=split,episode=ep,camera=cam,frame_index=fi,video=str(path),video_timestamp=t,detections=dets,reviewed=False))
    if len(thumbs)<24 and ep%20==0:thumbs.append((name,vis.copy()))
    if len(records)%20==0:print(f'{len(records)}/200',flush=True)
   if idx==len(js):break
 if idx!=len(js):raise RuntimeError('Missing frames')
(out/'manifest.json').write_text(json.dumps({'status':'UNREVIEWED_AUTO_LABELS_NOT_FOR_TRAINING','classes':['box','pallet'],'records':records},indent=2))
(out/'data.yaml').write_text(f'path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: box\n  1: pallet\n')
contact=Image.new('RGB',(1280,260*int(np.ceil(len(thumbs)/4))))
for i,(n,im) in enumerate(thumbs):
 im.thumbnail((320,240));xx=(i%4)*320;yy=(i//4)*260;contact.paste(im,(xx,yy));ImageDraw.Draw(contact).text((xx,yy+240),n,fill='white')
contact.save(out/'review_sheet.jpg');print('DONE',len(records),flush=True)
