"""Add exact YOLO-ACT features to an existing v3 dataset without altering source.
Requires a reviewed box/pallet detector. Videos are copied via reflink when possible.
"""
import argparse,json,pathlib,subprocess,shutil
import av,numpy as np,pyarrow as pa,pyarrow.parquet as pq
from lerobot_policy_act_bbox.bbox import BBoxConfig,load_detector,bbox_dataset_feature
p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--source',default='/home/lerobot/.cache/huggingface/lerobot/dino0322/pick_box_only1');p.add_argument('--output',default='/home/lerobot/.cache/huggingface/lerobot/dino0322/pick_box_only1_yolo_bbox');a=p.parse_args()
src=pathlib.Path(a.source);dst=pathlib.Path(a.output)
if dst.exists():raise FileExistsError(dst)
info=json.loads((src/'meta/info.json').read_text());cams=['front','wrist'];classes=['box','pallet'];fps=info['fps']
det,settings=load_detector(BBoxConfig(model=a.model,classes=classes,conf=.3,device='cuda',is_bgr_input=False))
feature=bbox_dataset_feature(cams,settings);key='observation.environment_state';dim=feature[key]['shape'][0]
eps=sorted([e for f in (src/'meta/episodes').rglob('*.parquet') for e in pq.read_table(f).to_pylist()],key=lambda e:e['episode_index'])
assert len(eps)==info['total_episodes']
bbox=np.zeros((info['total_frames'],dim),dtype=np.float32);filled=np.zeros((len(bbox),2),bool)
# Each video is decoded sequentially; row mapping uses episode video timestamps.
for ci,cam in enumerate(cams):
 vk='observation.images.'+cam;pref='videos/'+vk;groups={}
 for e in eps:
  path=src/info['video_path'].format(video_key=vk,chunk_index=e[pref+'/chunk_index'],file_index=e[pref+'/file_index'])
  groups.setdefault(path,[]).append(e)
 for path,episodes in sorted(groups.items()):
  wanted={}
  for e in episodes:
   start=round(e[pref+'/from_timestamp']*fps)
   for fi in range(e['length']):
    k=start+fi
    if k in wanted:raise ValueError('overlapping video frames')
    wanted[k]=e['dataset_from_index']+fi
  pending=[];rows=[]
  def flush():
   if not pending:return
   for row,dets in zip(rows,det(pending),strict=True):
    values=[]
    for boxes in dets:
     for si in range(5):
      if si<len(boxes):
       x1,y1,x2,y2=map(float,boxes[si]);values.extend([x1,y1,x2,y2,(x1+x2)/2,(y1+y2)/2,1.])
      else:values.extend([0.]*7)
    assert not filled[row,ci], 'duplicate frame'
    bbox[row,ci*70:(ci+1)*70]=values;filled[row,ci]=True
   pending.clear();rows.clear()
  with av.open(str(path)) as cont:
   for f in cont.decode(video=0):
    vi=round(float(f.time)*fps)
    if vi not in wanted:continue
    rows.append(wanted[vi]);pending.append(f.to_ndarray(format='rgb24'))
    if len(pending)==32:flush()
   flush()
  print(cam,path.name,int(filled[:,ci].sum()),flush=True)
assert filled.all(),'missing aligned frames'
assert np.isfinite(bbox).all() and (bbox>=0).all() and (bbox<=1).all()
# No publication of a partial dataset.
stage=dst.with_name(dst.name+'.building')
if stage.exists():raise FileExistsError(stage)
subprocess.run(['cp','-a','--reflink=auto',str(src),str(stage)],check=True)
def stats(x):
 r={k:fn(x,axis=0).tolist() for k,fn in [('min',np.min),('max',np.max),('mean',np.mean),('std',np.std)]};r['count']=[len(x)]
 for q in [.01,.1,.5,.9,.99]:r['q'+str(round(q*100)).zfill(2)]=np.quantile(x,q,axis=0).tolist()
 return r
for f in (stage/'data').rglob('*.parquet'):
 t=pq.read_table(f);ix=t['index'].to_numpy();assert len(set(ix))==len(ix)
 t=t.append_column(key,pa.array(bbox[ix].tolist(),type=pa.list_(pa.float32(),dim)));pq.write_table(t,f)
for f in (stage/'meta/episodes').rglob('*.parquet'):
 t=pq.read_table(f);rows=t.to_pylist();ss=[stats(bbox[e['dataset_from_index']:e['dataset_to_index']]) for e in rows]
 for k in ss[0]:t=t.append_column('stats/'+key+'/'+k,pa.array([s[k] for s in ss]))
 pq.write_table(t,f)
info['features'].update(feature);(stage/'meta/info.json').write_text(json.dumps(info,indent=2))
s=json.loads((stage/'meta/stats.json').read_text());s[key]=stats(bbox);(stage/'meta/stats.json').write_text(json.dumps(s,indent=2))
(stage/'bbox_build_manifest.json').write_text(json.dumps({'source':str(src),'frames':len(bbox),'detector':settings,'cameras':cams,'original_rgb_preserved':True,'action_state_unchanged':True},indent=2))
stage.rename(dst);print('COMPLETE',dst)
