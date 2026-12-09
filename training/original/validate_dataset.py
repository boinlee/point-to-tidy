import json,pathlib,hashlib,numpy as np,pyarrow.parquet as pq
b=pathlib.Path(__file__).resolve().parent;src=pathlib.Path('/home/lerobot/.cache/huggingface/lerobot/dino0322/pick_box_only1');dst=src.with_name('pick_box_only1_yolo_bbox');key='observation.environment_state'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(1024*1024),b''):h.update(c)
 return h.hexdigest()
arr=[];count=0
for f in sorted((src/'data').rglob('*.parquet')):
 a=pq.read_table(f);c=pq.read_table(dst/f.relative_to(src))
 assert a.equals(c.select(a.column_names)),f'Original columns changed: {f}'
 x=np.array(c[key].to_pylist(),dtype=np.float32);assert x.shape==(len(a),140);arr.append(x);count+=len(a)
x=np.concatenate(arr).reshape(-1,2,2,5,7);assert np.isfinite(x).all();assert ((x>=0)&(x<=1)).all();mask=x[...,6]==1;assert np.isin(x[...,6],[0,1]).all();assert (x[~mask]==0).all();valid=x[mask];assert (valid[:,2]>=valid[:,0]).all() and (valid[:,3]>=valid[:,1]).all();assert np.allclose(valid[:,4],(valid[:,0]+valid[:,2])/2);assert np.allclose(valid[:,5],(valid[:,1]+valid[:,3])/2)
videos=0
for f in (src/'videos').rglob('*.mp4'):
 assert sha(f)==sha(dst/f.relative_to(src));videos+=1
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds=LeRobotDataset('dino0322/pick_box_only1_yolo_bbox',root=dst,video_backend='pyav',delta_timestamps={'action':[i/30 for i in range(100)]})
for idx in [0,500,len(ds)//2,len(ds)-1]:
 r=ds[idx];assert tuple(r[key].shape)==(140,);assert tuple(r['action'].shape)==(100,9)
 for cam in ['front','wrist']:assert tuple(r['observation.images.'+cam].shape)==(3,480,640)
r={'frames':count,'episodes':ds.num_episodes,'original_columns_identical':True,'video_sha256_matches':videos,'bbox_dimension':140,'all_values_valid':True,'LeRobot_real_loader_passed':True,'presence_fraction':{cam:{cls:float(x[:,ci,cl,:,6].max(axis=1).mean()) for cl,cls in enumerate(['box','pallet'])} for ci,cam in enumerate(['front','wrist'])},'note':'presence_fraction is detector output rate, not detection accuracy'}
(b/'dataset_validation.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
