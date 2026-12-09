import json,pathlib,numpy as np
from PIL import Image
from lerobot_policy_act_bbox.bbox import BBoxConfig,load_detector,measure_latency_ms
b=pathlib.Path(__file__).resolve().parent
det,settings=load_detector(BBoxConfig(model=str(b/'detector/box_pallet_best.pt'),classes=['box','pallet'],conf=.3,device='cuda',is_bgr_input=False))
frames=[np.array(Image.open(next((b/'unseen_review').glob(f'ep021_{cam}_*.jpg')))) for cam in ['front','wrist']]
import time
for _ in range(3):det(frames)
t=[]
for _ in range(30):
 start=time.perf_counter();det(frames);t.append((time.perf_counter()-start)*1000)
r={'two_camera_latency_ms_p50':float(np.median(t)),'two_camera_latency_ms_p95':float(np.percentile(t,95)),'measured_fps_ceiling_detector_only':1000/float(np.median(t)),'robot_loop_tested':False,'settings':settings}
(b/'detector_runtime.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot_policy_act_bbox.bbox import YoloBBoxStep,bbox_feature_names
root='/home/lerobot/.cache/huggingface/lerobot/dino0322/pick_box_only1_yolo_bbox'
ds=LeRobotDataset('dino0322/pick_box_only1_yolo_bbox',root=root,video_backend='pyav')
step=YoloBBoxStep(detector=det,cameras=['front','wrist'],classes=['box','pallet']);names=bbox_feature_names(['front','wrist'],['box','pallet']);checks=[]
for idx in [100,10000,50000,89000]:
 sample=ds[idx];obs={cam:(sample['observation.images.'+cam].permute(1,2,0).numpy()*255).round().astype(np.uint8) for cam in ['front','wrist']};v=step.observation(obs);actual=np.array([v[n] for n in names]);expected=sample['observation.environment_state'].numpy();err=float(np.abs(actual-expected).max());ok=bool(np.allclose(actual,expected,atol=.02));checks.append({'index':idx,'max_coordinate_difference':err,'pass':ok})
r['offline_vs_live_pipeline']=checks
(b/'detector_runtime.json').write_text(json.dumps(r,indent=2));print(json.dumps(checks,indent=2));assert all(c['pass'] for c in checks)
