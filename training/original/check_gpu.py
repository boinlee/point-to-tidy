import torch,json,time
from lerobot.configs import FeatureType,PolicyFeature
from lerobot_policy_act_bbox import ACTBBoxConfig,ACTBBoxPolicy
out={}
for bs in [1,8]:
 torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
 c=ACTBBoxConfig(input_features={'observation.state':PolicyFeature(type=FeatureType.STATE,shape=(9,)),'observation.environment_state':PolicyFeature(type=FeatureType.ENV,shape=(140,)),**{f'observation.images.{cam}':PolicyFeature(type=FeatureType.VISUAL,shape=(3,480,640)) for cam in ['front','wrist']}},output_features={'action':PolicyFeature(type=FeatureType.ACTION,shape=(9,))},device='cuda',pretrained_backbone_weights=None)
 p=ACTBBoxPolicy(c).cuda().train();t=time.time()
 try:
  b={'observation.state':torch.zeros(bs,9,device='cuda'),'observation.environment_state':torch.zeros(bs,140,device='cuda'),'action':torch.zeros(bs,100,9,device='cuda'),'action_is_pad':torch.zeros(bs,100,dtype=torch.bool,device='cuda'),**{f'observation.images.{cam}':torch.zeros(bs,3,480,640,device='cuda') for cam in ['front','wrist']}}
  with torch.autocast('cuda',dtype=torch.bfloat16): loss,_=p(b)
  loss.backward();torch.cuda.synchronize()
  out[str(bs)]={'forward_backward':True,'loss_finite':bool(torch.isfinite(loss)),'peak_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,'seconds':time.time()-t,'optimizer_step_tested':False}
 except torch.cuda.OutOfMemoryError:out[str(bs)]={'forward_backward':False,'OOM':True}
 finally:
  p.zero_grad(set_to_none=True)
  del p,b
  if 'loss' in globals():del loss
 print(json.dumps(out),flush=True)
open('/home/lerobot/models/pick_box_only1_bbox_work/gpu_check.json','w').write(json.dumps(out,indent=2))
