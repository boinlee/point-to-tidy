import pathlib,json,av,numpy as np,pyarrow.parquet as pq
from PIL import Image,ImageDraw
b=pathlib.Path(__file__).resolve().parent;src=pathlib.Path('/home/lerobot/.cache/huggingface/lerobot/dino0322/pick_box_only1_yolo_bbox');info=json.loads((src/'meta/info.json').read_text());e=next(e for f in (src/'meta/episodes').rglob('*.parquet') for e in pq.read_table(f).to_pylist() if e['episode_index']==21)
tables=[pq.read_table(f,filters=[('episode_index','=',21)]) for f in (src/'data').rglob('*.parquet')];t=next(t for t in tables if len(t));ix=np.argsort(t['frame_index'].to_numpy());boxes=np.array(t['observation.environment_state'].to_pylist())[ix].reshape(-1,2,2,5,7)
frames=[]
for ci,cam in enumerate(['front','wrist']):
 vk='observation.images.'+cam;pref='videos/'+vk;p=src/info['video_path'].format(video_key=vk,chunk_index=e[pref+'/chunk_index'],file_index=e[pref+'/file_index']);start=round(e[pref+'/from_timestamp']*30);ims=[]
 with av.open(str(p)) as cont:
  for f in cont.decode(video=0):
   fi=round(float(f.time)*30)-start
   if fi<0:continue
   if fi>=e['length']:break
   im=f.to_image();d=ImageDraw.Draw(im)
   for cl in range(2):
    for box in boxes[fi,ci,cl]:
     if not box[6]:continue
     d.rectangle((box[0]*640,box[1]*480,box[2]*640,box[3]*480),outline=['red','lime'][cl],width=3)
   d.text((8,8),f'episode21 {cam} frame {fi} box=red pallet=green',fill='white');ims.append(im)
 frames.append(ims)
assert len(frames[0])==len(frames[1])==e['length']
out=av.open(str(b/'bbox_episode21_preview.mp4'),'w');s=out.add_stream('libx264',rate=30);s.width=1280;s.height=480;s.pix_fmt='yuv420p';s.options={'crf':'23','preset':'fast'}
for i in range(e['length']):
 im=Image.new('RGB',(1280,480));im.paste(frames[0][i],(0,0));im.paste(frames[1][i],(640,0))
 for pkt in s.encode(av.VideoFrame.from_image(im)):out.mux(pkt)
for pkt in s.encode():out.mux(pkt)
out.close();print('PREVIEW DONE')
