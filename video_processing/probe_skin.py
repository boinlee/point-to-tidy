from pathlib import Path
import cv2,numpy as np
from PIL import Image
R=Path(__file__).parent
def hand_region(fr):
 h,w=fr.shape[:2];rgb=cv2.cvtColor(cv2.GaussianBlur(fr,(9,9),0),cv2.COLOR_BGR2RGB).astype(np.int16);ycc=cv2.cvtColor(fr,cv2.COLOR_BGR2YCrCb)
 r,g,b=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
 mask=(((r-g)>1.7*(g-b)+5)&(g>b-8)&(r>150)).astype(np.uint8)*255
 mask[:int(h*.57)]=0
 mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
 mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((13,13),np.uint8))
 cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
 candidates=[c for c in cs if cv2.contourArea(c)>3000 and c[:,:,1].max()>h*.85 and c[:,:,1].min()<h*.84]
 if not candidates:return None
 c=max(candidates,key=cv2.contourArea);pts=c[:,0];top=pts[:,1].min();tip=pts[pts[:,1]<top+12].mean(axis=0)
 upper=pts[(pts[:,1]>top+65)&(pts[:,1]<top+230)]
 if len(upper)<3:return None
 base=np.median(upper,axis=0);v=tip-base;norm=np.linalg.norm(v)
 if norm<30:return None
 return dict(tip=tip.tolist(),direction=(v/norm).tolist(),contour=pts.tolist(),method='skin_region_fingertip',pose='point')
if __name__=='__main__':
 cap=cv2.VideoCapture(str(R.parent/'이거 담아줘 영상.mp4'));thumbs=[]
 for i in [0,20,40,60,80,100,120,140,160,180]:
  cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,fr=cap.read();hand=hand_region(fr)
  if hand:
   c=np.array(hand['contour'],np.int32);cv2.polylines(fr,[c],True,(0,255,0),4);p=np.array(hand['tip']);v=np.array(hand['direction']);cv2.arrowedLine(fr,tuple(p.astype(int)),tuple((p+300*v).astype(int)),(0,0,255),6)
  cv2.putText(fr,str(i),(40,150),cv2.FONT_HERSHEY_SIMPLEX,3,(0,0,255),5)
  thumbs.append(cv2.resize(fr,(270,480)))
 Image.fromarray(cv2.cvtColor(np.vstack([np.hstack(thumbs[:5]),np.hstack(thumbs[5:])]),cv2.COLOR_BGR2RGB)).save(R/'skin-review.jpg')


