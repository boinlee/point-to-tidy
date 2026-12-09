from ultralytics import YOLO
m=YOLO('yolo11n.pt')
m.train(data='/home/lerobot/models/pick_box_only1_bbox_work/annotation_review/data.yaml',epochs=100,patience=20,imgsz=640,batch=8,device=0,workers=2,project='/home/lerobot/models/pick_box_only1_bbox_work/detector_runs',name='box_pallet_v1',seed=42,deterministic=True,cache=True,amp=True,plots=True,close_mosaic=10,mosaic=.5,fliplr=.0,translate=.1,scale=.3,hsv_h=.01,hsv_s=.25,hsv_v=.25)
