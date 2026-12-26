from experiments.semantic_reports import geometry_config as _study_paths
import argparse,json,pathlib,os,time
os.environ.setdefault('YOLO_CONFIG_DIR',str(_study_paths.L / 'metadata/ultralytics'))
os.environ.setdefault('TORCH_HOME',str(_study_paths.M / 'torch_cache'))
from ultralytics import YOLO
p=argparse.ArgumentParser();p.add_argument('--model',default='yolo11s.pt');p.add_argument('--seed',type=int,default=11);p.add_argument('--epochs',type=int,default=100);args=p.parse_args()
R=_study_paths.L;M=_study_paths.M
name=f'enum_{pathlib.Path(args.model).stem}_seed{args.seed}'
# All generated training artifacts/checkpoints live under the model root.
os.chdir(M)
run=R/'logs/training'/name
run.mkdir(parents=True,exist_ok=True)
(M/name).mkdir(parents=True,exist_ok=True)
if not (run/'weights').exists(): (run/'weights').symlink_to(M/name,target_is_directory=True)
model=YOLO(args.model)
model.train(data=str(_study_paths.D / 'enumeration_prepared/dentex.yaml'),epochs=args.epochs,imgsz=1024,batch=12,workers=4,device=0,seed=args.seed,deterministic=True,project=str(R/'logs/training'),name=name,exist_ok=True,pretrained=True,optimizer='AdamW',lr0=0.001,lrf=0.01,weight_decay=0.0005,patience=25,cos_lr=True,mosaic=0.0,close_mosaic=0,fliplr=0.0,flipud=0.0,degrees=3,translate=0.04,scale=0.15,hsv_h=0.0,hsv_s=0.0,hsv_v=0.15,mixup=0.0,copy_paste=0.0,amp=True,plots=True,save=True,verbose=False)
(R/'metadata'/f'{name}.json').write_text(json.dumps({'args':vars(args),'model_dir':str(M/name),'finished':time.time()},indent=2))
