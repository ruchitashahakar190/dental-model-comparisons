"""Matched source-only fine tuning, with/without random anisotropic resizing."""
import argparse,json,os,random
import numpy as np
from .geometry_config import D,L,M
os.environ.setdefault('YOLO_CONFIG_DIR',str(L/'metadata/ultralytics'))


def main():
    import cv2
    from ultralytics import YOLO
    from ultralytics.data.dataset import YOLODataset
    p=argparse.ArgumentParser();p.add_argument('--condition',choices=['control','anisotropic'],required=True)
    p.add_argument('--seed',type=int,default=2026112952);a=p.parse_args()
    original=YOLODataset.get_image_and_label
    def get_image_and_label(self,index,*args,**kwargs):
        label=original(self,index,*args,**kwargs)
        if self.augment and a.condition=='anisotropic' and random.random()<.75:
            image=label['img'];h,w=image.shape[:2];aspect=float(np.exp(random.uniform(np.log(.8),np.log(3.))))
            nw,nh=(1024,round(1024/aspect)) if aspect>=1 else (round(1024*aspect),1024)
            # Instances are normalized at this point. Anisotropic resizing leaves
            # normalized coordinates invariant; later transforms denormalize.
            if not label['instances'].normalized:raise RuntimeError('Expected normalized boxes')
            label['img']=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_LINEAR)
            label['resized_shape']=(nh,nw)
            oh,ow=label['ori_shape'];label['ratio_pad']=(nh/oh,nw/ow)
        return label
    YOLODataset.get_image_and_label=get_image_and_label
    name=f'geometry_yolo11s_{a.condition}_seed{a.seed}'
    run=L/'logs/training'/name;run.mkdir(parents=True,exist_ok=True)
    (M/name).mkdir(exist_ok=True)
    if not (run/'weights').exists():(run/'weights').symlink_to(M/name,target_is_directory=True)
    if (M/name/'last.pt').exists():raise RuntimeError('Refusing overwrite')
    os.chdir(M)
    model=YOLO(M/'enum_yolo11s_seed111/best.pt')
    model.train(data=str(D/'enumeration_prepared/dentex.yaml'),epochs=30,imgsz=1024,batch=12,workers=4,device=0,
        seed=a.seed,deterministic=True,project=str(L/'logs/training'),name=name,exist_ok=True,
        optimizer='AdamW',lr0=.0002,lrf=.01,weight_decay=.0005,patience=100,cos_lr=True,
        mosaic=0.,close_mosaic=0,fliplr=0.,flipud=0.,degrees=3,translate=.04,scale=.15,
        hsv_h=0.,hsv_s=0.,hsv_v=.15,mixup=0.,copy_paste=0.,amp=True,plots=False,save=True,verbose=False)
    (L/'metadata'/f'{name}.json').write_text(json.dumps({'condition':a.condition,'seed':a.seed,'epochs':30,
        'starting_checkpoint':'enum_yolo11s_seed111/best.pt','final_checkpoint':'last.pt',
        'aspect_distribution':'log uniform [0.8,3.0] with probability .75; otherwise native',
        'selection':'Primary final fixed-epoch checkpoint; best native validation checkpoint secondary'},indent=2))


if __name__=='__main__':main()
