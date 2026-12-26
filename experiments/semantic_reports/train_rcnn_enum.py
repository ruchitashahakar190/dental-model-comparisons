"""Architecture-diverse COCO-initialized Faster R-CNN replication."""
from experiments.semantic_reports import geometry_config as _study_paths
import os,sys,pathlib,json,random,time,collections
os.environ.setdefault('TORCH_HOME',str(_study_paths.M / 'torch_cache'))
P=pathlib.Path(__file__).resolve().parents[2];sys.path.insert(0,str(P/'src'))
import torch,numpy as np
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2,FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor
from torch.utils.data import Dataset,DataLoader
from matching import iou
D=_study_paths.D / 'enumeration_prepared';L=_study_paths.L;M=_study_paths.M;M.mkdir(exist_ok=True)
rs={r['id']:r for r in json.loads((D/'records.json').read_text())};splits=json.loads((D/'splits.json').read_text())
random.seed(144);np.random.seed(144);torch.manual_seed(144);torch.cuda.manual_seed_all(144);torch.set_num_threads(4)
class Dental(Dataset):
 def __init__(self,split):self.ids=splits[split];self.train=split=='train'
 def __len__(self):return len(self.ids)
 def __getitem__(self,i):
  r=rs[self.ids[i]]
  with Image.open(r['image']) as v:im=to_tensor(v.convert('RGB'))
  bb=torch.tensor([t['bbox'] for t in r['truth']],dtype=torch.float32).reshape(-1,4);cl=torch.tensor([t['class']+1 for t in r['truth']],dtype=torch.int64)
  if self.train and random.random()<0.0:
   im=im.flip(-1)
   if len(bb):bb[:,[0,2]]=r['width']-bb[:,[2,0]]
  return im,{'boxes':bb,'labels':cl,'image_id':torch.tensor(i)}
def collate(batch):return tuple(zip(*batch))
tr=DataLoader(Dental('train'),batch_size=4,shuffle=True,num_workers=4,collate_fn=collate,pin_memory=True);va=DataLoader(Dental('dev'),batch_size=4,shuffle=False,num_workers=4,collate_fn=collate)
m=fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,min_size=800,max_size=1600,box_score_thresh=.05,box_nms_thresh=.5,box_detections_per_img=100)
m.roi_heads.box_predictor=FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features,33);m.cuda()
opt=torch.optim.SGD([p for p in m.parameters() if p.requires_grad],lr=.005,momentum=.9,weight_decay=.0005);sched=torch.optim.lr_scheduler.MultiStepLR(opt,[15,25],gamma=.1);scaler=torch.amp.GradScaler('cuda');best=-1;hist=[]

def ap50():
 m.eval();pred=[];truth={};idx=0
 with torch.no_grad():
  for ims,targets in va:
   oo=m([im.cuda() for im in ims])
   for o,t in zip(oo,targets):
    truth[idx]=t
    for b,c,s in zip(o['boxes'].cpu().numpy(),o['labels'].cpu().numpy(),o['scores'].cpu().numpy()):pred.append((float(s),idx,int(c),b))
    idx+=1
 aps=[]
 for cl in range(1,33):
  n=sum(int((t['labels']==cl).sum()) for t in truth.values());used=set();tp=[];fp=[]
  for s,i,c,b in sorted(pred,key=lambda x:-x[0]):
   if c!=cl:continue
   compatible=[j for j,y in enumerate(truth[i]['labels']) if int(y)==cl and (i,j) not in used]
   j=max(compatible,key=lambda j:iou(b,truth[i]['boxes'][j].tolist())) if compatible else None
   ok=j is not None and iou(b,truth[i]['boxes'][j].tolist())>=.5
   if ok:used.add((i,j))
   tp.append(int(ok));fp.append(int(not ok))
  if not n:continue
  t=np.cumsum(tp);f=np.cumsum(fp);rec=t/n;prec=t/np.maximum(t+f,1);aps.append(float(np.mean([max(prec[rec>=r],default=0.) for r in np.linspace(0,1,101)])))
 return float(np.mean(aps)),aps
for epoch in range(30):
 m.train();total=0.;n=0;t0=time.time()
 for ims,targets in tr:
  ims=[im.cuda(non_blocking=True) for im in ims];targets=[{k:v.cuda() for k,v in x.items()} for x in targets];opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.float16):losses=m(ims,targets);loss=sum(losses.values())
  if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss {losses}')
  scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),10);scaler.step(opt);scaler.update();total+=float(loss)*len(ims);n+=len(ims)
 sched.step();dev,perclass=ap50();row={'epoch':epoch+1,'train_loss':total/n,'dev_map50':dev,'dev_ap50':perclass,'seconds':time.time()-t0};hist.append(row);print(row,flush=True)
 if dev>best:
  best=dev;torch.save({'state_dict':m.state_dict(),'epoch':epoch+1,'dev_map50':dev,'seed':144},M/'enum_fasterrcnn_seed144.pt')
 (L/'results/enum_fasterrcnn_training.json').write_text(json.dumps({'history':hist,'best_dev_map50':best},indent=2))
