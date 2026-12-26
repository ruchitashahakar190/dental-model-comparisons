"""Threshold-independent greedy matching of frozen candidate assertions."""
import numpy as np

def iou(a,b):
 x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3]);inter=max(0,x2-x1)*max(0,y2-y1)
 area=lambda x:max(0,x[2]-x[0])*max(0,x[3]-x[1])
 union=area(a)+area(b)-inter
 return inter/union if union else 0.

def match(candidates,truth,joint=False,min_iou=.5):
 truth=[t for t in truth if t['class'] in [0,1,2]]
 score_key='joint_confidence' if joint else 'confidence'
 order=sorted(range(len(candidates)),key=lambda i:(-candidates[i][score_key],candidates[i]['original_index']))
 assigned=set();matched=[-1]*len(candidates)
 for i in order:
  c=candidates[i]
  compatible=[j for j,t in enumerate(truth) if j not in assigned and c['class']==t['class'] and (not joint or c['fdi']==t['fdi'])]
  if compatible:
   j=max(compatible,key=lambda j:(iou(c['bbox'],truth[j]['bbox']),-j))
   if iou(c['bbox'],truth[j]['bbox'])>=min_iou:matched[i]=j;assigned.add(j)
 return np.asarray(matched),truth
