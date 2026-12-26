"""Exhaustive label-blind SIFT check of the source folder with known reuse."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json,time
import cv2
import numpy as np
from .extended_image_audit import D,L,image
cv2.setNumThreads(1)
@lru_cache(maxsize=1000)
def descriptors(path):
    a=image(path,False)
    k,d=cv2.SIFT_create(nfeatures=800,contrastThreshold=.02).detectAndCompute(cv2.equalizeHist(a),None)
    return np.array([x.pt for x in k],np.float32),d

def register(item):
    query,old=item;a=image(query['image'],False);b=image(old['image'],False)
    pa,da=descriptors(query['image']);pb,db=descriptors(old['image'])
    out={'a':query['id'],'b':old['id'],'accepted':False,'borderline':False}
    if da is None or db is None or min(len(da),len(db))<12:return out
    matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=32))
    pairs=matcher.knnMatch(da,db,k=2)
    good=[m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance]
    if len(good)<12:return out
    aa=np.array([pa[m.queryIdx] for m in good]);bb=np.array([pb[m.trainIdx] for m in good])
    h,mask=cv2.findHomography(aa,bb,cv2.RANSAC,3.,maxIters=3000,confidence=.999)
    if h is None or not np.all(np.isfinite(h)):return out
    valid=mask.ravel().astype(bool);number=int(valid.sum());ratio=number/len(good)
    if number<12 or ratio<.25:return out
    ca=float(np.prod(np.ptp(aa[valid],axis=0))/a.size);cb=float(np.prod(np.ptp(bb[valid],axis=0))/b.size)
    if min(ca,cb)<.10:return out
    warped=cv2.warpPerspective(a.astype(np.float32),h,(b.shape[1],b.shape[0]))
    support=cv2.warpPerspective(np.ones(a.shape,np.uint8),h,(b.shape[1],b.shape[0]),flags=cv2.INTER_NEAREST)>0
    mask=support&(warped>10)&(warped<245)&(b>10)&(b<245)
    if mask.sum()<max(10000,.1*min(a.size,b.size)):return out
    x=warped[mask].astype(float);y=b[mask].astype(float)
    if min(x.std(),y.std())<3:return out
    corr=float(np.corrcoef(x,y)[0,1]);accepted=number>=30 and ratio>=.30 and min(ca,cb)>=.15 and abs(corr)>=.90
    out.update(accepted=bool(accepted),borderline=bool(abs(corr)>=.75 and not accepted),inliers=number,
        ratio=ratio,coverage_query=ca,coverage_old=cb,registered_correlation=corr,homography=h.tolist())
    return out

if __name__=='__main__':
    destination=L/'metadata/exhaustive_source_registration.json'
    if destination.exists():raise RuntimeError('Refusing overwrite')
    opg=json.loads((D/'opg250/prepared/records.json').read_text());ufba=json.loads((D/'ufba425/prepared/records.json').read_text())
    query=[r for r in opg if r['source_folder']=='folder 1'];assert len(query)==35
    protocol={'created':time.time(),'source_folder': 'folder 1','exhaustive_pairs':len(query)*len(ufba),
        'source_criterion':'35-image folder with two registered UFBA matches; no reference labels or predictions used',
        'SIFT_features':800,'Lowe_ratio':.75,'RANSAC_pixels':3.,'minimum_inliers':30,'minimum_ratio':.30,
        'minimum_bbox_coverage_each':.15,'minimum_abs_correlation':.90,
        'borderline_minimum_inliers':12,'borderline_minimum_bbox_coverage_each':.10,'borderline_abs_correlation':.75,
        'OPG_predictions_exist':bool(list((L/'results/semantic_reports').glob('opg250*'))),
        'sensitivity':'In addition to content-based exclusions, report all primary endpoints after excluding every source_folder=folder 1 image, using the frozen calibration threshold. Mixed source release is never an independent hospital claim.'}
    (L/'metadata/exhaustive_source_registration_protocol.json').write_text(json.dumps(protocol,indent=2))
    start=time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(register,[(a,b) for a in query for b in ufba]))
    result={'protocol':protocol,'seconds':time.time()-start,'accepted_pairs':[r for r in rows if r['accepted']],
        'borderline_pairs':[r for r in rows if r['borderline']],'pairs_examined':len(rows)}
    destination.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
