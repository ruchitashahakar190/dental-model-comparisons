"""Label-blind registration check for resized/cropped public image reuse.

The criteria precede inspection of these registration outcomes. This supplements
the original exact/pHash audit; it never establishes patient independence.
"""
from experiments.semantic_reports import geometry_config as _study_paths
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib,json,time
from pathlib import Path
import cv2
import imagehash
import numpy as np
from PIL import Image,ImageOps

D=_study_paths.D
L=_study_paths.L
cv2.setNumThreads(1)


def hashes(record):
    with Image.open(record['image']) as im:gray=im.convert('L');gray.thumbnail((768,768));a=np.array(gray)
    variants=[gray]
    activity=(a>10)&(a<245)
    rows=np.flatnonzero(activity.mean(axis=1)>.03);cols=np.flatnonzero(activity.mean(axis=0)>.03)
    if len(rows)>50 and len(cols)>50:variants.append(gray.crop((int(cols[0]),int(rows[0]),int(cols[-1]+1),int(rows[-1]+1))))
    w,h=gray.size
    for fx,fy in [(0,.05),(.05,0),(.05,.05)]:variants.append(gray.crop((int(fx*w),int(fy*h),int((1-fx)*w),int((1-fy)*h))))
    values=[]
    for v in variants:
        values.extend([int(str(imagehash.phash(v,hash_size=8)),16),int(str(imagehash.phash(ImageOps.mirror(v),hash_size=8)),16)])
    return sorted(set(values))


@lru_cache(maxsize=1500)
def image(path,flip):
    with Image.open(path) as im:
        im=im.convert('L');im.thumbnail((768,768));a=np.array(im)
    return np.fliplr(a).copy() if flip else a


@lru_cache(maxsize=2200)
def features(path,flip):
    a=image(path,flip);orb=cv2.ORB_create(nfeatures=2000,fastThreshold=10)
    keypoints,descriptors=orb.detectAndCompute(cv2.equalizeHist(a),None)
    points=np.array([k.pt for k in keypoints],dtype=np.float32).reshape(-1,2)
    return points,descriptors


def register(item):
    query,old,distance=item;best={'a':query['id'],'b':old['id'],'hash_distance':distance,'accepted':False}
    for flip in [False,True]:
        a=image(query['image'],flip);b=image(old['image'],False)
        pa,da=features(query['image'],flip);pb,db=features(old['image'],False)
        if da is None or db is None or min(len(da),len(db))<30:continue
        matches=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da,db,k=2)
        good=[m for pair in matches if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance]
        if len(good)<30:continue
        aa=np.array([pa[m.queryIdx] for m in good]);bb=np.array([pb[m.trainIdx] for m in good])
        transform,inliers=cv2.findHomography(aa,bb,cv2.RANSAC,3.,maxIters=3000,confidence=.999)
        if transform is None or not np.all(np.isfinite(transform)):continue
        valid=inliers.ravel().astype(bool);number=int(valid.sum())
        if number<30 or number/len(good)<.30:continue
        ca=float(np.prod(np.ptp(aa[valid],axis=0))/a.size);cb=float(np.prod(np.ptp(bb[valid],axis=0))/b.size)
        if min(ca,cb)<.15:continue
        warped=cv2.warpPerspective(a.astype(np.float32),transform,(b.shape[1],b.shape[0]))
        support=cv2.warpPerspective(np.ones(a.shape,np.uint8),transform,(b.shape[1],b.shape[0]),flags=cv2.INTER_NEAREST)>0
        mask=support&(warped>10)&(warped<245)&(b>10)&(b<245)
        if mask.sum()<max(10000,.1*min(a.size,b.size)):continue
        x=warped[mask].astype(float);y=b[mask].astype(float)
        if min(x.std(),y.std())<3:continue
        correlation=float(np.corrcoef(x,y)[0,1]);accepted=abs(correlation)>=.90
        result={'a':query['id'],'b':old['id'],'hash_distance':distance,'accepted':bool(accepted),
            'query_flipped':flip,'inliers':number,'ratio':number/len(good),'coverage_query':ca,'coverage_old':cb,
            'registered_correlation':correlation,'pixels':int(mask.sum()),'homography':transform.tolist()}
        if abs(correlation)>abs(best.get('registered_correlation',0)):best=result
        if accepted:return result
    return best


if __name__=='__main__':
    output=L/'metadata/extended_registration_audit.json'
    if output.exists():raise RuntimeError('Refusing overwrite')
    sources={name:json.loads((D/path/'records.json').read_text()) for name,path in {
        'prior_diagnosis':'prepared_v2','DENTEX':'enumeration_prepared','AKUDENTAL':'akudental/prepared',
        'UFBA425':'ufba425/prepared','OPG250':'opg250/prepared'}.items()}
    old=[];seen=set()
    for key in ['prior_diagnosis','DENTEX','AKUDENTAL']:
        for r in sources[key]:
            digest=r.get('pixel_sha256',r['image'])
            if digest not in seen:old.append(r);seen.add(digest)
    queries=sources['UFBA425']+sources['OPG250'];allrecords=old+queries
    start=time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:hs=list(pool.map(hashes,allrecords))
    width=max(map(len,hs));array=np.zeros((len(hs),width),np.uint64)
    for i,h in enumerate(hs):array[i]=np.array(h+[h[0]]*(width-len(h)),dtype=np.uint64)
    items=[]
    for i,query in enumerate(queries):
        index=len(old)+i;maximum=len(old) if i<len(sources['UFBA425']) else index
        distance=np.bitwise_count(array[:maximum,:,None]^array[index,None,:]).min(axis=(1,2))
        for j in np.argsort(distance,kind='stable')[:10]:
            if distance[j]<=24:items.append((query,allrecords[j],int(distance[j])))
    protocol={'created':time.time(),'criteria':{'candidate_top_k':10,'maximum_variant_hash_distance':24,
        'ORB_features':2000,'Lowe_ratio':.75,'RANSAC_pixel_threshold':3.,'minimum_inliers':30,
        'minimum_inlier_ratio':.30,'minimum_inlier_bbox_fraction_each':.15,'minimum_absolute_registered_correlation':.90},
        'purpose':'Image-content-only overlap sensitivity; no labels or predictions used','UFBA_outcomes_already_known':True,
        'OPG_predictions_exist':bool(list((L/'results/semantic_reports').glob('opg250*'))),'candidate_pairs':len(items)}
    (L/'metadata/extended_registration_protocol.json').write_text(json.dumps(protocol,indent=2))
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(register,items))
    result={'protocol':protocol,'old_unique_images':len(old),'query_images':len(queries),'seconds':time.time()-start,
        'accepted_pairs':[r for r in rows if r['accepted']],'candidate_results':rows}
    output.write_text(json.dumps(result,indent=2));print('Candidates',len(rows),'accepted',len(result['accepted_pairs']),'seconds',result['seconds'],flush=True)
    for row in result['accepted_pairs']:print(json.dumps(row),flush=True)
