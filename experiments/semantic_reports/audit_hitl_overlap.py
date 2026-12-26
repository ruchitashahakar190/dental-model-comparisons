"""Image-content-only overlap screening before fresh-cohort model inference."""
import collections,hashlib,json,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image,ImageOps
from .audit_experiment import D,L
from .extended_image_audit import hashes,register


def thumbnail(r):
    with Image.open(r['image']) as im:a=np.asarray(im.convert('L').resize((128,64),Image.Resampling.BILINEAR),dtype=np.float32)
    a=a.ravel();a-=a.mean();a/=max(float(np.linalg.norm(a)),1e-6);return a


def main():
    start=time.time();queries=json.loads((D/'hitl598/prepared/records.json').read_text());old=[];seen=set()
    for path in ['prepared_v2','enumeration_prepared','akudental/prepared','ufba425/prepared','opg250/prepared']:
        for r in json.loads((D/path/'records.json').read_text()):
            if r['pixel_sha256'] not in seen:old.append(r);seen.add(r['pixel_sha256'])
    allrecords=old+queries
    with ThreadPoolExecutor(max_workers=4) as pool:
        hs=list(pool.map(hashes,allrecords));thumb=np.stack(list(pool.map(thumbnail,allrecords)))
    width=max(map(len,hs));arr=np.zeros((len(hs),width),np.uint64)
    for i,h in enumerate(hs):arr[i]=np.array(h+[h[0]]*(width-len(h)),dtype=np.uint64)
    corr=thumb[len(old):]@thumb.T
    # Horizontal mirror correlation is a candidate screen only; registration
    # independently tests both orientations and a supported homography.
    mirrored=thumb.reshape(-1,64,128)[:,:,::-1].reshape(len(allrecords),-1)
    corr=np.maximum(np.abs(corr),np.abs(thumb[len(old):]@mirrored.T))
    items=[];exact=[]
    for i,q in enumerate(queries):
        index=len(old)+i;distance=np.bitwise_count(arr[:index,:,None]^arr[index,None,:]).min(axis=(1,2))
        chosen=set(int(j) for j in np.argsort(distance,kind='stable')[:10] if distance[j]<=24)
        chosen.update(int(j) for j in np.argsort(-corr[i,:index],kind='stable')[:10] if corr[i,j]>=.55)
        for j in range(index):
            if q['pixel_sha256']==allrecords[j]['pixel_sha256']:
                chosen.add(j);exact.append((q['id'],allrecords[j]['id']))
        items.extend((q,allrecords[j],int(distance[j])) for j in sorted(chosen))
    protocol={'created':time.time(),'old_unique':len(old),'query_images':len(queries),'candidate_pairs':len(items),
        'hash_variants':'original,activitycrop,5percentbordercrops; mirrored','hash_top_k':10,'max_hash_distance':24,
        'normalized_thumbnail':'128x64,mean-centred,L2; max absolute correlation over original and mirror',
        'thumbnail_top_k':10,'minimum_thumbnail_correlation_for_candidate':.55,
        'registration':'existing frozen ORB homography and registered correlation>=.90 criteria',
        'target_predictions_have_not_run':True,'labels_not_used_for_overlap':True}
    (L/'metadata/hitl598_overlap_protocol.json').write_text(json.dumps(protocol,indent=2))
    print('Registering',len(items),'candidates',flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:registered=list(pool.map(register,items))
    accepted=[r for r in registered if r['accepted']];links=[(r['a'],r['b']) for r in accepted]+exact
    parent={r['id']:r['id'] for r in allrecords}
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for a,b in links:
        ra,rb=root(a),root(b)
        if ra!=rb:parent[ra]=rb
    old_roots={root(r['id']) for r in old};groups=collections.defaultdict(list)
    for q in queries:groups[root(q['id'])].append(q['id'])
    rec={r['id']:r for r in queries};excluded={};representatives=[]
    for cluster,ids in groups.items():
        if cluster in old_roots:
            for i in ids:excluded[i]='registered_cross-source_reuse'
            continue
        eligible=sorted(i for i in ids if rec[i]['truth'])
        if eligible:
            representatives.append(eligible[0])
            for i in eligible[1:]:excluded[i]='internal_registered_duplicate'
        for i in ids:
            if not rec[i]['truth']:excluded[i]='no_valid_annotation'
    representatives=sorted(representatives)
    unique=[i for i in representatives if len({t['fdi'] for t in rec[i]['truth']})==len(rec[i]['truth'])]
    result={'protocol':protocol,'seconds':time.time()-start,'exact_pairs':exact,'accepted_pairs':accepted,
        'candidate_results':registered,'excluded':excluded,'all_valid_representatives':representatives,
        'unique_class_representatives':unique,'n_valid_representatives':len(representatives),'n_unique_classes':len(unique)}
    (L/'metadata/hitl598_overlap.json').write_text(json.dumps(result,indent=2))
    (D/'hitl598/prepared/splits.json').write_text(json.dumps({'test':representatives,'unique_class_test':unique},indent=2))
    print('Accepted',len(accepted),'validreps',len(representatives),'uniqueclass',len(unique),'excluded',len(excluded),'seconds',time.time()-start,flush=True)


if __name__=='__main__':main()
