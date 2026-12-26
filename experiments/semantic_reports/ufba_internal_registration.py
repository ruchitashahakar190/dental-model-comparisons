"""Post-outcome image-only sensitivity for within-UFBA transformed reuse."""
from concurrent.futures import ThreadPoolExecutor
import json,time
import numpy as np
from .extended_image_audit import D,L,hashes,register

if __name__=='__main__':
    destination=L/'metadata/ufba425_internal_registration.json'
    if destination.exists():raise RuntimeError('Refusing overwrite')
    cases=json.loads((D/'ufba425/prepared/records.json').read_text())
    with ThreadPoolExecutor(max_workers=4) as pool:hs=list(pool.map(hashes,cases))
    width=max(map(len,hs));a=np.asarray([h+[h[0]]*(width-len(h)) for h in hs],np.uint64);items=[]
    for i,case in enumerate(cases):
        if not i:continue
        distances=np.bitwise_count(a[:i,:,None]^a[i,None,:]).min(axis=(1,2))
        for j in np.argsort(distances,kind='stable')[:10]:
            if distances[j]<=24:items.append((case,cases[j],int(distances[j])))
    protocol={'created':time.time(),'status':'Post-outcome label-blind within-source sensitivity; primary split unchanged',
        'criteria':'Same original extended ORB registration thresholds; ten earlier-source candidates at variant hash distance<=24',
        'candidate_pairs':len(items),'images':len(cases),'labels_or_predictions_used':False,
        'if_extra_matches':'Report a frozen-threshold restricted sensitivity; do not replace original primary or retune methods'}
    (L/'metadata/ufba425_internal_registration_protocol.json').write_text(json.dumps(protocol,indent=2))
    start=time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(register,items))
    result={'protocol':protocol,'seconds':time.time()-start,'accepted_pairs':[r for r in rows if r['accepted']],'candidate_results':rows}
    destination.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='candidate_results'}),flush=True)
