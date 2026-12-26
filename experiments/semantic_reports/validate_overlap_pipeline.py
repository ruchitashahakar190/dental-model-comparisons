"""Known-transform probes for retrieval/registration; not patient validation."""
import hashlib,json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageEnhance,ImageOps
from .extended_image_audit import D,L,hashes,register
from .source_overlap_sensitivity import register as sift_register

if __name__=='__main__':
    output=L/'metadata/overlap_transform_validation.json'
    if output.exists():raise RuntimeError('Refusing overwrite')
    sources=[]
    for p in ['enumeration_prepared','akudental/prepared','ufba425/prepared','opg250/prepared']:
        sources.extend(json.loads((D/p/'records.json').read_text()))
    seen=set();records=[]
    for r in sources:
        if r['pixel_sha256'] not in seen:seen.add(r['pixel_sha256']);records.append(r)
    basehash=[hashes(r) for r in records]
    chosen=[records[i] for i in [0,100,300]]
    chosen.extend([r for r in records if r['source']=='ufba425'][:3])
    chosen.extend([r for r in records if r['source']=='opg250'][:3])
    cache=D/'overlap_validation';cache.mkdir(exist_ok=True);rows=[]
    for source in chosen:
        im=Image.open(source['image']).convert('L');w,h=im.size
        transforms={
            'crop10':im.crop((int(.1*w),int(.1*h),int(.9*w),int(.9*h))),
            'resize_nonuniform':im.resize((512,512)),
            'padding':ImageOps.expand(im,border=(int(.1*w),int(.15*h)),fill=0),
            'contrast':ImageEnhance.Contrast(im).enhance(.75),
            'jpeg65':im}
        for name,transformed in transforms.items():
            path=cache/(source['id']+'_'+name+('.jpg' if name=='jpeg65' else '.png'))
            transformed.save(path,**({'quality':65} if name=='jpeg65' else {}))
            query={'id':'probe_'+source['id']+'_'+name,'image':str(path)};hs=hashes(query)
            distance=[min((a^b).bit_count() for a in ha for b in hs) for ha in basehash]
            index=next(i for i,r in enumerate(records) if r['id']==source['id'])
            top=np.argsort(distance,kind='stable')[:10].tolist();retrieved=index in top and distance[index]<=24
            orb=register((query,source,distance[index]));sift=sift_register((query,source))
            rows.append({'source':source['id'],'transform':name,'candidate_retrieved':retrieved,
                'hash_distance':distance[index],'ORB_accepted':orb['accepted'],'SIFT_accepted':sift['accepted']})
    result={'created':time.time(),'scope':'Known same-image transformations only; does not establish sensitivity to patient reuse or unknown transformations',
        'probes':len(rows),'retrieval_successes':sum(r['candidate_retrieved'] for r in rows),
        'ORB_registration_successes':sum(r['ORB_accepted'] for r in rows),'SIFT_registration_successes':sum(r['SIFT_accepted'] for r in rows),
        'retrieval_plus_either_registration_successes':sum(r['candidate_retrieved'] and (r['ORB_accepted'] or r['SIFT_accepted']) for r in rows),'rows':rows}
    output.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'}),flush=True)
