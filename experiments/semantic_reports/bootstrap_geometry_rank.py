"""Paired aggregate-AP bootstrap with cached per-image COCO matchings."""
import argparse,contextlib,io,json,time
from pathlib import Path
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from .geometry_config import D,L
from .analyze_geometry_variants import official_metrics


def build_cache(predictions,truth,ids):
    annotations=[];detections=[];classes=sorted({t['fdi'] for items in truth.values() for t in items})
    for j,ident in enumerate(ids):
        for t in truth[ident]:
            x,y,x2,y2=t['bbox'];annotations.append({'id':len(annotations)+1,'image_id':j+1,'category_id':t['fdi'],
                'bbox':[x,y,x2-x,y2-y],'area':(x2-x)*(y2-y),'iscrowd':0})
        for c in predictions[ident]:
            x,y,x2,y2=c['bbox'];detections.append({'image_id':j+1,'category_id':c['fdi'],'bbox':[x,y,x2-x,y2-y],'score':c['confidence']})
    with contextlib.redirect_stdout(io.StringIO()):
        gt=COCO();gt.dataset={'images':[{'id':j+1} for j in range(len(ids))],
            'categories':[{'id':c,'name':str(c)} for c in classes],'annotations':annotations,'info':{}};gt.createIndex()
        dt=gt.loadRes(detections);ev=COCOeval(gt,dt,'bbox');ev.params.iouThrs=np.array([.5]);ev.evaluate();ev.accumulate()
    cache={};ambiguous=[]
    for cl in classes:
        scores=[];tp=[];fp=[];case=[];n_gt=np.zeros(len(ids),dtype=np.int32)
        for e in ev.evalImgs:
            if e is None or e['category_id']!=cl or e['aRng']!=[0,1e10]:continue
            j=e['image_id']-1;n_gt[j]=int(np.sum(~np.asarray(e['gtIgnore'],bool)))
            s=np.array(e['dtScores']);ignore=np.asarray(e['dtIgnore'][0],bool);matched=np.asarray(e['dtMatches'][0])>0
            # Weighted repetition is exact unless a same-case score tie mixes
            # true and false detections; refuse rather than silently approximate.
            for value in np.unique(s):
                indices=(s==value)&~ignore
                if np.any(matched[indices]) and np.any(~matched[indices]):ambiguous.append((cl,j,float(value)))
            scores.extend(s);tp.extend(matched&~ignore);fp.extend(~matched&~ignore);case.extend([j]*len(s))
        order=np.argsort(-np.array(scores),kind='stable')
        cache[cl]={'tp':np.array(tp,dtype=np.int8)[order],'fp':np.array(fp,dtype=np.int8)[order],
                   'case':np.array(case,dtype=int)[order],'n_gt':n_gt}
    if ambiguous:raise RuntimeError('Requires explicit tie expansion: '+str(ambiguous[:10]))
    p=ev.eval['precision'][:,:,:,0,-1];official=float(p[p>-1].mean())
    return cache,official


def weighted_ap(cache,counts,block=250):
    counts=np.atleast_2d(counts);out=np.zeros(len(counts));valid=np.zeros(len(counts));grid=np.linspace(0,1,101)
    for cl,c in cache.items():
        n_gt=counts@c['n_gt'];valid+=n_gt>0
        if not len(c['case']):continue
        for start in range(0,len(counts),block):
            stop=min(start+block,len(counts));weight=counts[start:stop,c['case']]
            tp=np.cumsum(weight*c['tp'],axis=1);fp=np.cumsum(weight*c['fp'],axis=1)
            precision=tp/np.maximum(tp+fp,1);envelope=np.maximum.accumulate(precision[:,::-1],axis=1)[:,::-1]
            for j in range(stop-start):
                n=n_gt[start+j]
                if not n:continue
                indices=np.searchsorted(tp[j]/n,grid,side='left');values=np.zeros(101);ok=indices<tp.shape[1]
                values[ok]=envelope[j,indices[ok]];out[start+j]+=values.mean()
    return out/np.maximum(valid,1)


def duplicated_coco(predictions,truth,ids,counts):
    pt={};gt={};number=0
    for ident,count in zip(ids,counts):
        for copy in range(int(count)):
            key=f'{number:06d}';number+=1;pt[key]=predictions[ident];gt[key]=truth[ident]
    return official_metrics(pt,gt)['AP50']


def main():
    p=argparse.ArgumentParser();p.add_argument('--low-floor',action='store_true');p.add_argument('--draws',type=int,default=5000);p.add_argument('--out',type=Path);args=p.parse_args()
    start=time.time();rec={r['id']:r for r in json.loads((D/'ufba425/prepared/records.json').read_text())}
    ids=sorted(json.loads((D/'ufba425/prepared/splits.json').read_text())['test']);truth={i:rec[i]['truth'] for i in ids}
    names=['enum_yolo11s_seed111','enum_yolov8s_seed122'];configurations={}
    for name in names:
        suffix='_ufba425_lowfloor' if args.low_floor else ''
        rows=list(map(json.loads,(L/'results/geometry'/f'sweep_external_{name}{suffix}.jsonl').read_text().splitlines()))
        for tag,aspect in [('observed',None),('source_aspect',2.15235562)]:
            configurations[name+'|'+tag]={r['id']:r['candidates'] for r in rows if r['dataset']=='UFBA425' and r['aspect']==aspect}
    for label,file in [('rcnn_stock','rcnn'),('rcnn_long1024','rcnn_longside1024')]:
        suffix='_ufba_lowfloor' if args.low_floor else ''
        rows=list(map(json.loads,(L/'results/geometry'/f'{file}{suffix}_predictions.jsonl').read_text().splitlines()))
        for tag,variant in [('observed','preserve'),('source_aspect','fixed_source_median')]:
            configurations[label+'|'+tag]={r['id']:r['candidates'] for r in rows if r['stage']=='external' and r['dataset']=='UFBA425' and r['variant']==variant}
    rng=np.random.default_rng(2026112961);counts=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=args.draws)
    samples={};point={};validations=[]
    for name,pr in configurations.items():
        assert set(pr)==set(ids);cache,official=build_cache(pr,truth,ids)
        computed=float(weighted_ap(cache,np.ones(len(ids),dtype=int))[0]);assert abs(computed-official)<1e-12,(name,computed,official)
        for j in range(3):
            a=float(weighted_ap(cache,counts[j])[0]);b=duplicated_coco(pr,truth,ids,counts[j]);assert abs(a-b)<1e-12,(name,j,a,b)
            validations.append({'configuration':name,'resample':j,'cached':a,'fresh_ID_COCO':b})
        samples[name]=weighted_ap(cache,counts);point[name]=official;print('AP cache and duplicate-ID validation passed',name,flush=True)
    contrasts={}
    for tag in ['observed','source_aspect']:
        for yolo in names:
            for rcnn in ['rcnn_stock','rcnn_long1024']:
                key=rcnn+'-'+yolo+'|'+tag;d=samples[rcnn+'|'+tag]-samples[yolo+'|'+tag]
                contrasts[key]={'point':point[rcnn+'|'+tag]-point[yolo+'|'+tag],
                    'ci95':np.quantile(d,[.025,.975]).tolist(),'ci97_5':np.quantile(d,[.0125,.9875]).tolist(),
                    'ci_family8':np.quantile(d,[.05/16,1-.05/16]).tolist()}
    output={'status':'Retrospective paired aggregate AP50; no global search-adjusted inference',
        'n_cases':len(ids),'draws':args.draws,'seed':2026112961,'confidence_floor':.001 if args.low_floor else .05,
        'point_AP50':point,'contrasts':contrasts,'independent_duplicate_ID_validations':validations,'seconds':time.time()-start}
    out=args.out or L/'results/geometry'/('rank_bootstrap_lowfloor.json' if args.low_floor else 'rank_bootstrap.json')
    out.write_text(json.dumps(output,indent=2));print('Wrote',out,flush=True)


if __name__=='__main__':main()
