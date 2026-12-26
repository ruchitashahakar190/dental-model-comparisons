"""Independent CPU reconstruction of stored spatial endpoints and headline AP."""
import argparse,json,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from .geometry_config import D,L


def independent_metrics(predictions,truth,confidence):
    p=[r for r in predictions if r['confidence']>=confidence];n,m=len(p),len(truth)
    boxes=np.asarray([r['bbox'] for r in p],float).reshape(-1,4);refs=np.asarray([r['bbox'] for r in truth],float).reshape(-1,4)
    pairs=[]
    if n and m:
        widths=np.maximum(0,np.minimum(boxes[:,None,2],refs[None,:,2])-np.maximum(boxes[:,None,0],refs[None,:,0]))
        heights=np.maximum(0,np.minimum(boxes[:,None,3],refs[None,:,3])-np.maximum(boxes[:,None,1],refs[None,:,1]))
        areas=(boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]);other=(refs[:,2]-refs[:,0])*(refs[:,3]-refs[:,1])
        intersection=widths*heights;iou=intersection/np.maximum(areas[:,None]+other[None,:]-intersection,1e-12);valid=iou>=.5
        # Explicit unmatched columns, plus an independent sparse-cardinality check.
        cost=np.zeros((n,m+n));cost[:,:m]=np.where(valid,-(min(n,m)+1)-iou,1e6)
        ii,jj=linear_sum_assignment(cost)
        pairs=[(i,j) for i,j in zip(ii,jj) if j<m and valid[i,j]]
        cardinality=int(np.sum(maximum_bipartite_matching(csr_matrix(valid),perm_type='column')>=0))
        assert len(pairs)==cardinality
    correct=sum(p[i]['fdi']==truth[j]['fdi'] for i,j in pairs);wrong=len(pairs)-correct
    return {'detections':n,'reference_instances':m,'spatial_matches':len(pairs),'correct_numbered_matches':correct,
        'relabels':wrong,'deletions':n-len(pairs),'insertions':m-len(pairs),
        'presence_exact':{r['fdi'] for r in p}=={r['fdi'] for r in truth},
        'grounded_exact':correct==n==m,'correction_operations':wrong+n+m-2*len(pairs)}


def scaled_truth(record,variant,side=512):
    if variant=='native':return record['truth']
    w,h=record['width'],record['height']
    if variant in ['stretch512','square']:
        sx,sy=512/w,512/h;px=py=0
    else:
        if variant=='source_median512':rw,rh=512,round(512/2.15235562)
        else:rw,rh=round(512*w/max(w,h)),round(512*h/max(w,h))
        sx,sy=rw/w,rh/h;px,py=(512-rw)//2,(512-rh)//2
    return [{**t,'bbox':[t['bbox'][0]*sx+px,t['bbox'][1]*sy+py,t['bbox'][2]*sx+px,t['bbox'][3]*sy+py]} for t in record['truth']]


def factorial_truth(record,variant):
    if variant=='native':return record['truth']
    w,h=record['width'],record['height'];resolution=int(variant.rsplit('_',1)[1])
    if variant.startswith('stretch'):return [{**t,'bbox':(np.array(t['bbox'])*np.array([1024/w,1024/h]*2)).tolist()} for t in record['truth']]
    rw,rh=round(resolution*w/max(w,h)),round(resolution*h/max(w,h));px,py=(resolution-rw)//2,(resolution-rh)//2
    return [{**t,'bbox':[(t['bbox'][0]*rw/w+px)*1024/resolution,(t['bbox'][1]*rh/h+py)*1024/resolution,
        (t['bbox'][2]*rw/w+px)*1024/resolution,(t['bbox'][3]*rh/h+py)*1024/resolution]} for t in record['truth']]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--with-ap',action='store_true');parser.add_argument('--out',type=Path)
    args=parser.parse_args();start=time.time();root=L/'results/geometry'
    sources={};byid={}
    for name,path in [('DENTEX','enumeration_prepared'),('AKUDENTAL','akudental/prepared'),('UFBA425','ufba425/prepared'),
        ('OPG250','opg250/prepared'),('HITL588','hitl598/prepared'),('findings','prepared_v2')]:
        records={r['id']:r for r in json.loads((D/path/'records.json').read_text())};sources[name]=records
        if name!='findings':
            for ident,record in records.items():
                assert ident not in byid;byid[ident]=record
    rendered={}
    for path in ['geometry_pilot','geometry_hitl']:
        for r in json.loads((D/path/'records.json').read_text()):rendered[r['id'],r['variant']]=r
    hitl_ids=set(json.loads((D/'hitl598/prepared/splits.json').read_text())['test'])
    file_reports={};threshold_counts=Counter();primary_groups=defaultdict(dict)
    files=[f for f in sorted(root.glob('*.jsonl')) if f.name not in ['blind_control_cases.jsonl','sweep_dev_selected_cases.jsonl','sweep_external_selected_cases.jsonl']]
    for file in files:
        count=0;local=Counter();ids=defaultdict(set)
        for line in file.open():
            row=json.loads(line)
            if 'candidates' not in row or 'metrics' not in row:continue
            ident=row['id'];variant=row.get('variant','native');key=(file.name,ident,variant,row.get('aspect'))
            if file.name=='pathology_pilot.jsonl':
                record=sources['findings'][ident];truth=[{**t,'fdi':t['class']} for t in scaled_truth(record,variant)]
            elif file.name.startswith('factorial_'):truth=factorial_truth(byid[ident],variant)
            elif file.name.startswith('native_padding_'):
                truth=[{**t,'bbox':(np.array(t['bbox'])+np.tile(row['offset'],2)).tolist()} for t in byid[ident]['truth']]
            elif file.name.startswith('hitl_') or file.name=='pilot_predictions.jsonl' or row.get('stage')=='pilot':truth=rendered[ident,variant]['truth']
            elif file.name.startswith('sweep_dev_') and row.get('condition')=='square':truth=scaled_truth(byid[ident],'square')
            else:truth=byid[ident]['truth']
            assert all(np.isfinite(c['bbox']).all() and np.isfinite(c['confidence']) for c in row['candidates'])
            assert len(truth)==len((sources['findings'] if file.name=='pathology_pilot.jsonl' else byid)[ident]['truth'])
            for confidence,expected in row['metrics'].items():
                actual=independent_metrics(row['candidates'],truth,float(confidence))
                assert actual==expected,(file.name,ident,variant,confidence,actual,expected)
                threshold_counts[confidence]+=1
            ids[row.get('model','model'),variant].add(ident);count+=1;local[variant]+=1
            if file.name=='hitl_enum_yolo11s_seed111_predictions.jsonl':primary_groups[ident][variant]=row['metrics']['0.25']
        if file.name.startswith('hitl_'):
            assert count==588*6,(file.name,count)
            assert all(ii==hitl_ids for ii in ids.values())
        file_reports[file.name]={'renderings':count,'variants':dict(local)}
        print('Independently reconstructed',file.name,count,flush=True)
    means=[]
    for ident,rows in primary_groups.items():
        means.append(rows['letterbox512']['correct_numbered_matches']/rows['letterbox512']['reference_instances']-
                     rows['stretch512']['correct_numbered_matches']/rows['stretch512']['reference_instances'])
    expected=json.loads((root/'fresh_analysis.json').read_text())['paired_comparisons']['primary_family']['geometry_effect']['mean']
    assert abs(np.mean(means)-expected)<1e-14
    from .analyze_geometry import bootstrap_difference
    from .analyze_geometry_variants import enriched
    matched={}
    for model in ['enum_yolo11s_seed111','geometry_control_last','geometry_anisotropic_last']:
        matched[model]={(r['id'],r['variant']):enriched(r) for r in map(json.loads,(root/f'hitl_{model}_predictions.jsonl').read_text().splitlines())}
    ids=json.loads((D/'hitl598/prepared/splits.json').read_text())['test'];base=matched['enum_yolo11s_seed111'];control=matched['geometry_control_last'];aug=matched['geometry_anisotropic_last']
    primary={
        'geometry_effect':[base[i,'letterbox512']['numbered_recall']-base[i,'stretch512']['numbered_recall'] for i in ids],
        'source_only_square_repair':[base[i,'source_median512']['numbered_recall']-base[i,'stretch512']['numbered_recall'] for i in ids],
        'augmentation_interaction':[(control[i,'letterbox512']['numbered_recall']-control[i,'stretch512']['numbered_recall'])-
            (aug[i,'letterbox512']['numbered_recall']-aug[i,'stretch512']['numbered_recall']) for i in ids]}
    saved_primary=json.loads((root/'fresh_analysis.json').read_text())['paired_comparisons']['primary_family'];primary_ci={}
    for name,delta in primary.items():
        actual=bootstrap_difference(delta,np.zeros(len(delta)));saved=saved_primary[name]
        assert abs(actual['mean']-saved['mean'])<1e-14 and np.allclose(actual['ci95'],saved['ci95'],atol=1e-14,rtol=0)
        primary_ci[name]=actual
    fdis=[10*q+t for q in range(1,5) for t in range(1,9)]
    train=json.loads((D/'enumeration_prepared/splits.json').read_text())['train']
    frequency=np.mean([[f in {t['fdi'] for t in sources['DENTEX'][i]['truth']} for f in fdis] for i in train],axis=0)
    inventory_inputs={(r['dataset'],r['id']):r for r in map(json.loads,(root/'frozen_inventory_inputs.jsonl').read_text().splitlines())}
    blind_checks=0
    for row in map(json.loads,(root/'blind_control_cases.jsonl').read_text().splitlines()):
        original=inventory_inputs[row['dataset'],row['id']];p=np.array(original['presence_probabilities']);truth=set(original['reference_fdis'])
        eligible=np.flatnonzero(p<=.98);model=sorted(eligible,key=lambda j:(-p[j],j))[:4];prior=sorted(eligible,key=lambda j:(-frequency[j],j))[:4]
        actual={'model':sum(fdis[j] in truth for j in model),'source_prior_given_same_draft':sum(fdis[j] in truth for j in prior),
            'uniform_expectation_given_same_draft':min(4,len(eligible))*sum(fdis[j] in truth for j in eligible)/max(1,len(eligible))}
        assert actual==row['top4'],(row['dataset'],row['id'])
        blind_checks+=1
    ap_report={}
    if args.with_ap:
        from .analyze_geometry_variants import official_metrics
        rank=json.loads((root/'rank_bootstrap_lowfloor.json').read_text());truth=sources['UFBA425']
        for name,stem,is_yolo in [('enum_yolo11s_seed111','sweep_external_enum_yolo11s_seed111_ufba425_lowfloor',True),
            ('enum_yolov8s_seed122','sweep_external_enum_yolov8s_seed122_ufba425_lowfloor',True),
            ('rcnn_stock','rcnn_ufba_lowfloor_predictions',False),('rcnn_long1024','rcnn_longside1024_ufba_lowfloor_predictions',False)]:
            rr=list(map(json.loads,(root/(stem+'.jsonl')).read_text().splitlines()))
            for variant in ['observed','source_aspect']:
                selected=[r for r in rr if (r['aspect']==(None if variant=='observed' else 2.15235562))] if is_yolo else [r for r in rr if r['variant']==('preserve' if variant=='observed' else 'fixed_source_median')]
                pr={r['id']:r['candidates'] for r in selected};gt={i:truth[i]['truth'] for i in pr};actual=official_metrics(pr,gt)
                key=name+'|'+variant;assert abs(actual['AP50']-rank['point_AP50'][key])<1e-12
                ap_report[key]=actual
    output={'status':'passed','independent_matching':'Explicit dummy assignments plus sparse maximum cardinality',
        'files':file_reports,'renderings':sum(r['renderings'] for r in file_reports.values()),'threshold_endpoint_checks':dict(threshold_counts),
        'primary_geometry_recall_difference':float(np.mean(means)),'primary_bootstrap_intervals':primary_ci,
        'independently_reconstructed_blind_ranking_cases':blind_checks,'lower_floor_UFBA_official_AP':ap_report,'seconds':time.time()-start}
    out=args.out or root/'independent_reproduction.json';out.write_text(json.dumps(output,indent=2));print(json.dumps({k:v for k,v in output.items() if k!='files'},indent=2))


if __name__=='__main__':main()
