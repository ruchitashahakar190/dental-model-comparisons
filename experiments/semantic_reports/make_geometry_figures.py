"""Publication plots from frozen per-case predictions, without image synthesis."""
import json
from collections import defaultdict
import argparse
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from .geometry_config import D,L
from .grounded_audit import grounded_matching


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-example", action="store_true",
                        help="Also render the local radiograph overlay. The output embeds image data.")
    args = parser.parse_args()
    out = L / 'results' / 'geometry' / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    fresh=json.loads((L/'results/geometry/fresh_analysis.json').read_text());groups=fresh['groups']
    if args.include_example:
        records={(r['id'],r['variant']):r for r in json.loads((D/'geometry_hitl/records.json').read_text())}
        predictions={(r['id'],r['variant']):r for r in map(json.loads,(L/'results/geometry/hitl_enum_yolo11s_seed111_predictions.jsonl').read_text().splitlines())}
        fig,axes=plt.subplots(1,3,figsize=(7.2,2.75))
        for ax,variant,title in zip(axes,['native','stretch512','source_median512'],['Native panorama','Square stretch','Source-aspect restoration']):
            r=records['hitl_1',variant];p=predictions['hitl_1',variant];im=Image.open(r['image']).convert('L')
            candidates=[c for c in p['candidates'] if c['confidence']>=.25]
            matches=grounded_matching(candidates,r['truth']);correct={i for i,j,_ in matches if candidates[i]['fdi']==r['truth'][j]['fdi']}
            ax.imshow(im,cmap='gray',vmin=0,vmax=255)
            native=records['hitl_1','native'];a=np.array(native['truth'][0]['bbox']);b=np.array(r['truth'][0]['bbox'])
            sx=(b[2]-b[0])/(a[2]-a[0]);sy=(b[3]-b[1])/(a[3]-a[1]);px=b[0]-sx*a[0];py=b[1]-sy*a[1]
            cw,ch=native['width']*sx,native['height']*sy
            # Mask source border text for display only; inference pixels are retained.
            for top in [py,py+.955*ch]:ax.add_patch(Rectangle((px,top),cw,.045*ch,facecolor='black',edgecolor='none'))
            for i,c in enumerate(candidates):
                x,y,x2,y2=c['bbox'];ax.add_patch(Rectangle((x,y),x2-x,y2-y,fill=False,
                    edgecolor='#19a7ff' if i in correct else '#ff7f0e',lw=.8,linestyle='-' if i in correct else '--'))
            ax.set_title(title+'\n'+str(len(correct))+'/'+str(len(r['truth']))+' jointly correct',fontsize=9);ax.axis('off')
        fig.tight_layout(pad=.5);fig.savefig(out/'qualitative.pdf',bbox_inches='tight');plt.close(fig)
    variants=['native','letterbox512','stretch512','restored512','source_median512','degradation_control']
    labels=['Native','Preserve','Stretch','Oracle\nrestore','Source\nrestore','Extra\nresample']
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.9),sharey=True)
    panels=[[('enum_yolo11s_seed111','YOLO11','#0072B2','o'),('enum_yolov8s_seed122','YOLOv8','#D55E00','s'),
             ('geometry_control_last','Fine-tune control','#777777','^'),('geometry_anisotropic_last','Anisotropic training','#009E73','D')],
            [('enum_fasterrcnn_seed144','Faster R-CNN stock','#0072B2','o'),('enum_fasterrcnn_longside1024','Faster R-CNN long1024','#D55E00','s')]]
    for ax,models in zip(axes,panels):
        for model,label,color,marker in models:
            values=[groups['|'.join([model,'fresh','HITL588',v,'all'])]['metrics']['numbered_recall'] for v in variants]
            ax.plot(range(6),values,marker=marker,label=label,color=color,linewidth=1.3,markersize=3.5)
        ax.set_xticks(range(6),labels,fontsize=7);ax.set_ylim(0,.85);ax.grid(axis='y',alpha=.2)
        ax.legend(fontsize=6.8,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2 if len(models)>2 else 1,frameon=False);ax.set_xlabel('Rendering condition')
    axes[0].set_ylabel('Mean per-case numbered recall');fig.tight_layout(pad=.7)
    fig.savefig(out/'fresh_renderings.pdf',bbox_inches='tight');plt.close(fig)
    factorial=json.loads((L/'results/geometry/factorial_analysis.json').read_text())['groups']
    def metric(model,variant,endpoint):return factorial['|'.join(['hitl',model,variant])]['metrics'][endpoint]
    models=['enum_yolo11s_seed111','enum_yolov8s_seed122','rcnn_stock','rcnn_long1024','rcnn_long1600']
    labels=['YOLO11','YOLOv8','R-CNN\nstock','R-CNN\nlong1024','R-CNN\nlong1600'];x=np.arange(len(models))
    fig,axes=plt.subplots(1,2,figsize=(7.2,3.1),sharey=True)
    for variant,label,color,marker in [('preserve_1024','Preserve, 1024','#0072B2','o'),('stretch_1024','Stretch, 1024','#D55E00','s'),
        ('preserve_512','Preserve, 512','#56B4E9','^'),('stretch_512','Stretch, 512','#E69F00','v')]:
        j=['preserve_1024','stretch_1024','preserve_512','stretch_512'].index(variant)
        axes[0].bar(x+(j-1.5)*.19,[metric(m,variant,'numbered_recall') for m in models],width=.18,label=label,color=color,edgecolor='white',lw=.3)
    for j,(variant,label,color) in enumerate([('preserve_1024','Preserve','#0072B2'),('stretch_1024','Stretch','#D55E00')]):
        for k,endpoint in enumerate(['spatial_recall','numbered_recall']):
            axes[1].bar(x+(2*j+k-1.5)*.19,[metric(m,variant,endpoint) for m in models],width=.18,
                label=label+(' localization' if k==0 else ' numbered'),color=color,alpha=.45 if k==0 else 1.,edgecolor='white',lw=.3,hatch='//' if k==0 else None)
    for ax in axes:
        ax.set_xticks(x,labels,fontsize=7);ax.set_ylim(0,1);ax.grid(axis='y',alpha=.2)
        ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=6.6,frameon=False)
    axes[0].set_title('Geometry and raster information',fontsize=9,pad=35);axes[1].set_title('High information: localization vs identity',fontsize=9,pad=35)
    axes[0].set_ylabel('Mean per-case reference-instance recall');fig.tight_layout(pad=.7)
    fig.savefig(out/'factorial.pdf',bbox_inches='tight');plt.close(fig)
    # The full predeclared grid is retained, rather than only its best point.
    fig,axes=plt.subplots(2,2,figsize=(7.2,4.4),sharex=True,sharey=True)
    by=defaultdict(list)
    for name in ['enum_yolo11s_seed111','enum_yolov8s_seed122']:
        for r in map(json.loads,(L/'results/geometry'/f'sweep_external_{name}.jsonl').read_text().splitlines()):
            if r['aspect'] is not None:by[r['dataset'],name,r['aspect']].append(r['metrics']['0.25']['correct_numbered_matches']/max(1,r['metrics']['0.25']['reference_instances']))
    for ax,dataset in zip(axes.ravel(),['DENTEX','AKUDENTAL','UFBA425','OPG250']):
        for name,label,color in [('enum_yolo11s_seed111','YOLO11','#0072B2'),('enum_yolov8s_seed122','YOLOv8','#D55E00')]:
            aspects=sorted({k[2] for k in by if k[0]==dataset and k[1]==name})
            ax.plot(aspects,[np.mean(by[dataset,name,a]) for a in aspects],color=color,marker='o',markersize=2.5,label=label)
        ax.axvline(2.15235562,color='gray',ls=':',lw=.8);ax.set_title(dataset);ax.set_ylim(0,1);ax.grid(alpha=.2)
    axes[0,0].legend(frameon=False,fontsize=8);fig.supxlabel('Forced content aspect ratio');fig.supylabel('Mean per-case numbered recall')
    fig.tight_layout();fig.savefig(out/'aspect_grid.pdf',bbox_inches='tight');plt.close(fig)
    print('Wrote figures to',out,flush=True)


if __name__=='__main__':main()
