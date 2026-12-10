"""CPU interior error concentration and geometric diagnostic slices (no anatomical labels)."""
import argparse,csv,json,zipfile
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cr15_point_roles import partition_ids

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-root',type=Path,required=True);p.add_argument('--prepared',type=Path,default=Path('runs/cr15_prepared_v1'));p.add_argument('--output',type=Path);p.add_argument('--profiles',nargs='+',default=['roles','regional','velocity']);args=p.parse_args()
 out=(args.output or Path('runs')/f'cr15_interior_{datetime.now():%Y%m%d_%H%M%S}').resolve()
 if out.exists():p.error('Output exists')
 out.mkdir(parents=True);cases=[];bins=[]
 for model in args.profiles:
  folder=args.run_root/model/'GeoTransolver';report=json.loads((folder/'report_velocity.json').read_text());local=[]
  for row in report['test']['samples']:
   with np.load(args.prepared/'samples'/Path(row['source']).name) as d:
    xyz=d['coordinates'].astype(float);truth=d['targets'][:,:3].astype(float);ids=d['original_node_ids'];roles=partition_ids(d['block_shapes'],d['block_offsets'],d['grid_integer_flags'],d['grid_flags_present'],ids)
   with np.load(row['prediction_file']) as d:
    if not np.array_equal(ids,d['original_node_ids']):raise ValueError('Point-ID mismatch')
    pred=d['prediction'][:,:3].astype(float)
   mask=roles==0;coords=xyz[mask];y=truth[mask];yh=pred[mask];err=((yh-y)**2).sum(1);energy=(y*y).sum(1)
   summary=dict(model=model,sample=row['sample'],nodes=int(mask.sum()),sse=float(err.sum()),truth_energy=float(energy.sum()),rms=float(np.sqrt(err.mean())),relative_l2=float(np.sqrt(err.sum()/energy.sum())))
   local.append(summary);cases.append(summary)
   x=coords[:,0];radius=np.linalg.norm(coords[:,1:3],axis=1)
   normalized=lambda a:(a-a.min())/max(float(np.ptp(a)),1e-12)
   axial=normalized(x);radial=normalized(radius)
   wall=xyz[roles==1]
   distance=cKDTree(wall).query(coords,workers=4)[0] if len(wall) else np.full(len(coords),np.nan)
   diagnostics={'axial':np.minimum((axial*10).astype(int),9),'radial':np.minimum((radial*10).astype(int),9)}
   if len(wall):diagnostics['wall_sample_distance_quartile']=np.searchsorted(np.quantile(distance,[.25,.5,.75]),distance,side='right')
   for kind,labels in diagnostics.items():
    for label in np.unique(labels):
     m=labels==label;s=float(err[m].sum());e=float(energy[m].sum())
     bins.append(dict(model=model,sample=row['sample'],axis=kind,bin=int(label),nodes=int(m.sum()),sse=s,truth_energy=e,rms=float(np.sqrt(s/m.sum())),relative_l2=float(np.sqrt(s/e)) if e else None))
   # Full-point axial/radial diagnostic error map; quadrature is equal per stored point.
   ix=diagnostics['axial'];ir=diagnostics['radial'];sums=np.zeros((10,10));counts=np.zeros((10,10));np.add.at(sums,(ir,ix),err);np.add.at(counts,(ir,ix),1)
   caseout=out/model/row['sample'];caseout.mkdir(parents=True)
   fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
   image=axes[0].imshow(np.sqrt(np.divide(sums,counts,out=np.full_like(sums,np.nan),where=counts>0)),origin='lower',extent=(0,1,0,1),aspect='auto');fig.colorbar(image,ax=axes[0],label='Velocity error RMS (m/s)');axes[0].set(xlabel='Normalized axial x',ylabel='Normalized radius',title='Interior equal-point bin error')
   order=np.argsort(err)[::-1];axes[1].plot(np.arange(1,len(err)+1)/len(err),np.cumsum(err[order])/err.sum());axes[1].set(xlabel='Fraction of highest-error interior points',ylabel='Cumulative velocity SSE share');axes[1].grid(alpha=.2)
   fig.savefig(caseout/'error_map.png',dpi=150);plt.close(fig)
   # At 3 radial locations show truth speed, predicted speed, vector error on stored points.
   for level in [.1,.5,.9]:
    chosen=np.flatnonzero(np.abs(radial-level)<=.015);chosen=chosen[::max(1,len(chosen)//40000)]
    if not len(chosen):continue
    theta=np.arctan2(coords[chosen,2],coords[chosen,1]);fig,axes=plt.subplots(1,3,figsize=(13,3.5),constrained_layout=True)
    for ax,val,title in zip(axes,[np.linalg.norm(y[chosen],axis=1),np.linalg.norm(yh[chosen],axis=1),np.sqrt(err[chosen])],['Truth speed','Predicted speed','Vector error magnitude']):
     image=ax.scatter(x[chosen],theta,c=val,s=1);fig.colorbar(image,ax=ax,label='m/s');ax.set(xlabel='x (m)',ylabel='atan2(z,y)',title=title)
    fig.savefig(caseout/f'radial_slice_{level:.1f}.png',dpi=150);plt.close(fig)
   print(model,row['sample'],summary['relative_l2'],flush=True)
  total=sum(c['sse'] for c in local)
  for c in local:c['model_interior_sse_share']=c['sse']/total
 for name,rows in [('case_metrics',cases),('geometric_bins',bins)]:
  with (out/(name+'.csv')).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (out/'README.txt').write_text('Interior only. Geometric axial/radial bins are proxies, not certified passage/wake/endwall labels. Wall distance is nearest candidate-wall sample distance, not exact wall distance. All metrics use all stored interior points; scatter slices are display samples. No topology-based wake attribution. See case_metrics.csv for concentration and geometric_bins.csv for spatial budgets.\n')
 with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
  for f in out.rglob('*'):
   if f.is_file():z.write(f,f.relative_to(out.parent))
 print('Download:',out.with_suffix('.zip'))
if __name__=='__main__':main()
