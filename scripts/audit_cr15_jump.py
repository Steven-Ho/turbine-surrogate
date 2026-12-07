"""Read-only structured-edge and cross-block candidate audit near an axial window."""
import argparse,csv,json,zipfile
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cr15_point_roles import partition_ids

def write(path,rows):
 if rows:
  with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def inspect(data,pred,xmin,xmax,folder):
 ids=data['original_node_ids'];n=len(ids);shapes=data['block_shapes'];offsets=data['block_offsets']
 roles=partition_ids(shapes,offsets,data['grid_integer_flags'],data['grid_flags_present'],ids)
 inverse=np.argsort(ids);xyz=data['coordinates'][inverse].astype(float);truth=data['targets'][inverse].astype(float);roles=roles[inverse]
 pred=pred[inverse].astype(float) if pred is not None else None
 boundary=[];edges=[];profiles=[];pairs=[];sample=folder.name
 for block,(shape,lo,hi) in enumerate(zip(shapes,offsets[:-1],offsets[1:])):
  ni,nj,nk=map(int,shape);grid=np.arange(lo,hi).reshape(nk,nj,ni)
  local=np.indices((nk,nj,ni));face=np.any((local==0)|(local==np.array([nk-1,nj-1,ni-1])[:,None,None,None]),axis=0).ravel()
  boundary.append(np.arange(lo,hi)[face & (xyz[lo:hi,0]>=xmin)&(xyz[lo:hi,0]<=xmax)])
  for axis in range(3):
   left=[slice(None)]*3;right=left.copy();left[axis]=slice(None,-1);right[axis]=slice(1,None)
   a=grid[tuple(left)].ravel();b=grid[tuple(right)].ravel();mid=(xyz[a,0]+xyz[b,0])/2;mask=(mid>=xmin)&(mid<=xmax)
   a=a[mask];b=b[mask]
   if not len(a):continue
   dv=np.linalg.norm(truth[b,:3]-truth[a,:3],axis=1);ds=np.linalg.norm(xyz[b]-xyz[a],axis=1)
   top=int(np.argmax(dv));ia=int(a[top]);ib=int(b[top]);pa=np.unravel_index(ia-lo,(nk,nj,ni));line=[int(v) for v in pa];line[axis]=slice(None);lineids=grid[tuple(line)]
   row=dict(sample=sample,block=block,logical_axis='kji'[axis],edges=len(a),speed_vector_jump_p50=float(np.median(dv)),jump_p95=float(np.quantile(dv,.95)),jump_max=float(dv[top]),max_a=ia,max_b=ib,role_a=int(roles[ia]),role_b=int(roles[ib]),max_x=float((xyz[ia,0]+xyz[ib,0])/2),edge_length=float(ds[top]),pressure_jump=float(truth[ib,3]-truth[ia,3]),temperature_jump=float(truth[ib,4]-truth[ia,4]),prediction_jump=float(np.linalg.norm(pred[ib,:3]-pred[ia,:3])) if pred is not None else None)
   edges.append(row)
   arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz[lineids],axis=0),axis=1))]
   for index,node in enumerate(lineids):
    p=dict(sample=sample,block=block,axis='kji'[axis],line_index=index,original_node_id=int(node),role=int(roles[node]),x_block_fraction=float((xyz[node,0]-xyz[lo:hi,0].min())/max(np.ptp(xyz[lo:hi,0]),1e-12)),arc_m=float(arc[index]),x=float(xyz[node,0]),y=float(xyz[node,1]),z=float(xyz[node,2]))
    for c,name in enumerate(['u','v','w','p','T']):p['truth_'+name]=float(truth[node,c]);p['pred_'+name]=float(pred[node,c]) if pred is not None else None
    profiles.append(p)
   if pred is None:continue
   fig,ax=plt.subplots(1,2,figsize=(10,3.5),constrained_layout=True)
   for c,name in enumerate(['u','v','w']):
    ax[0].plot(arc,truth[lineids,c],label='truth '+name)
    if pred is not None:ax[0].plot(arc,pred[lineids,c],ls='--',label='pred '+name)
   ax[0].set(xlabel='Grid-line arclength (m)',ylabel='Velocity (m/s)');ax[0].legend(fontsize=7)
   image=ax[1].scatter(xyz[lineids,0],np.arctan2(xyz[lineids,2],xyz[lineids,1]),c=np.linalg.norm(truth[lineids,:3],axis=1),s=8);fig.colorbar(image,ax=ax[1],label='Truth speed (m/s)');ax[1].set(xlabel='x (m)',ylabel='atan2(z,y)')
   fig.savefig(folder/f'block_{block}_axis_{axis}.png',dpi=130);plt.close(fig)
 for i,A in enumerate(boundary):
  if not len(A):continue
  for j in range(i+1,len(boundary)):
   B=boundary[j]
   if not len(B):continue
   distances,nearest=cKDTree(xyz[B]).query(xyz[A]);_,back=cKDTree(xyz[A]).query(xyz[B]);mutual=back[nearest]==np.arange(len(A))
   for tol in [1e-7,1e-6,1e-5]:
    selected=np.flatnonzero(mutual&(distances<=tol));a=A[selected];b=B[nearest[selected]]
    jump=np.linalg.norm(truth[a,:3]-truth[b,:3],axis=1)
    pairs.append(dict(sample=sample,block_a=i,block_b=j,tolerance_m=tol,candidate_pairs=len(a),jump_median=float(np.median(jump)) if len(a) else None,jump_max=float(jump.max()) if len(a) else None))
   selected=np.flatnonzero(mutual&(distances<=1e-5));selected=sorted(selected,key=lambda t:np.linalg.norm(truth[A[t],:3]-truth[B[nearest[t]],:3]),reverse=True)[:100]
   detail=[]
   for t in selected:
    a=int(A[t]);b=int(B[nearest[t]]);r=dict(id_a=a,id_b=b,distance_m=float(distances[t]),role_a=int(roles[a]),role_b=int(roles[b]))
    for c,name in enumerate(['u','v','w','p','T']):r['a_'+name]=float(truth[a,c]);r['b_'+name]=float(truth[b,c])
    detail.append(r)
   write(folder/f'candidate_pairs_{i}_{j}.csv',detail)
 write(folder/'profiles.csv',profiles)
 return edges,pairs

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepared',type=Path,default=Path('runs/cr15_prepared_v1'));p.add_argument('--run-root',type=Path,required=True);p.add_argument('--xmin',type=float,default=.445);p.add_argument('--xmax',type=float,default=.460);p.add_argument('--output',type=Path);p.add_argument('--splits',nargs='+',default=['train','valid','test','baseline'],choices=['train','valid','test','baseline']);args=p.parse_args()
 if args.xmin>=args.xmax:p.error('Invalid x window')
 out=(args.output or Path('runs')/f'cr15_jump_audit_{datetime.now():%Y%m%d_%H%M%S}').resolve()
 if out.exists():p.error('Output exists')
 out.mkdir(parents=True);report=json.loads((args.run_root/'velocity/GeoTransolver/report_velocity.json').read_text());predictions={Path(row['source']).name:row['prediction_file'] for split in ['validation','test','baseline'] for row in report[split]['samples']}
 splits=json.loads((args.prepared/'splits.json').read_text());all_edges=[];all_pairs=[]
 for split in args.splits:
  for name in splits[split]:
   source=args.prepared/name;folder=out/split/source.stem;folder.mkdir(parents=True)
   with np.load(source) as f:data={k:f[k] for k in f.files}
   pred=None
   if source.name in predictions:
    with np.load(predictions[source.name]) as f:
     if not np.array_equal(data['original_node_ids'],f['original_node_ids']):raise ValueError('Prediction IDs differ')
     pred=f['prediction']
   edges,pairs=inspect(data,pred,args.xmin,args.xmax,folder);all_edges.extend(dict(split=split,**r) for r in edges);all_pairs.extend(dict(split=split,**r) for r in pairs)
   print(split,source.stem,'edges',len(edges),flush=True)
 write(out/'structured_jumps.csv',all_edges);write(out/'cross_block_candidates.csv',all_pairs)
 (out/'README.txt').write_text('READ-ONLY. Profiles follow actual structured grid lines, no inter-block connections. IDs are original zero-based IDs. Cross-block pairs are reciprocal geometric nearest candidates, NOT verified connectivity; thin walls/periodic boundaries may explain jumps. No labels altered. Max jumps can include boundary/interior transitions. All samples are compared by block/axis/max-jump x; anatomical blade-relative alignment requires verified blade surface identity and is not claimed. Training cases have truth only.\n')
 with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
  for f in out.rglob('*'):
   if f.is_file():z.write(f,f.relative_to(out.parent))
 print('Download:',out.with_suffix('.zip'))
if __name__=='__main__':main()
