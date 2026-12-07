"""Read-only check prepared labels/order and output centering against original MAP."""
import argparse,csv,json
from pathlib import Path
from datetime import datetime
import numpy as np
from prepare_cr15_map import read_map

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepared',type=Path,default=Path('runs/cr15_prepared_v1'));p.add_argument('--raw-root',type=Path,required=True);p.add_argument('--samples',nargs='+');p.add_argument('--output',type=Path);args=p.parse_args()
 out=args.output or Path('runs')/f'cr15_raw_alignment_{datetime.now():%Y%m%d_%H%M%S}';out.mkdir(parents=True,exist_ok=False)
 with (args.raw_root/'dataset_manifest.csv').open(encoding='utf-8-sig') as f:manifest={r['sample']:r for r in csv.DictReader(f)}
 contract=json.loads((args.prepared/'contract.json').read_text());rows=[]
 for file in sorted((args.prepared/'samples').glob('*.npz')):
  sample=file.stem
  if args.samples and sample not in args.samples:continue
  meta=json.loads((args.prepared/'metadata'/(sample+'.json')).read_text());entry=manifest[sample]
  solution=args.raw_root/entry['solution_path'].replace('\\','/');grid=solution.parent/'ofmeshplt.xyz'
  if not grid.exists():grid=Path(meta['source_grid'])
  gs,coords,_=read_map(grid,True);fs,fields,_=read_map(solution,False)
  if gs!=fs:raise ValueError('Grid/solution shapes differ: '+sample)
  with np.load(file) as d:
   ids=d['original_node_ids'];xyz=d['coordinates'];target=d['targets'];shapes=d['block_shapes']
  if not np.array_equal(shapes,gs):raise ValueError('Prepared block shapes differ')
  raw_xyz=np.concatenate(coords)*contract['coordinate_multiplier'];raw_y=np.concatenate(fields)[:,contract['target_raw_indices']]
  coord_error=float(np.max(np.abs(xyz-raw_xyz[ids].astype('float32'))));field_error=np.max(np.abs(target-raw_y[ids].astype('float32')),axis=0)
  row=dict(sample=sample,coordinate_cache_max_abs_diff=coord_error,**{f+'_cache_max_abs_diff':float(v) for f,v in zip(['u','v','w','p','T'],field_error)},centroid_max_abs_diff_m=None,centroid_state='unavailable')
  mesh=args.raw_root/entry['mesh_path'].replace('\\','/')
  if mesh.exists():
   ms,vertices,_=read_map(mesh,True);diff=[]
   if len(ms)==len(gs) and all(np.array_equal(np.asarray(a)+1,b) for a,b in zip(ms,gs)):
    for shape,v,oshape,c in zip(ms,vertices,gs,coords):
     ni,nj,nk=shape;g=v.reshape(nk,nj,ni,3);centers=sum(g[k:k+nk-1,j:j+nj-1,i:i+ni-1] for k in [0,1] for j in [0,1] for i in [0,1])/8
     oi,oj,ok=oshape;output=c.reshape(ok,oj,oi,3)[1:-1,1:-1,1:-1];diff.append(float(np.max(np.abs(centers-output))))
    row.update(centroid_max_abs_diff_m=max(diff),centroid_state='compared')
   else:row['centroid_state']='shape_relation_not_supported'
  rows.append(row);print(row,flush=True)
 with (out/'alignment.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (out/'README.txt').write_text('Cache comparison uses raw MAP decoded through the existing reader, so checks cache conversion/order but not an independent binary reader. Centroid comparison independently checks original vertex-grid geometry against output cell centers. Declared field identities rely on the contract; native solver BC/cut connectivity is not inferred. No data modified.\n')
 print(out)
if __name__=='__main__':main()
