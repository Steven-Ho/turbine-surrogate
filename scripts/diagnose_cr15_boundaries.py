"""Identify CR15 output cell centers, face centers and edge/corner extensions.

No training or dataset modification. Wall-face classification uses only block
indices and grid flags; target velocities are inspected solely as diagnostics.
Flag 3 is an observed wall candidate, not an imported solver BC specification.
"""
import argparse,csv,json
from datetime import datetime
from pathlib import Path
import numpy as np
from prepare_cr15_map import read_map

ROLES=['cell_center','face_flag3_candidate_wall','other_flagged_face','unknown_face','edge_corner_output']


def classify(shapes,flags,present):
 roles=[]
 for shape,flag,known in zip(shapes,flags,present):
  ni,nj,nk=map(int,shape);n=ni*nj*nk
  if min(ni,nj,nk)<3 or len(flag)!=n or len(known)!=n:raise ValueError('Bad block dimensions/flags')
  ids=np.arange(n);i=ids%ni;j=ids//ni%nj;k=ids//(ni*nj)
  faces=((i==0)|(i==ni-1)).astype(np.int8)+((j==0)|(j==nj-1))+((k==0)|(k==nk-1))
  role=np.full(n,4,dtype=np.uint8);role[faces==0]=0
  role[(faces==1)&known&(flag==3)]=1
  role[(faces==1)&known&(flag!=3)]=2
  role[(faces==1)&~known]=3
  roles.append(role)
 return roles


def count_roles(sample,shapes,flags,present,targets):
 roles=classify(shapes,flags,present);rows=[];block_rows=[]
 for block,(role,target,flag,known) in enumerate(zip(roles,targets,flags,present)):
  if target.shape!=(len(role),5):raise ValueError('Expected five target fields')
  zero=np.all(target[:,:3]==0,axis=1)
  for code,name in enumerate(ROLES):
   mask=role==code;n=int(mask.sum())
   if not n:continue
   values,counts=np.unique(flag[mask&known],return_counts=True)
   block_rows.append(dict(sample=sample,block=block+1,role=name,nodes=n,exact_zero_velocity_nodes=int((mask&zero).sum()),
    flags={str(int(v)):int(c) for v,c in zip(values,counts)}))
 for name in ROLES:
  selected=[r for r in block_rows if r['role']==name]
  rows.append(dict(sample=sample,role=name,nodes=sum(r['nodes'] for r in selected),exact_zero_velocity_nodes=sum(r['exact_zero_velocity_nodes'] for r in selected)))
 return rows,block_rows


def compare_geometry(input_shapes,input_blocks,output_shapes,output_blocks):
 if len(input_shapes)!=len(output_shapes):raise ValueError('Block counts differ')
 result=[]
 for block,(dims,raw,odims,out) in enumerate(zip(input_shapes,input_blocks,output_shapes,output_blocks)):
  if not np.array_equal(np.asarray(dims)+1,odims):raise ValueError('Output dimensions are not input vertex dimensions +1')
  ni,nj,nk=dims;oi,oj,ok=odims;x=raw.reshape(nk,nj,ni,3);y=out.reshape(ok,oj,oi,3)
  center=sum(x[k:k+nk-1,j:j+nj-1,i:i+ni-1] for k in [0,1] for j in [0,1] for i in [0,1])/8
  core_error=float(np.max(np.abs(center-y[1:-1,1:-1,1:-1])))
  faces=[]
  for axis,label in [(2,'i'),(1,'j'),(0,'k')]:
   for side in [0,-1]:
    plane=np.take(x,side,axis=axis)
    expected=(plane[:-1,:-1]+plane[1:,:-1]+plane[:-1,1:]+plane[1:,1:])/4
    actual=np.take(y,side,axis=axis)[1:-1,1:-1]
    faces.append(dict(axis=label,side='min' if side==0 else 'max',max_coordinate_error_m=float(np.max(np.abs(actual-expected)))))
  result.append(dict(block=block+1,input_vertex_shape=dims,output_shape=odims,cell_center_max_coordinate_error_m=core_error,faces=faces))
 return result


def main():
 p=argparse.ArgumentParser(description=__doc__)
 mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--prepared',type=Path);mode.add_argument('--grid',type=Path)
 p.add_argument('--input-grid',type=Path);p.add_argument('--solution',type=Path);p.add_argument('--sample',default='paired_case')
 p.add_argument('--output',type=Path,default=Path('runs')/f'cr15_boundary_check_{datetime.now():%Y%m%d_%H%M%S}')
 args=p.parse_args();rows=[];details=[];geometry=[]
 if args.grid:
  if not args.input_grid or not args.solution:p.error('--grid requires --input-grid and --solution')
  shapes,xyz,raw_flags=read_map(args.grid,True);ss,solution,_=read_map(args.solution,False)
  if shapes!=ss:raise ValueError('Grid/solution dimensions differ')
  flags=[f if f is not None else np.zeros(len(x),dtype=np.int32) for x,f in zip(xyz,raw_flags)]
  present=[np.full(len(x),f is not None,dtype=bool) for x,f in zip(xyz,raw_flags)]
  targets=[a[:,[1,2,3,0,4]] for a in solution]
  a,b=count_roles(args.sample,shapes,flags,present,targets);rows+=a;details+=b
  ins,inblocks,_=read_map(args.input_grid,True);geometry=compare_geometry(ins,inblocks,shapes,xyz)
 else:
  prepared=args.prepared.expanduser().resolve();summary=json.loads((prepared/'summary.json').read_text())
  if summary.get('schema')!='cr15-map-five-fields-v1' or not summary.get('cache_ready'):raise ValueError('Expected ready CR15 prepared cache')
  splits=json.loads((prepared/'splits.json').read_text())
  for split,paths in splits.items():
   for index,relative in enumerate(paths):
    path=prepared/relative
    with np.load(path,allow_pickle=False) as d:
     shapes=d['block_shapes'];offsets=d['block_offsets'];target=d['targets'];flag=d['grid_integer_flags'];known=d['grid_flags_present']
     if not np.array_equal(offsets,np.r_[0,np.cumsum(np.prod(shapes,axis=1))]) or int(offsets[-1])!=len(target):raise ValueError('Invalid block offsets')
     flags=[flag[lo:hi] for lo,hi in zip(offsets[:-1],offsets[1:])]
     present=[known[lo:hi] for lo,hi in zip(offsets[:-1],offsets[1:])]
     targets=[target[lo:hi] for lo,hi in zip(offsets[:-1],offsets[1:])]
     a,b=count_roles(path.stem,shapes,flags,present,targets)
    for r in a+b:r['split']=split
    rows+=a;details+=b
    print(f'{split} {index+1}/{len(paths)} {path.stem}',flush=True)
 totals={role:dict(nodes=sum(r['nodes'] for r in rows if r['role']==role),exact_zero_velocity_nodes=sum(r['exact_zero_velocity_nodes'] for r in rows if r['role']==role)) for role in ROLES}
 args.output.mkdir(parents=True,exist_ok=False)
 with (args.output/'roles.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 report=dict(role_definitions=dict(cell_center='All three output indices strictly interior; cell centering is confirmed only if paired geometry errors are small.',
  face_flag3_candidate_wall='Exactly one block-boundary index and grid flag=3; candidate static no-slip face. No target values used to build this role.',
  other_flagged_face='Exactly one boundary index, known flag other than3; may include inlet/outlet/interfaces/periodic boundaries, not distinguished.',
  unknown_face='Face interior with no integer flag available; never infer wall from zero target velocity.',
  edge_corner_output='Two or three boundary indices; not part of the standard cell-center or face-center sets. Requires solver specification before use/filtering.'),
  totals=totals,cases=rows,blocks=details,geometry_comparison=geometry,
  paired_centers_match=(all(b['cell_center_max_coordinate_error_m']<1e-10 and all(f['max_coordinate_error_m']<1e-10 for f in b['faces']) for b in geometry) if geometry else None),
  limitations=['Native solver boundary specification not available locally; flag3 interpretation is observational and must be checked across dataset.',
   'Coordinate matching verifies cell/face centering, not the semantics of every solver boundary.',
   'No dataset, masks, training inputs, predictions or checkpoints are modified. Prepared mode performs a one-time requested role analysis, not a training-time integrity scan.'])
 (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(totals,indent=2));print('Saved:',args.output)

if __name__=='__main__':main()
