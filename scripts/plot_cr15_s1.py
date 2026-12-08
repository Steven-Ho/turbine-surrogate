"""S1 field plots from cylindrical cuts through original structured volume cells."""
import argparse,csv,json,zipfile
from pathlib import Path
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import vtk
from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
from prepare_cr15_map import read_map

def grids(shapes,vertices,output_shapes,truth,pred):
 result=[];offset=0
 for shape,xyz,outshape in zip(shapes,vertices,output_shapes):
  if not np.array_equal(np.array(shape)+1,outshape):raise ValueError('Unsupported original/output grid relationship')
  ni,nj,nk=map(int,outshape);count=ni*nj*nk
  t=truth[offset:offset+count].reshape(nk,nj,ni,5)[1:-1,1:-1,1:-1,:3].reshape(-1,3)
  p=pred[offset:offset+count].reshape(nk,nj,ni,5)[1:-1,1:-1,1:-1,:3].reshape(-1,3);offset+=count
  grid=vtk.vtkStructuredGrid();grid.SetDimensions(*map(int,shape));points=vtk.vtkPoints();points.SetData(numpy_to_vtk(np.ascontiguousarray(xyz),deep=True));grid.SetPoints(points)
  if grid.GetNumberOfCells()!=len(t):raise ValueError('Cell-field count mismatch')
  for name,values in [('truth',np.linalg.norm(t,axis=1)),('prediction',np.linalg.norm(p,axis=1)),('error',np.linalg.norm(p-t,axis=1))]:
   arr=numpy_to_vtk(np.ascontiguousarray(values),deep=True);arr.SetName(name);grid.GetCellData().AddArray(arr)
  result.append(grid)
 return result

def section(grids,radius):
 polygons=[];values={k:[] for k in ['truth','prediction','error']}
 cylinder=vtk.vtkCylinder();cylinder.SetAxis(1,0,0);cylinder.SetCenter(0,0,0);cylinder.SetRadius(radius)
 for grid in grids:
  cut=vtk.vtkCutter();cut.SetCutFunction(cylinder);cut.SetInputData(grid);cut.SetValue(0,0);cut.Update();poly=cut.GetOutput()
  if not poly.GetNumberOfCells():continue
  xyz=vtk_to_numpy(poly.GetPoints().GetData());flat=np.column_stack([xyz[:,0],np.arctan2(xyz[:,2],xyz[:,1])])
  for i in range(poly.GetNumberOfCells()):
   cell=poly.GetCell(i);idx=[cell.GetPointId(j) for j in range(cell.GetNumberOfPoints())]
   if len(idx)<3:continue
   polygons.append(flat[idx])
   for key in values:values[key].append(poly.GetCellData().GetArray(key).GetTuple1(i))
 return polygons,values


def area_metrics(polygons,values,radius):
 areas=[]
 for polygon in polygons:
  x=polygon[:,0];y=polygon[:,1]*radius
  areas.append(abs(float(np.dot(x,np.roll(y,-1))-np.dot(y,np.roll(x,-1))))/2)
 a=np.array(areas);e=np.array(values['error']);t=np.array(values['truth']);total=a.sum()
 if total<=0:raise ValueError('Zero cut area')
 order=np.argsort(e);cumulative=np.cumsum(a[order])/total
 p95=e[order[min(int(np.searchsorted(cumulative,.95)),len(e)-1)]]
 return dict(area_m2=float(total),area_weighted_vector_rmse=float(np.sqrt(np.dot(a,e*e)/total)),
  area_weighted_velocity_relative_l2=float(np.sqrt(np.dot(a,e*e)/np.dot(a,t*t))) if np.dot(a,t*t)>0 else None,
  area_weighted_p95_error=float(p95),area_fraction_error_gt_50=float(a[e>50].sum()/total),
  area_fraction_error_gt_100=float(a[e>100].sum()/total),area_fraction_error_gt_300=float(a[e>300].sum()/total))

def draw(grids,span,radius,path,title,speed_max=1200.,error_max=300.):
 polygons,values=section(grids,radius)
 if not polygons:raise ValueError('No cells intersect S1 radius')
 fig,axes=plt.subplots(1,3,figsize=(16,5),constrained_layout=True);vmax=speed_max
 for ax,key,label in zip(axes,values,['Truth speed','Predicted speed','Velocity vector error']):
  collection=PolyCollection(polygons,array=np.array(values[key]),cmap='viridis',edgecolors='none',linewidths=0,antialiaseds=False)
  collection.set_clim(0,vmax if key!='error' else error_max);ax.add_collection(collection);ax.autoscale_view();ax.set(title=label,xlabel='x (m)',ylabel='theta=atan2(z,y) (rad)');fig.colorbar(collection,ax=ax,label='m/s',extend='max')
 fig.suptitle(f'{title} | S1 cylindrical cut | span={span:.0%}, r={radius:.6f} m');fig.savefig(path,dpi=180);plt.close(fig)
 return dict(span=span,radius=radius,cut_polygons=len(polygons),max_error=float(max(values['error'])),**area_metrics(polygons,values,radius))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--speed-max',type=float,default=1200.);p.add_argument('--error-max',type=float,default=300.);p.add_argument('--run-root',type=Path,required=True);p.add_argument('--raw-root',type=Path,required=True);p.add_argument('--prepared',type=Path,default=Path('runs/cr15_prepared_v1'));p.add_argument('--output',type=Path);p.add_argument('--spans',nargs='+',type=float,default=[.1,.3,.5,.7,.9]);p.add_argument('--models',nargs='+',choices=['roles','regional','velocity'],default=['roles','regional','velocity']);p.add_argument('--cases',type=int,default=3);args=p.parse_args()
 if min(args.speed_max,args.error_max)<=0 or args.cases<1 or any(not 0<x<1 for x in args.spans):p.error('Invalid cases or spans')
 out=(args.output or Path('runs')/f'cr15_s1_fields_{datetime.now():%Y%m%d_%H%M%S}').resolve();out.mkdir(parents=True,exist_ok=False)
 with (args.raw_root/'dataset_manifest.csv').open(encoding='utf-8-sig') as f:manifest={r['sample']:r for r in csv.DictReader(f)}
 ref=json.loads((args.run_root/'velocity/GeoTransolver/report_velocity.json').read_text());ordered=sorted(ref['test']['samples'],key=lambda r:sum(x*x for x in r['rmse'][:3]));chosen=[ordered[i]['sample'] for i in sorted(set(np.linspace(0,len(ordered)-1,min(args.cases,len(ordered))).astype(int)))];records=[]
 for model in args.models:
  report=json.loads((args.run_root/model/'GeoTransolver/report_velocity.json').read_text())
  if report['cache_identity']!=ref['cache_identity']:raise ValueError('Dataset differs')
  for row in report['test']['samples']:
   if row['sample'] not in chosen:continue
   sample=row['sample'];mesh=args.raw_root/manifest[sample]['mesh_path'].replace('\\','/');shapes,vertices,_=read_map(mesh,True)
   with np.load(args.prepared/'samples'/Path(row['source']).name) as d:truth=d['targets'][np.argsort(d['original_node_ids'])];outshapes=d['block_shapes'];ids=d['original_node_ids']
   with np.load(row['prediction_file']) as d:
    if not np.array_equal(ids,d['original_node_ids']):raise ValueError('Node IDs differ')
    pred=d['prediction'][np.argsort(ids)]
   meshgrids=grids(shapes,vertices,outshapes,truth,pred);rad=np.concatenate([np.linalg.norm(v[:,1:3],axis=1) for v in vertices]);lo=float(rad.min());hi=float(rad.max());folder=out/model/sample;folder.mkdir(parents=True)
   for span in args.spans:
    record=draw(meshgrids,span,lo+span*(hi-lo),folder/f's1_{span:.2f}.png',model+' '+sample,args.speed_max,args.error_max);records.append(dict(model=model,sample=sample,**record));print(records[-1],flush=True)
 with (out/'sections.csv').open('w',newline='') as stream:
  writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
 (out/'sections.json').write_text(json.dumps(records,indent=2));(out/'README.txt').write_text('Actual original structured volume cells cut by a cylinder about X. Span uses global vertex-radius extrema per case, not certified solver span coordinates. vtkCutter approximates cylinder intersections on the mesh. Cell-centered truth/prediction retained as piecewise-constant face colors, no point-cloud interpolation, no cross-block gap filling. Real block-interface differences are preserved. Error is ||predicted velocity - truth velocity||, not speed difference. Three cases are chosen once by low/median/high whole-case velocity RMSE of velocity model, then shared across models.\n')
 with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
  for f in out.rglob('*'):
   if f.is_file():z.write(f,f.relative_to(out.parent))
 print('Download:',out.with_suffix('.zip'))
if __name__=='__main__':main()
