"""CPU partition error budgets for three CR15 models and both checkpoint selections."""
import argparse,csv,json,subprocess,sys,zipfile
from datetime import datetime
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-root',type=Path);p.add_argument('--output',type=Path)
 p.add_argument('--selections',nargs='+',choices=['velocity','mse'],default=['velocity','mse'])
 p.add_argument('--prepared',type=Path,default=Path('runs/cr15_prepared_v1'));args=p.parse_args()
 if args.run_root is None:
  roots=[r for r in Path('runs').glob('cr15_geo_beta095_1600_*') if all((r/n/'GeoTransolver/report_velocity.json').is_file() for n in ['roles','regional','velocity'])]
  if len(roots)!=1:p.error('Specify --run-root; expected one completed 1600-epoch parent directory')
  args.run_root=roots[0]
 root=args.run_root.resolve();output=(args.output or Path('runs')/f'cr15_partition_compare1600_{datetime.now():%Y%m%d_%H%M%S}').resolve()
 if output.exists() or output.with_suffix('.zip').exists():p.error('Output exists')
 plans=[];identity=None
 for model in ['roles','regional','velocity']:
  for selection in args.selections:
   folder=root/model/'GeoTransolver';report='report_velocity.json' if selection=='velocity' else 'report.json'
   data=json.loads((folder/report).read_text())
   if data.get('state')!='complete' or data.get('completed_epochs')!=1600:p.error('Expected completed 1600-epoch report: '+str(folder/report))
   if identity is not None and identity!=data['cache_identity']:p.error('Different dataset identities')
   identity=data['cache_identity'];plans.append((model,selection,folder,report,data['best_epoch']))
 output.mkdir(parents=True);rows=[]
 for model,selection,folder,report,epoch in plans:
  dest=output/model/selection
  subprocess.run([sys.executable,'scripts/analyze_cr15_partitions.py','--run-root',str(folder),'--report-name',report,'--prepared',str(args.prepared.resolve()),'--output',str(dest)],check=True)
  result=json.loads((dest/'summary.json').read_text())
  for split,item in result['results'].items():
   for region,g in item['groups'].items():
    row=dict(model=model,selection=selection,best_epoch=epoch,split=split,region=region,nodes=g['nodes'],node_fraction=g['node_fraction'],velocity_sse_fraction=g['velocity_sse_fraction'],velocity_vector_relative_l2=g['velocity_vector_relative_l2'],velocity_error_rms=g['velocity_error_rms'])
    for i,f in enumerate(['u','v','w','p','T']):
     row[f+'_rmse']=g['rmse'][i];row[f+'_relative_l2']=g['relative_l2'][i]
     row[f+'_vrmse']=(max(0,1-g['r2'][i]))**.5 if g['r2'][i] is not None else None
    rows.append(row)
 with (output/'comparison.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (output/'comparison.json').write_text(json.dumps(dict(cache_identity=identity,rows=rows),indent=2)+'\n')
 (output/'README.txt').write_text('Inspect comparison.csv plus model/selection/index.html and error_budget.png. Metrics are fractions, multiply by 100 for percent. Zero-reference wall relative L2 is undefined; use velocity_error_rms and velocity_sse_fraction. No new training or prediction.\n')
 archive=output.with_suffix('.zip')
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for f in output.rglob('*'):
   if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(output.parent))
 print('Download: '+str(archive),flush=True)
if __name__=='__main__':main()
