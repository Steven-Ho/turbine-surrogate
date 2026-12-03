"""Resume failed/interrupted adaptive controls with explicit bounded recovery."""
import argparse,json,os,subprocess
from datetime import datetime
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-root',type=Path,required=True)
 p.add_argument('--profiles',nargs='+',choices=['grad_skip','combined'],default=['grad_skip']);p.add_argument('--dry-run',action='store_true')
 args=p.parse_args();root=args.run_root.expanduser().resolve()
 original={r['profile']:r for r in json.loads((root/'submissions.json').read_text())};rows=[]
 for profile in args.profiles:
  if profile not in original:p.error('Profile not found: '+profile)
  previous=original[profile];settings=previous['settings'].copy();folder=Path(settings['CR15_RUN_ROOT'])/'GeoTransolver'
  state=json.loads((folder/'status.json').read_text())
  if state.get('state') not in ['failed','interrupted']:p.error(profile+' must be failed/interrupted; refuse overlapping or completed training')
  if not (folder/'last.pt').is_file():p.error('Missing last.pt for '+profile)
  if settings.get('CR15_ADAPTIVE_GRAD_SKIP')!='1':p.error('Only adaptive-skip controls can enable recovery')
  settings.update(CR15_GRAD_RECOVERY='1',CR15_RESUME='1',CR15_EPOCH_BUDGET='0');settings.pop('CR15_MAX_UPDATES',None)
  env={k:v for k,v in os.environ.items() if not k.startswith('CR15_') and k!='CUDA_VISIBLE_DEVICES'};env.update(settings)
  prefix='cr15_geo_recovery_'+profile;cmd=[]
  for item in previous['command']:
   if item.startswith('--job-name='):item='--job-name='+prefix
   if item.startswith('--output='):item='--output=logs/'+prefix+'_%j.out'
   if item.startswith('--error='):item='--error=logs/'+prefix+'_%j.err'
   cmd.append(item)
  row=dict(profile=profile,settings=settings,command=cmd)
  if not args.dry_run:
   result=subprocess.run(cmd,env=env,text=True,capture_output=True,check=True);row['job_id']=result.stdout.strip().split(';')[0]
   if not row['job_id'].isdigit():raise ValueError('Unexpected sbatch response: '+result.stdout)
  rows.append(row);print(json.dumps(row),flush=True)
  if not args.dry_run:
   (root/f'recovery_resubmissions_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
