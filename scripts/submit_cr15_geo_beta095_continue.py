"""Fork three completed 800-epoch CR15 runs and resume to 1600, no Torch on login."""
import argparse,json,os,shutil,subprocess
from datetime import datetime
from pathlib import Path
PROFILES=['roles','regional','velocity']

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-root',type=Path);p.add_argument('--output',type=Path)
 p.add_argument('--profiles',nargs='+',choices=PROFILES,default=PROFILES);p.add_argument('--dry-run',action='store_true')
 args=p.parse_args()
 if len(set(args.profiles))!=len(args.profiles):p.error('Duplicate profiles')
 if args.run_root is None:
  candidates=[f for f in Path('runs').glob('cr15_geo_beta095_800_*') if (f/'submissions.json').is_file() and all((f/x/'GeoTransolver/report.json').is_file() for x in args.profiles)]
  if len(candidates)!=1:p.error('Specify --run-root: need exactly one completed 800-epoch experiment')
  args.run_root=candidates[0]
 source=args.run_root.expanduser().resolve();original={r['profile']:r for r in json.loads((source/'submissions.json').read_text())}
 root=(args.output or Path('runs')/f'cr15_geo_beta095_1600_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}').resolve()
 if root.exists():p.error('Output already exists')
 plans=[]
 for profile in args.profiles:
  old=original[profile];folder=Path(old['settings']['CR15_RUN_ROOT'])/'GeoTransolver'
  report=json.loads((folder/'report.json').read_text());state=json.loads((folder/'status.json').read_text())
  if state.get('state')!='complete' or report.get('completed_epochs')!=800:p.error(profile+' must have completed 800 epochs')
  if report['config']['beta2']!=.95:p.error('Unexpected beta2 in '+profile)
  for name in ['last.pt','best.pt']:
   if not (folder/name).is_file():p.error('Missing '+str(folder/name))
  dest=root/profile/'GeoTransolver';settings=old['settings'].copy()
  settings.update(CR15_RUN_ROOT=str(dest.parent),CR15_EPOCHS='1600',CR15_PATIENCE='1601',CR15_RESUME='1',CR15_EPOCH_BUDGET='0',CR15_TRACK_VELOCITY='1')
  settings.pop('CR15_MAX_UPDATES',None);prefix='cr15_geo_beta095_1600_'+profile;cmd=[]
  for item in old['command']:
   if item.startswith('--job-name='):item='--job-name='+prefix
   if item.startswith('--output='):item='--output=logs/'+prefix+'_%j.out'
   if item.startswith('--error='):item='--error=logs/'+prefix+'_%j.err'
   cmd.append(item)
  plans.append(dict(profile=profile,source=str(folder),settings=settings,command=cmd))
 if not args.dry_run:root.mkdir(parents=True);Path('logs').mkdir(exist_ok=True)
 rows=[]
 for plan in plans:
  if not args.dry_run:
   folder=Path(plan['source']);dest=Path(plan['settings']['CR15_RUN_ROOT'])/'GeoTransolver';dest.mkdir(parents=True)
   for name in ['last.pt','best.pt','history.json','configuration.json']:
    if (folder/name).is_file():shutil.copy2(folder/name,dest/name)
   shutil.copy2(folder/'report.json',dest/'report_800.json')
   env={k:v for k,v in os.environ.items() if not k.startswith('CR15_') and k!='CUDA_VISIBLE_DEVICES'};env.update(plan['settings'])
   result=subprocess.run(plan['command'],env=env,text=True,capture_output=True,check=True);plan['job_id']=result.stdout.strip().split(';')[0]
   if not plan['job_id'].isdigit():raise ValueError('Unexpected sbatch response: '+result.stdout)
  rows.append(plan);print(json.dumps(plan),flush=True)
  if not args.dry_run:(root/'submissions.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
