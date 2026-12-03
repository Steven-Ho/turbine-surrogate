"""Five fresh 400-epoch CR15 velocity stability controls; no Torch on login node."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess

PROFILES={
 'baseline':dict(skip='0',clip='0',beta2='.999'),
 'grad_skip':dict(skip='1',clip='0',beta2='.999'),
 'update_clip':dict(skip='0',clip='.01',beta2='.999'),
 'beta095':dict(skip='0',clip='0',beta2='.95'),
 'combined':dict(skip='1',clip='.01',beta2='.95'),
}


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--profiles',nargs='+',choices=list(PROFILES),default=list(PROFILES))
 p.add_argument('--prepared',type=Path,default=Path(os.environ.get('CR15_PREPARED','runs/cr15_prepared_v1')))
 p.add_argument('--output',type=Path);p.add_argument('--epoch-budget',type=int,default=0)
 p.add_argument('--partition');p.add_argument('--account');p.add_argument('--time-limit',default='08:00:00');p.add_argument('--dry-run',action='store_true')
 args=p.parse_args()
 if args.epoch_budget<0 or len(set(args.profiles))!=len(args.profiles):p.error('Invalid budget or duplicate profiles')
 prepared=args.prepared.expanduser().resolve();root=(args.output or Path('runs')/f'cr15_geo_stability_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}').resolve()
 if root.exists():p.error('Output directory already exists; choose an independent experiment')
 if not args.dry_run:
  summary=json.loads((prepared/'summary.json').read_text())
  if summary.get('schema')!='cr15-map-five-fields-v1' or not summary.get('cache_ready') or summary.get('state')!='complete':p.error('Prepared CR15 cache must be complete')
  root.mkdir(parents=True);Path('logs').mkdir(exist_ok=True)
 rows=[]
 for profile in args.profiles:
  env=os.environ.copy()
  for key in list(env):
   if key.startswith('CR15_') or key=='CUDA_VISIBLE_DEVICES':env.pop(key)
  settings=dict(CR15_MODEL='GeoTransolver',CR15_PREPARED=str(prepared),CR15_RUN_ROOT=str(root/profile),
    CR15_SCALE='base',CR15_AMP='bf16',CR15_BATCH_CASES='16',CR15_GPUS_PER_NODE='8',CR15_EPOCHS='400',CR15_PATIENCE='401',
    CR15_EPOCH_BUDGET=str(args.epoch_budget),CR15_RESUME='0',CR15_CAPACITY_CHECK='0',CR15_LARGEST_FIRST='0',
    CR15_LEARNING_RATE='0.001',CR15_LR_PATIENCE='20',CR15_LR_THRESHOLD='0.001',CR15_LR_COOLDOWN='5',
    CR15_POINT_TYPES='1',CR15_LOSS_MODE='regional',CR15_REGION_WEIGHTS='1 0.1 0.1 0.1 0.01',
    CR15_FIELD_WEIGHTS='2 2 2 1 1',CR15_STABILITY_LOGGING='1',
    CR15_GRAD_RECOVERY=PROFILES[profile]['skip'],CR15_ADAPTIVE_GRAD_SKIP=PROFILES[profile]['skip'],CR15_UPDATE_CLIP=PROFILES[profile]['clip'],CR15_BETA2=PROFILES[profile]['beta2'],CR15_POINT_ROLE_CACHE_DIR=str(Path('runs/cr15_point_role_cache_v1').resolve()))
  env.update(settings);prefix='cr15_geo_stability_'+profile
  cmd=['sbatch','--parsable','--exclusive','--nodes=2','--ntasks-per-node=1','--gres=gpu:8','--cpus-per-task=32','--mem=64G',
    '--time='+args.time_limit,'--export=ALL','--job-name='+prefix,'--output=logs/'+prefix+'_%j.out','--error=logs/'+prefix+'_%j.err']
  if args.partition:cmd+=['--partition='+args.partition]
  if args.account:cmd+=['--account='+args.account]
  cmd+=['scripts/slurm_cr15_train.sh'];row=dict(profile=profile,settings=settings,command=cmd)
  if not args.dry_run:
   result=subprocess.run(cmd,env=env,text=True,capture_output=True,check=True);row['job_id']=result.stdout.strip().split(';')[0]
   if not row['job_id'].isdigit():raise ValueError('Unexpected sbatch response: '+result.stdout)
  rows.append(row)
  if not args.dry_run:(root/'submissions.json').write_text(json.dumps(rows,indent=2)+'\n')
  print(json.dumps(row),flush=True)

if __name__=='__main__':main()
