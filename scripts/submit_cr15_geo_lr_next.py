"""Submit independent LR=2e-4 continuation and LR=3e-4 fresh CR15 experiments.

Standard library only on login node. Copy the completed experiment's small
checkpoint/metadata set into a new output, preserving its original results.
"""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

EXPECTED=dict(scale='base',amp='bf16',epochs=400,batch_cases=16,largest_first=False,offload=False,
 chunk=32768,seed=42,threads=4,learning_rate=.0002,beta1=.9,beta2=.999,
 lr_patience=20,lr_factor=.5,lr_threshold=.001,lr_cooldown=5,min_lr=1e-6,
 patience=60,grad_clip=1.,checkpoint_every=10,log_every=1)
FILES=('last.pt','best.pt','configuration.json','history.json','status.json')


def check_source(path):
 root=Path(path).expanduser().resolve()
 if root.name=='GeoTransolver':root=root.parent
 folder=root/'GeoTransolver'
 for name in FILES:
  if not (folder/name).is_file():raise ValueError(f'{folder}: missing {name}')
 status=json.loads((folder/'status.json').read_text());config=json.loads((folder/'configuration.json').read_text())
 for key,value in dict(dataset='CR15',state='complete',completed_epochs=400,world_size=16,global_batch_cases=16,position=0).items():
  if status.get(key)!=value:raise ValueError(f'{folder}: expected {key}={value}, got {status.get(key)}')
 if config.get('world_size')!=16:raise ValueError('Saved configuration world_size must be 16')
 if config.get('config')!=EXPECTED:raise ValueError('Source must match the completed LR=2e-4 base/BF16 400-epoch experiment')
 history=json.loads((folder/'history.json').read_text())
 if len(history)!=400 or [r['epoch'] for r in history]!=list(range(1,401)):raise ValueError('Expected complete epochs 1 through 400')
 if not config.get('cache_identity') or not config.get('normalization'):raise ValueError('Missing prepared-cache/normalization metadata')
 return root,config


def clone_source(source,destination):
 src=source/'GeoTransolver';dst=destination/'GeoTransolver';dst.mkdir(parents=True,exist_ok=False)
 # Do not copy predictions, run.lock, stop files or the now-stale final report.
 with (src/'run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  check_source(source)
  hashes={}
  for name in FILES:
   shutil.copy2(src/name,dst/name)
   hashes[name]=hashlib.sha256((dst/name).read_bytes()).hexdigest()
  status=json.loads((dst/'status.json').read_text());status.update(state='queued_resume',target_epochs=800)
  (dst/'status.json').write_text(json.dumps(status,indent=2)+'\n')
 (dst/'resume_origin.json').write_text(json.dumps(dict(source=str(source),from_epoch=400,target_epochs=800,
  copied_sha256=hashes,restores='last.pt model, optimizer, scheduler, history and all rank RNG states; best.pt retains validation selection'),indent=2)+'\n')


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--lr2-root',type=Path,help='Completed 400-epoch LR=2e-4 run root or its GeoTransolver subdirectory')
 p.add_argument('--output',type=Path,help='New parent directory for the two independent experiments')
 p.add_argument('--only',choices=['both','lr2','lr3'],default='both')
 p.add_argument('--prepared',type=Path);p.add_argument('--partition');p.add_argument('--account')
 p.add_argument('--time-limit',default='04:00:00');p.add_argument('--dry-run',action='store_true')
 args=p.parse_args()
 source=configuration=None
 if args.only in ['both','lr2']:
  if args.lr2_root:source,configuration=check_source(args.lr2_root)
  else:
   matches=[]
   for path in sorted(Path('runs').glob('cr15_geo_base_lr2_2nodes_400_*')):
    try:matches.append(check_source(path))
    except (ValueError,OSError,KeyError):pass
   if len(matches)!=1:p.error('Need exactly one complete LR2 experiment; specify --lr2-root runs/<original LR2 directory>')
   source,configuration=matches[0]
 elif args.lr2_root:source,configuration=check_source(args.lr2_root)
 prepared=(args.prepared or Path(configuration['prepared_root'] if configuration else os.environ.get('CR15_PREPARED','runs/cr15_prepared_v1'))).expanduser().resolve()
 if not args.dry_run:
  summary=json.loads((prepared/'summary.json').read_text())
  if summary.get('state')!='complete' or not summary.get('cache_ready'):p.error('Prepared CR15 data must be complete and cache_ready')
 root=(args.output or Path('runs')/f'cr15_geo_lr_next_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}').resolve()
 if root.exists():p.error('Output already exists; choose a new independent directory')
 if not args.dry_run:root.mkdir(parents=True);Path('logs').mkdir(exist_ok=True)
 plans=[]
 for phase in (['lr2','lr3'] if args.only=='both' else [args.only]):
  resume=phase=='lr2';epochs=800 if resume else 400;lr=.0002 if resume else .0003
  run=root/('lr2_800' if resume else 'lr3_400')
  if not args.dry_run:
   if resume:clone_source(source,run)
   else:run.mkdir()
  env=os.environ.copy()
  for key in list(env):
   if key.startswith('CR15_') or key=='CUDA_VISIBLE_DEVICES':env.pop(key)
  env.update(CR15_MODEL='GeoTransolver',CR15_RUN_ROOT=str(run),CR15_PREPARED=str(prepared),
   CR15_SCALE='base',CR15_AMP='bf16',CR15_BATCH_CASES='16',CR15_GPUS_PER_NODE='8',
   CR15_EPOCHS=str(epochs),CR15_EPOCH_BUDGET='0',CR15_RESUME='1' if resume else '0',
   CR15_CAPACITY_CHECK='0',CR15_LARGEST_FIRST='0',CR15_LEARNING_RATE=str(lr),
   CR15_LR_PATIENCE='20',CR15_LR_THRESHOLD='0.001',CR15_LR_COOLDOWN='5')
  prefix='cr15_geo_'+('lr2_800' if resume else 'lr3_400')
  command=['sbatch','--parsable','--exclusive','--nodes=2','--ntasks-per-node=1','--gres=gpu:8',
   '--cpus-per-task=32','--mem=64G','--time='+args.time_limit,'--export=ALL',
   '--job-name='+prefix,'--output=logs/'+prefix+'_%j.out','--error=logs/'+prefix+'_%j.err']
  if args.partition:command+=['--partition='+args.partition]
  if args.account:command+=['--account='+args.account]
  command+=['scripts/slurm_cr15_train.sh']
  row=dict(phase=phase,source=str(source) if resume else None,run_root=str(run),target_total_epochs=epochs,
   initial_lr=lr,resume=resume,command=command,settings={k:v for k,v in env.items() if k.startswith('CR15_')})
  if not args.dry_run:
   result=subprocess.run(command,env=env,text=True,capture_output=True,check=True)
   row['job_id']=result.stdout.strip().split(';')[0]
   if not row['job_id'].isdigit():raise ValueError('Unexpected sbatch response: '+result.stdout)
  plans.append(row)
  if not args.dry_run:(root/'submissions.json').write_text(json.dumps(plans,indent=2)+'\n')
  print(json.dumps(row),flush=True)

if __name__=='__main__':main()
