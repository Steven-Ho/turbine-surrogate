"""Bounded rollback, LR monotonicity, DDP consensus and recovery resume."""
import json,os,subprocess,sys,unittest
from pathlib import Path
import torch
import test_cr15_region_training as fixture_tests
from tfai.benchmarks.cr15_stability import GradientGuard,RecoveryBuffer
ROOT=Path(__file__).resolve().parents[1]
class RecoveryUnitTests(unittest.TestCase):
 def test_lagged_snapshots_restore_adam_and_lower_lr(self):
  config=dict(grad_clip=1.,min_lr=1e-6,lr_cooldown=5,recovery_interval=1,recovery_limit=2,grad_recovery=True)
  model=torch.nn.Linear(2,1);opt=torch.optim.Adam(model.parameters(),lr=.01);sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt)
  guard=GradientGuard(config);buf=RecoveryBuffer(config);buf.capture(model,opt,guard,0,force=True)
  for step in [1,2]:
   opt.zero_grad();model(torch.ones(1,2)).sum().backward();opt.step();guard.record(1.,False);buf.capture(model,opt,guard,step)
  anchor=buf.snapshots[0];guard.record(100.,True);buf.capture(model,opt,guard,3)
  self.assertEqual([s['step'] for s in buf.snapshots],[1,2])
  event=buf.recover(model,opt,sch,guard,3);self.assertEqual(event['anchor_step'],1);self.assertEqual(opt.param_groups[0]['lr'],.005)
  for k,v in model.state_dict().items():torch.testing.assert_close(v,anchor['model'][k],rtol=0,atol=0)
  for param in model.parameters():self.assertEqual(opt.state[param]['step'].item(),1)
  self.assertEqual(guard.consecutive,0);self.assertEqual(list(guard.window),[1.]);self.assertEqual(guard.applied,2)
  restored=RecoveryBuffer(config,buf.state_dict());restored.recover(model,opt,sch,guard,4);self.assertEqual(opt.param_groups[0]['lr'],.0025)
  with self.assertRaisesRegex(RuntimeError,'budget exhausted'):restored.recover(model,opt,sch,guard,5)

class RecoveryIntegrationTests(unittest.TestCase):
 setUp=fixture_tests.RegionTrainingTests.setUp
 def run_model(self,output,extra=(),ddp=False,recovery=True):
  driver=self.root/'driver_recovery.py';driver.write_text('''import runpy
import torch.distributed as dist
from tfai.benchmarks.cr15_stability import GradientGuard
original=GradientGuard.assess
def assess(self,*a,**kw):
 result=original(self,*a,**kw)
 if self.attempted in [2,3] and (not dist.is_initialized() or dist.get_rank()==1):result.update(skip=True,reason='test_injected')
 return result
GradientGuard.assess=assess
runpy.run_path('scripts/train_cr15.py',run_name='__main__')
''')
  cmd=[sys.executable]
  if ddp:cmd+=['-m','torch.distributed.run','--standalone','--nproc_per_node=2']
  cmd+=[str(driver),'--prepared',str(self.prepared),'--output',str(output),'--device','cpu','--scale','small','--amp','off',
   '--epochs','3','--batch-cases','2','--chunk','16','--threads','1','--checkpoint-every','1','--point-types','--loss-mode','regional',
   '--adaptive-grad-skip','--max-consecutive-skips','2']
  if recovery:cmd+=['--grad-recovery','--recovery-interval','1']
  result=subprocess.run(cmd+list(extra),cwd=ROOT,env=self.env,text=True,capture_output=True,timeout=180)
  self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
 def load(self,path):return torch.load(path/'GeoTransolver/last.pt',weights_only=False)
 def test_ddp_and_checkpoint_on_both_sides_of_recovery(self):
  full=self.root/'full';self.run_model(full);a=self.load(full)
  self.assertEqual(len(a['recovery_state']['events']),1);self.assertEqual(a['recovery_state']['events'][0]['anchor_step'],1)
  for budget in [3,4]:
   out=self.root/str(budget);self.run_model(out,['--max-updates',str(budget)]);self.run_model(out,['--resume']);b=self.load(out)
   self.assertEqual(a['history'],b['history']);self.assertEqual(a['recovery_state']['events'],b['recovery_state']['events'])
   for k,v in a['state_dict'].items():torch.testing.assert_close(v,b['state_dict'][k],rtol=0,atol=0)
  ddp=self.root/'ddp';self.run_model(ddp,ddp=True);c=self.load(ddp)
  self.assertEqual(c['recovery_state']['events'],a['recovery_state']['events'])
  self.assertEqual(c['stability_state']['skipped_steps'],2)
  for k,v in a['state_dict'].items():torch.testing.assert_close(v,c['state_dict'][k],rtol=.01,atol=2e-4)
 def test_explicit_old_checkpoint_migration(self):
  out=self.root/'migration';self.run_model(out,['--max-updates','3'],recovery=False)
  self.run_model(out,['--resume']);state=self.load(out)
  self.assertEqual(len(state['recovery_state']['events']),1)
  self.assertTrue((out/'GeoTransolver/recovery_migration.json').is_file())

if __name__=='__main__':unittest.main()
