"""Actual Adam delta bounds, outlier history, shared DDP skip and exact resume."""
import json,math,os,subprocess,sys,tempfile,unittest
from pathlib import Path
import torch
from tfai.benchmarks.cr15_stability import GradientGuard,LayerClippedAdam
import test_cr15_region_training as region_tests
ROOT=Path(__file__).resolve().parents[1]

class StabilityUnitTests(unittest.TestCase):
 def test_guard_robust_threshold_skip_and_resume(self):
  config=dict(adaptive_grad_skip=True,grad_clip=1.,grad_warmup=3,grad_window=4)
  a=GradientGuard(config)
  for v in [2.,2.1,1.9]:
   self.assertFalse(a.assess(v)['skip']);a.record(v,False)
  self.assertTrue(a.assess(100.)['skip']);a.record(100.,True)
  self.assertEqual(list(a.window),[2.,2.1,1.9]);self.assertTrue(a.assess(float('nan'))['skip'])
  b=GradientGuard(config);b.load_state_dict(a.state_dict());self.assertEqual(a.state_dict(),b.state_dict())
  self.assertEqual(a.assess(12.),b.assess(12.));b.record(2.,False);self.assertEqual(b.summary()['applied_steps'],4)
 def test_logging_only_never_rejects_finite_outliers(self):
  a=GradientGuard(dict(grad_clip=1.,grad_warmup=1));a.record(1.,False)
  self.assertFalse(a.assess(1000.)['skip'])
 def test_consecutive_skip_limit(self):
  a=GradientGuard(dict(grad_clip=1.,max_consecutive_skips=2));a.record(20.,True)
  with self.assertRaisesRegex(RuntimeError,'Consecutive'):a.record(20.,True)
 def test_actual_module_updates_and_adam_moments(self):
  torch.manual_seed(7);model=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Linear(4,1))
  other=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Linear(4,1));other.load_state_dict(model.state_dict())
  optimizer=LayerClippedAdam(model.named_parameters(),ratio=.001,lr=.1);plain=torch.optim.Adam(other.parameters(),lr=.1)
  before={name:p.detach().clone() for name,p in model.named_parameters()}
  for a,b in zip(model.parameters(),other.parameters()):a.grad=torch.ones_like(a);b.grad=torch.ones_like(b)
  optimizer.step();plain.step();self.assertGreater(optimizer.last_update_stats['clipped_layers'],0)
  for layer in ['0','1']:
   names=[n for n in before if n.startswith(layer+'.')]
   old=torch.cat([before[n].flatten() for n in names]);delta=torch.cat([(dict(model.named_parameters())[n]-before[n]).flatten() for n in names])
   self.assertLessEqual(float(delta.norm()/old.norm()),.001001)
  for a,b in zip(model.parameters(),other.parameters()):
   for key in ['exp_avg','exp_avg_sq','step']:torch.testing.assert_close(optimizer.state[a][key],plain.state[b][key],rtol=0,atol=0)
  fresh=LayerClippedAdam(model.named_parameters(),ratio=.001,lr=.1);fresh.load_state_dict(optimizer.state_dict())
  for a in model.parameters():torch.testing.assert_close(fresh.state[a]['exp_avg'],optimizer.state[a]['exp_avg'])

class StabilityIntegrationTests(unittest.TestCase):
 setUp=region_tests.RegionTrainingTests.setUp
 def run_model(self,output,extra=(),ddp=False):
  driver=self.root/'driver.py'
  driver.write_text('''import runpy
import torch.distributed as dist
from tfai.benchmarks.cr15_stability import GradientGuard
original=GradientGuard.assess
def assess(self,*args,**kwargs):
 result=original(self,*args,**kwargs)
 if self.attempted==0 and (not dist.is_initialized() or dist.get_rank()==1):
  result.update(skip=True,reason='test_injected')
 return result
GradientGuard.assess=assess
runpy.run_path('scripts/train_cr15.py',run_name='__main__')
''')
  cmd=[sys.executable]
  if ddp:cmd+=['-m','torch.distributed.run','--standalone','--nproc_per_node=2']
  cmd+=[str(driver),'--prepared',str(self.prepared),'--output',str(output),'--device','cpu','--scale','small','--amp','off',
   '--epochs','2','--batch-cases','2','--chunk','16','--threads','1','--checkpoint-every','1','--point-types','--loss-mode','regional',
   '--field-weights','2','2','2','1','1','--adaptive-grad-skip','--update-clip','.01','--beta2','.95',*extra]
  result=subprocess.run(cmd,cwd=ROOT,env=self.env,text=True,capture_output=True,timeout=180)
  self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
 def test_skip_ddp_and_exact_resume(self):
  full=self.root/'full';resume=self.root/'resume';ddp=self.root/'ddp'
  self.run_model(full);self.run_model(resume,['--max-updates','1'])
  skipped=torch.load(resume/'GeoTransolver/last.pt',weights_only=False)
  self.assertEqual(skipped['optimizer_state_dict']['state'],{})
  self.assertEqual(skipped['stability_state']['skipped_steps'],1)
  self.run_model(resume,['--resume']);self.run_model(ddp,ddp=True)
  a=torch.load(full/'GeoTransolver/last.pt',weights_only=False);b=torch.load(resume/'GeoTransolver/last.pt',weights_only=False)
  self.assertEqual(a['history'],b['history']);self.assertEqual(a['stability_state'],b['stability_state'])
  for key,value in a['state_dict'].items():torch.testing.assert_close(value,b['state_dict'][key],rtol=0,atol=0)
  c=torch.load(ddp/'GeoTransolver/last.pt',weights_only=False)
  for state in [a,c]:
   self.assertEqual(state['stability_state']['attempted_steps'],4);self.assertEqual(state['stability_state']['skipped_steps'],1)
   self.assertEqual(state['stability_state']['applied_steps'],3)
  for key,value in a['state_dict'].items():torch.testing.assert_close(value,c['state_dict'][key],rtol=.01,atol=2e-4)
  report=json.loads((ddp/'GeoTransolver/report.json').read_text());self.assertEqual(report['optimizer_steps'],3)

if __name__=='__main__':unittest.main()
