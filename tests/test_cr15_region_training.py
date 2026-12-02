"""Target-independent role inputs, analytic regional loss, DDP and exact resume."""
import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from test_cr15_models import fixture as structured_fixture
ROOT=Path(__file__).resolve().parents[1]


def fixture(root):
 from scripts.cr15_point_roles import partition_ids
 prepared=structured_fixture(root);splits=json.loads((prepared/'splits.json').read_text());training=[]
 for split,paths in splits.items():
  for path in paths:
   file=prepared/path
   with np.load(file) as d:sample={key:d[key] for key in d.files}
   n=len(sample['coordinates']);ni,nj,nk=sample['block_shapes'][0];ids=np.arange(n);k=ids//(ni*nj)
   flags=np.where((k==0)|(k==nk-1),3,0).astype('int32');present=np.ones(n,dtype=bool)
   sample.update(grid_integer_flags=flags,grid_flags_present=present)
   roles=partition_ids(sample['block_shapes'],sample['block_offsets'],flags,present,sample['original_node_ids'])
   sample['targets'][roles==1,:3]=0
   np.savez(file,**sample)
   if split=='train':training.append(sample['targets'])
 stats=json.loads((prepared/'train_statistics.json').read_text());values=np.concatenate(training).astype(float)
 stats.update(mean=values.mean(0).tolist(),std=values.std(0).tolist());(prepared/'train_statistics.json').write_text(json.dumps(stats))
 return prepared


class RegionTrainingTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
  self.prepared=fixture(self.root)
  self.env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(ROOT),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
   MPLCONFIGDIR=str(self.root/'mpl'),CR15_POINT_ROLE_CACHE_DIR=str(self.root/'roles'),TURBINE_GEO_QUERY_BACKEND='kdtree',
   TURBINE_GEO_CACHE_DIR=str(self.root/'neighbors'))
 def run_model(self,output,extra=(),ddp=False):
  cmd=[sys.executable]
  if ddp:cmd+=['-m','torch.distributed.run','--standalone','--nproc_per_node=2']
  cmd+=['scripts/train_cr15.py','--prepared',str(self.prepared),'--output',str(output),'--device','cpu','--scale','small','--amp','off',
   '--epochs','2','--batch-cases','2','--chunk','16','--threads','1','--checkpoint-every','1',
   '--point-types','--loss-mode','regional','--field-weights','2','2','2','1','1',*extra]
  result=subprocess.run(cmd,cwd=ROOT,env=self.env,text=True,capture_output=True,timeout=180)
  self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
 def test_features_geometry_only_and_legacy_normalization_state(self):
  from tfai.benchmarks.cr15 import load_prepared,CR15Normalizer,CR15Store
  from scripts.cr15_point_roles import partition_ids
  prepared=load_prepared(self.prepared);sample=CR15Store(prepared['paths']['train'])[0]
  original=os.environ.get('CR15_POINT_ROLE_CACHE_DIR');os.environ['CR15_POINT_ROLE_CACHE_DIR']=str(self.root/'roles')
  try:
   norm=CR15Normalizer(prepared,True);x=norm.input(sample,'cpu').x
   changed=dict(sample,targets=np.ones_like(sample['targets'])*999.)
   torch.testing.assert_close(x,norm.input(changed,'cpu').x,rtol=0,atol=0)
   self.assertEqual(x.shape[1],14);torch.testing.assert_close(x[:,3:8].sum(1),torch.ones(len(x)))
   self.assertTrue(norm.state()['point_types']);self.assertNotIn('_prepared',norm.state())
   old=CR15Normalizer(prepared);self.assertEqual(old.input(sample,'cpu').x.shape[1],9);self.assertNotIn('point_types',old.state())
  finally:
   if original is None:os.environ.pop('CR15_POINT_ROLE_CACHE_DIR',None)
   else:os.environ['CR15_POINT_ROLE_CACHE_DIR']=original
 def test_exact_objective_and_gradient(self):
  from tfai.benchmarks.cr15_objective import RegionObjective,region_sse
  torch.manual_seed(7);prediction=torch.randn(9,5,dtype=torch.float64,requires_grad=True);target=torch.randn(9,5,dtype=torch.float64)
  roles=torch.tensor([0,0,0,1,1,2,4,4,4]);counts=torch.bincount(roles,minlength=5)
  config=dict(loss_mode='regional',region_weights=[1,.1,.1,.1,.01],field_weights=[2,2,2,1,1]);obj=RegionObjective(config)
  loss=obj.value(region_sse(prediction,target,roles),counts)
  region_weights=np.array(config['region_weights'])*(counts.numpy()>0);region_weights/=region_weights.sum();field_weights=torch.tensor(config['field_weights'],dtype=torch.float64)/8
  expected=sum(float(region_weights[i])*(((prediction[roles==i]-target[roles==i])**2).mean(0)*field_weights).sum() for i in [0,1,2,4])
  torch.testing.assert_close(loss,expected,rtol=1e-12,atol=1e-12)
  gradient=torch.autograd.grad(loss,prediction,retain_graph=True)[0];expected_gradient=torch.autograd.grad(expected,prediction)[0]
  torch.testing.assert_close(gradient,expected_gradient,rtol=1e-12,atol=1e-12)
  node=RegionObjective(dict(loss_mode='node'));torch.testing.assert_close(node.value(region_sse(prediction,target,roles),counts),((prediction-target)**2).mean(),rtol=1e-12,atol=1e-12)
 def test_full_flow_and_mid_epoch_exact_resume(self):
  full=self.root/'full';resume=self.root/'resume';self.run_model(full)
  self.run_model(resume,['--max-updates','1']);self.run_model(resume,['--resume'])
  a=torch.load(full/'GeoTransolver/last.pt',weights_only=False);b=torch.load(resume/'GeoTransolver/last.pt',weights_only=False)
  self.assertEqual(a['history'],b['history'])
  for key,value in a['state_dict'].items():torch.testing.assert_close(value,b['state_dict'][key],rtol=0,atol=0)
  report=json.loads((resume/'GeoTransolver/report.json').read_text());self.assertEqual(report['fields'],['VelocityX','VelocityY','VelocityZ','Pressure','Temperature'])
  self.assertIn('training_objective',report['test']);self.assertIn('train_objective',a['history'][0])
  self.assertEqual(a['normalization']['point_types'],True)
 def test_ddp_matches_accumulation_and_tail(self):
  single=self.root/'single';ddp=self.root/'ddp';self.run_model(single);self.run_model(ddp,ddp=True)
  a=torch.load(single/'GeoTransolver/last.pt',weights_only=False);b=torch.load(ddp/'GeoTransolver/last.pt',weights_only=False)
  self.assertEqual(a['global_step'],4);self.assertEqual(b['global_step'],4)
  for key,state in a['optimizer_state_dict']['state'].items():
   torch.testing.assert_close(state['exp_avg'],b['optimizer_state_dict']['state'][key]['exp_avg'],rtol=4e-3,atol=3e-6)
  for x,y in zip(a['history'],b['history']):self.assertAlmostEqual(x['train_objective']['objective_loss'],y['train_objective']['objective_loss'],places=4)

if __name__=='__main__':unittest.main()
