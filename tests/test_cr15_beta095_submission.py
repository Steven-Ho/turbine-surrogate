"""Four fresh matched beta2=.95 jobs and strict completed-run comparison."""
import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class Beta095Tests(unittest.TestCase):
 def test_four_profiles_clear_stale_settings(self):
  with tempfile.TemporaryDirectory() as d:
   tmp=Path(d);prepared=tmp/'prepared';prepared.mkdir();(prepared/'summary.json').write_text(json.dumps(dict(schema='cr15-map-five-fields-v1',cache_ready=True,state='complete')))
   trace=tmp/'trace';stub=tmp/'sbatch';stub.write_text('#!'+sys.executable+'\nimport os,json,sys\nwith open(os.environ["TRACE"],"a") as f:f.write(json.dumps(dict(env=dict(os.environ),args=sys.argv[1:]))+"\\n")\nprint(12345)\n');stub.chmod(0o755)
   env=dict(os.environ,TRACE=str(trace),PATH=d+':'+os.environ['PATH'],CR15_MAX_UPDATES='1',CR15_RESUME='1',CUDA_VISIBLE_DEVICES='99',CR15_GRAD_RECOVERY='1',CR15_BETA2='.999',CR15_UPDATE_CLIP='.01')
   result=subprocess.run([sys.executable,'scripts/submit_cr15_geo_beta095_compare800.py','--prepared',str(prepared),'--output',str(tmp/'runs')],cwd=ROOT,env=env,text=True,capture_output=True)
   self.assertEqual(result.returncode,0,result.stderr);jobs=[json.loads(line) for line in trace.read_text().splitlines()];self.assertEqual(len(jobs),4)
   roots=[]
   for job,points,loss,weights in zip(jobs,['0','1','1','1'],['node','node','regional','regional'],['1 1 1 1 1']*3+['2 2 2 1 1']):
    e=job['env'];self.assertEqual(e['CR15_POINT_TYPES'],points);self.assertEqual(e['CR15_LOSS_MODE'],loss);self.assertEqual(e['CR15_FIELD_WEIGHTS'],weights)
    for key,value in dict(CR15_EPOCHS='800',CR15_PATIENCE='801',CR15_BATCH_CASES='16',CR15_LEARNING_RATE='0.001',CR15_BETA2='.95',CR15_RESUME='0',CR15_EPOCH_BUDGET='0',CR15_GRAD_RECOVERY='0',CR15_ADAPTIVE_GRAD_SKIP='0',CR15_UPDATE_CLIP='0').items():self.assertEqual(e[key],value)
    self.assertNotIn('CR15_MAX_UPDATES',e);self.assertNotIn('CUDA_VISIBLE_DEVICES',e)
    for arg in ['--exclusive','--nodes=2','--gres=gpu:8']:self.assertIn(arg,job['args'])
    self.assertFalse(any(a.startswith('--dependency') for a in job['args']));roots.append(e['CR15_RUN_ROOT'])
   self.assertEqual(len(set(roots)),4)
 def test_comparison_checks_contract(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d)
   config=dict(seed=42,scale='base',amp='bf16',batch_cases=16,learning_rate=.001,lr_patience=20,lr_factor=.5,lr_threshold=.001,lr_cooldown=5,min_lr=1e-6,patience=801,grad_clip=1,beta1=.9,beta2=.95,epochs=800)
   for profile in ['baseline','roles','regional','velocity']:
    c=dict(config)
    if profile!='baseline':c.update(point_types=True,loss_mode='regional' if profile in ['regional','velocity'] else 'node',field_weights=[2,2,2,1,1] if profile=='velocity' else [1]*5,region_weights=[1,.1,.1,.1,.01])
    folder=root/profile/'GeoTransolver';folder.mkdir(parents=True)
    report=dict(state='complete',completed_epochs=800,best_epoch=799,cache_identity='same',config=c,training_seconds=3600,
      stability=dict(attempted_steps=10400,applied_steps=10400,skipped_steps=0,gradient_clipped_steps=10,update_clipped_layers=0),test=dict(normalized_mse=.03,rmse=[1,2,3,4,5]))
    (folder/'report.json').write_text(json.dumps(report));(folder/'history.json').write_text(json.dumps([dict(epoch=799,val_loss=.04)]))
   cmd=[sys.executable,'scripts/compare_cr15_geo_beta095.py','--run-root',str(root)]
   r=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True);self.assertEqual(r.returncode,0,r.stderr)
   self.assertEqual(len(json.loads((root/'comparison/summary.json').read_text())['rows']),4)
   file=root/'velocity/GeoTransolver/report.json';bad=json.loads(file.read_text());bad['config']['field_weights']=[1]*5;file.write_text(json.dumps(bad))
   self.assertNotEqual(subprocess.run(cmd,cwd=ROOT,capture_output=True).returncode,0)
if __name__=='__main__':unittest.main()
