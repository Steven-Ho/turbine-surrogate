"""Five independent, full-length, matched controls and post-run summary."""
import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class SubmissionTests(unittest.TestCase):
 def test_profiles_clear_stale_settings(self):
  with tempfile.TemporaryDirectory() as d:
   tmp=Path(d);prepared=tmp/'prepared';prepared.mkdir();(prepared/'summary.json').write_text(json.dumps(dict(schema='cr15-map-five-fields-v1',cache_ready=True,state='complete')))
   trace=tmp/'trace';stub=tmp/'sbatch';stub.write_text('#!'+sys.executable+'\nimport os,json\nwith open(os.environ["TRACE"],"a") as f:f.write(json.dumps(dict(os.environ))+"\\n")\nprint(1234)\n');stub.chmod(0o755)
   env=dict(os.environ,PATH=d+':'+os.environ['PATH'],TRACE=str(trace),CR15_MAX_UPDATES='1',CR15_RESUME='1',CR15_BETA2='.1')
   result=subprocess.run([sys.executable,'scripts/submit_cr15_geo_stability.py','--prepared',str(prepared),'--output',str(tmp/'runs')],cwd=ROOT,env=env,text=True,capture_output=True)
   self.assertEqual(result.returncode,0,result.stderr);jobs=[json.loads(s) for s in trace.read_text().splitlines()];self.assertEqual(len(jobs),5)
   for e,skip,clip,beta in zip(jobs,['0','1','0','0','1'],['0','0','.01','0','.01'],['.999','.999','.999','.95','.95']):
    self.assertEqual(e['CR15_GRAD_RECOVERY'],skip)
    self.assertEqual(e['CR15_ADAPTIVE_GRAD_SKIP'],skip);self.assertEqual(e['CR15_UPDATE_CLIP'],clip);self.assertEqual(e['CR15_BETA2'],beta)
    self.assertEqual(e['CR15_EPOCHS'],'400');self.assertEqual(e['CR15_PATIENCE'],'401');self.assertEqual(e['CR15_LOSS_MODE'],'regional');self.assertEqual(e['CR15_FIELD_WEIGHTS'],'2 2 2 1 1')
    self.assertNotIn('CR15_MAX_UPDATES',e);self.assertEqual(e['CR15_EPOCH_BUDGET'],'0')
 def test_summary_and_incomplete_refusal(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);config=dict(seed=42,scale='base',amp='bf16',batch_cases=16,learning_rate=.001,lr_patience=20,lr_factor=.5,lr_threshold=.001,lr_cooldown=5,min_lr=1e-6,patience=401,point_types=True,loss_mode='regional',field_weights=[2,2,2,1,1],region_weights=[1,.1,.1,.1,.01],grad_clip=1,beta1=.9,epochs=400)
   for profile in ['baseline','grad_skip','update_clip','beta095','combined']:
    folder=root/profile/'GeoTransolver';folder.mkdir(parents=True)
    report=dict(state='complete',completed_epochs=400,best_epoch=300,cache_identity='same',config=config,training_seconds=3600,
     stability=dict(attempted_steps=5200,applied_steps=5200,skipped_steps=0,gradient_clipped_steps=10,update_clipped_layers=20),test=dict(normalized_mse=.03,rmse=[1,2,3,4,5]))
    (folder/'report.json').write_text(json.dumps(report));(folder/'history.json').write_text(json.dumps([dict(epoch=300,val_loss=.04)]))
   cmd=[sys.executable,'scripts/compare_cr15_geo_stability.py','--run-root',str(root)]
   result=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True);self.assertEqual(result.returncode,0,result.stderr)
   rows=json.loads((root/'comparison/summary.json').read_text())['rows'];self.assertEqual(len(rows),5);self.assertEqual(rows[0]['test_mse_change_percent'],0.)
   (root/'baseline/GeoTransolver/report.json').unlink();self.assertNotEqual(subprocess.run(cmd,cwd=ROOT,capture_output=True).returncode,0)
if __name__=='__main__':unittest.main()
