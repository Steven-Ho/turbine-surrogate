"""Independent exclusive role/region/velocity controls clear stale settings."""
import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class RegionSubmissionTests(unittest.TestCase):
 def test_three_profiles(self):
  with tempfile.TemporaryDirectory() as d:
   tmp=Path(d);prepared=tmp/'prepared';prepared.mkdir();(prepared/'summary.json').write_text(json.dumps(dict(schema='cr15-map-five-fields-v1',cache_ready=True,state='complete')))
   trace=tmp/'trace';stub=tmp/'sbatch';stub.write_text('#!'+sys.executable+'\nimport os,json,sys\nwith open(os.environ["TRACE"],"a") as f:f.write(json.dumps(dict(env=dict(os.environ),args=sys.argv[1:]))+"\\n")\nprint(12345)\n');stub.chmod(0o755)
   env=dict(os.environ,TRACE=str(trace),PATH=d+':'+os.environ['PATH'],CR15_MAX_UPDATES='1',CR15_RESUME='1',CUDA_VISIBLE_DEVICES='99')
   result=subprocess.run([sys.executable,'scripts/submit_cr15_geo_regions.py','--prepared',str(prepared),'--output',str(tmp/'runs')],cwd=ROOT,env=env,text=True,capture_output=True)
   self.assertEqual(result.returncode,0,result.stderr);jobs=[json.loads(line) for line in trace.read_text().splitlines()];self.assertEqual(len(jobs),3)
   for job,loss,weights in zip(jobs,['node','regional','regional'],['1 1 1 1 1','1 1 1 1 1','2 2 2 1 1']):
    e=job['env'];self.assertEqual(e['CR15_POINT_TYPES'],'1');self.assertEqual(e['CR15_LOSS_MODE'],loss);self.assertEqual(e['CR15_FIELD_WEIGHTS'],weights)
    self.assertEqual(e['CR15_EPOCHS'],'800');self.assertEqual(e['CR15_BATCH_CASES'],'16');self.assertEqual(e['CR15_LEARNING_RATE'],'0.001');self.assertEqual(e['CR15_RESUME'],'0')
    self.assertNotIn('CR15_MAX_UPDATES',e);self.assertNotIn('CUDA_VISIBLE_DEVICES',e)
    for arg in ['--exclusive','--nodes=2','--gres=gpu:8']:self.assertIn(arg,job['args'])
    self.assertFalse(any(a.startswith('--dependency') for a in job['args']))
if __name__=='__main__':unittest.main()
