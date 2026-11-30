"""CPU/std-library checks of paired CR15 LR continuation and fresh submission."""
import importlib.util,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

class LRNextTests(unittest.TestCase):
 def fixture(self,tmp):
  spec=importlib.util.spec_from_file_location('lr_next',ROOT/'scripts/submit_cr15_geo_lr_next.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
  source=tmp/'source';folder=source/'GeoTransolver';folder.mkdir(parents=True)
  for name in ['last.pt','best.pt']:(folder/name).write_bytes(('checkpoint '+name).encode())
  prepared=tmp/'prepared';prepared.mkdir();(prepared/'summary.json').write_text(json.dumps(dict(state='complete',cache_ready=True)))
  config=dict(config=m.EXPECTED,prepared_root=str(prepared),world_size=16,cache_identity='cache',normalization=dict(mean=[1]*5))
  (folder/'configuration.json').write_text(json.dumps(config))
  status=dict(state='complete',dataset='CR15',completed_epochs=400,world_size=16,global_batch_cases=16,position=0)
  (folder/'status.json').write_text(json.dumps(status));(folder/'history.json').write_text(json.dumps([dict(epoch=i) for i in range(1,401)]))
  (folder/'report.json').write_text('original report');(folder/'STOP').touch();(folder/'predictions').mkdir()
  log=tmp/'trace';stub=tmp/'sbatch';stub.write_text('#!'+sys.executable+'\nimport os,json,sys\nwith open(os.environ["TRACE"],"a") as f:f.write(json.dumps(dict(env=dict(os.environ),args=sys.argv[1:]))+"\\n")\nprint(12345)\n');stub.chmod(0o755)
  env=dict(os.environ,TRACE=str(log),PATH=str(tmp)+':'+os.environ['PATH'],CR15_MAX_UPDATES='20',CR15_EPOCH_BUDGET='100',CR15_MODEL='UNet',CR15_RESUME='0',CUDA_VISIBLE_DEVICES='99')
  return source,prepared,log,env
 def test_two_independent_jobs_and_preserved_source(self):
  with tempfile.TemporaryDirectory() as t:
   tmp=Path(t);source,prepared,log,env=self.fixture(tmp);output=tmp/'pair'
   before={p.name:p.read_bytes() for p in (source/'GeoTransolver').iterdir() if p.is_file()}
   command=[sys.executable,'scripts/submit_cr15_geo_lr_next.py','--lr2-root',str(source),'--output',str(output)]
   result=subprocess.run(command,cwd=ROOT,env=env,text=True,capture_output=True)
   self.assertEqual(result.returncode,0,result.stderr)
   jobs=[json.loads(r) for r in log.read_text().splitlines()];self.assertEqual(len(jobs),2)
   for job,lr,epochs,resume in zip(jobs,['0.0002','0.0003'],['800','400'],['1','0']):
    e=job['env'];a=job['args']
    self.assertEqual(e['CR15_LEARNING_RATE'],lr);self.assertEqual(e['CR15_EPOCHS'],epochs);self.assertEqual(e['CR15_RESUME'],resume)
    self.assertEqual(e['CR15_PREPARED'],str(prepared));self.assertEqual(e['CR15_BATCH_CASES'],'16');self.assertEqual(e['CR15_EPOCH_BUDGET'],'0')
    self.assertEqual(e['CR15_MODEL'],'GeoTransolver');self.assertNotIn('CR15_MAX_UPDATES',e);self.assertNotIn('CUDA_VISIBLE_DEVICES',e)
    for arg in ['--exclusive','--nodes=2','--gres=gpu:8']:self.assertIn(arg,a)
    self.assertFalse(any(a.startswith('--dependency') for a in a))
   clone=output/'lr2_800/GeoTransolver'
   for name in ['last.pt','best.pt','configuration.json','history.json']:self.assertEqual((clone/name).read_bytes(),before[name])
   for name,value in before.items():self.assertEqual((source/'GeoTransolver'/name).read_bytes(),value)
   for name in ['report.json','STOP','predictions','run.lock']:self.assertFalse((clone/name).exists())
   self.assertEqual(json.loads((clone/'status.json').read_text())['state'],'queued_resume')
   self.assertTrue((clone/'resume_origin.json').exists());self.assertFalse((output/'lr3_400/GeoTransolver/last.pt').exists())
 def test_dry_run_and_wrong_lr_rejection(self):
  with tempfile.TemporaryDirectory() as t:
   tmp=Path(t);source,prepared,log,env=self.fixture(tmp);output=tmp/'dry'
   cmd=[sys.executable,'scripts/submit_cr15_geo_lr_next.py','--lr2-root',str(source),'--output',str(output),'--dry-run']
   result=subprocess.run(cmd,cwd=ROOT,env=env,text=True,capture_output=True);self.assertEqual(result.returncode,0,result.stderr)
   self.assertEqual(len(result.stdout.splitlines()),2);self.assertFalse(output.exists());self.assertFalse(log.exists())
   file=source/'GeoTransolver/configuration.json';config=json.loads(file.read_text());config['config']['learning_rate']=.0001;file.write_text(json.dumps(config))
   result=subprocess.run(cmd,cwd=ROOT,env=env,text=True,capture_output=True);self.assertNotEqual(result.returncode,0);self.assertFalse(log.exists())

if __name__=='__main__':unittest.main()
