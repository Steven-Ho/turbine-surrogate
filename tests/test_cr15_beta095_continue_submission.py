import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class ContinueTests(unittest.TestCase):
 def test_three_forks_no_overwrite(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);source=root/'source';source.mkdir();rows=[]
   for name in ['roles','regional','velocity']:
    folder=source/name/'GeoTransolver';folder.mkdir(parents=True)
    for file in ['last.pt','best.pt']:(folder/file).write_text('original weights')
    (folder/'report.json').write_text(json.dumps(dict(completed_epochs=800,config=dict(beta2=.95))))
    (folder/'status.json').write_text(json.dumps(dict(state='complete')))
    rows.append(dict(profile=name,settings=dict(CR15_RUN_ROOT=str(folder.parent),CR15_BETA2='.95',CR15_EPOCHS='800'),command=['sbatch','--exclusive','--nodes=2','--gres=gpu:8','--job-name=old','--output=logs/old.out','--error=logs/old.err','scripts/slurm_cr15_train.sh']))
   (source/'submissions.json').write_text(json.dumps(rows));trace=root/'trace';stub=root/'sbatch'
   stub.write_text('#!'+sys.executable+'\nimport os,json\nwith open(os.environ["TRACE"],"a") as f:f.write(json.dumps(dict(os.environ))+"\\n")\nprint(999)\n');stub.chmod(0o755)
   output=root/'output';env=dict(os.environ,PATH=d+':'+os.environ['PATH'],TRACE=str(trace),CR15_MAX_UPDATES='1')
   cmd=[sys.executable,'scripts/submit_cr15_geo_beta095_continue.py','--run-root',str(source),'--output',str(output)]
   r=subprocess.run(cmd,cwd=ROOT,env=env,text=True,capture_output=True);self.assertEqual(r.returncode,0,r.stderr)
   for e in map(json.loads,trace.read_text().splitlines()):
    for k,v in dict(CR15_EPOCHS='1600',CR15_PATIENCE='1601',CR15_TRACK_VELOCITY='1',CR15_RESUME='1').items():self.assertEqual(e[k],v)
    self.assertNotIn('CR15_MAX_UPDATES',e)
   for name in ['roles','regional','velocity']:
    self.assertEqual((source/name/'GeoTransolver/last.pt').read_text(),'original weights')
    self.assertTrue((output/name/'GeoTransolver/report_800.json').is_file())
   self.assertNotEqual(subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True).returncode,0)
if __name__=='__main__':unittest.main()
