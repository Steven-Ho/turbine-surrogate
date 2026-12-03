import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class RecoverySubmissionTests(unittest.TestCase):
 def test_explicit_resume_and_refuse_running(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);run=root/'grad_skip';folder=run/'GeoTransolver';folder.mkdir(parents=True)
   (folder/'status.json').write_text(json.dumps(dict(state='failed')));(folder/'last.pt').touch()
   settings=dict(CR15_RUN_ROOT=str(run),CR15_ADAPTIVE_GRAD_SKIP='1',CR15_EPOCHS='400',CR15_EPOCH_BUDGET='0')
   (root/'submissions.json').write_text(json.dumps([dict(profile='grad_skip',settings=settings,command=['sbatch','--nodes=2','--gres=gpu:8','--job-name=old','--output=logs/old_%j.out','--error=logs/old_%j.err','scripts/slurm_cr15_train.sh'])]))
   stub=root/'sbatch';stub.write_text('#!'+sys.executable+'\nimport json,os\nopen(os.environ["TRACE"],"w").write(json.dumps(dict(os.environ)))\nprint(9999)\n');stub.chmod(0o755)
   env=dict(os.environ,PATH=d+':'+os.environ['PATH'],TRACE=str(root/'env.json'),CR15_MAX_UPDATES='1')
   cmd=[sys.executable,'scripts/submit_cr15_geo_stability_resume.py','--run-root',str(root)]
   r=subprocess.run(cmd,cwd=ROOT,env=env,text=True,capture_output=True);self.assertEqual(r.returncode,0,r.stderr)
   e=json.loads((root/'env.json').read_text());self.assertEqual(e['CR15_GRAD_RECOVERY'],'1');self.assertEqual(e['CR15_RESUME'],'1');self.assertNotIn('CR15_MAX_UPDATES',e)
   self.assertTrue(list(root.glob('recovery_resubmissions_*.json')))
   (folder/'status.json').write_text(json.dumps(dict(state='training')))
   self.assertNotEqual(subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True).returncode,0)
if __name__=='__main__':unittest.main()
