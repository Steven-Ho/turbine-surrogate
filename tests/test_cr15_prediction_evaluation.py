"""Exact full-node relative errors, alignment rejection, plots and compact export."""
import importlib.util,json,os,subprocess,sys,tempfile,unittest,zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

class EvaluationTests(unittest.TestCase):
 def fixture(self,root,reverse=False):
  fields=['VelocityX','VelocityY','VelocityZ','Pressure','Temperature'];run=root/'run/GeoTransolver';run.mkdir(parents=True)
  # Saved cluster paths deliberately do not exist. --prepared and prediction relocation recover them.
  prepared=root/'prepared';(prepared/'samples').mkdir(parents=True)
  report=dict(state='complete',model='GeoTransolver',dataset='CR15',fields=fields,units=['m/s']*3+['Pa','K'],best_epoch=799,completed_epochs=800,cache_identity='same',label_quality='quasi_steady_not_convergence_certified')
  expected={}
  for split in ['validation','test','baseline']:
   rows=[];truths=[];preds=[]
   for i,n in enumerate([20,35]):
    rng=np.random.default_rng(40+i);xyz=rng.random((n,3)).astype('float32')
    truth=np.column_stack([np.arange(n)+1,np.arange(n)*.5+2,np.zeros(n),np.arange(n)*100+1e5,np.arange(n)*3+1500]).astype('float32')
    pred=truth+np.array([1,2,1,50,5],dtype='float32');ids=np.arange(n)
    name=split+str(i);source=prepared/'samples'/(name+'.npz')
    np.savez(source,coordinates=xyz,targets=truth,original_node_ids=ids,output_names=np.array(fields))
    path=run/'predictions'/split/name/'prediction_00000.npz';path.parent.mkdir(parents=True)
    np.savez(path,prediction=pred,original_node_ids=ids[::-1] if reverse else ids,output_names=np.array(fields),source=np.array('/old/prepared/samples/'+name+'.npz'))
    diff=pred.astype(float)-truth
    rows.append(dict(sample=name,source='/old/prepared/samples/'+name+'.npz',prediction_file='/old/run/GeoTransolver/predictions/'+split+'/'+name+'/prediction_00000.npz',nodes=n,rmse=np.sqrt((diff**2).mean(0)).tolist(),mae=np.abs(diff).mean(0).tolist()))
    truths.append(truth);preds.append(pred)
   a=np.concatenate(truths).astype(float);b=np.concatenate(preds).astype(float);error=b-a
   report[split]=dict(fields=fields,cases=2,nodes=len(a),normalized_mse=1.,rmse=np.sqrt((error**2).mean(0)).tolist(),mae=np.abs(error).mean(0).tolist(),r2=[None]*5,samples=rows)
   expected[split]=(truths,preds)
  (run/'report.json').write_text(json.dumps(report));return run,prepared,expected
 def command(self,root,run,prepared):
  return [sys.executable,'scripts/analyze_cr15_predictions.py','--run-root',str(run.parent),'--prepared',str(prepared),'--output',str(root/'evaluation'),'--cases','1','--slice-fractions','.5','--max-points','10','--slice-points','10']
 def test_full_metrics_clouds_paths_zero_reference_and_zip(self):
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);run,prepared,expected=self.fixture(root)
   env=dict(os.environ,CUDA_VISIBLE_DEVICES='',MPLCONFIGDIR=str(root/'mpl'),MPLBACKEND='Agg')
   result=subprocess.run(self.command(root,run,prepared),cwd=ROOT,env=env,capture_output=True,text=True,timeout=120)
   self.assertEqual(result.returncode,0,result.stdout+result.stderr)
   summary=json.loads((root/'evaluation/summary.json').read_text())
   for split,(ts,ps) in expected.items():
    a=np.concatenate(ts).astype(float);b=np.concatenate(ps).astype(float);r=summary['results'][split]
    for j in [0,1,3,4]:
     pooled=np.linalg.norm(b[:,j]-a[:,j])/np.linalg.norm(a[:,j])
     mean=np.mean([np.linalg.norm(p[:,j]-t[:,j])/np.linalg.norm(t[:,j]) for t,p in zip(ts,ps)])
     self.assertAlmostEqual(r['pooled_relative_l2'][j],pooled,places=12)
     self.assertAlmostEqual(r['mean_case_relative_l2'][j],mean,places=7)
    self.assertIsNone(r['pooled_relative_l2'][2]);self.assertEqual(r['undefined_case_relative_l2_counts'][2],2)
    self.assertAlmostEqual(r['pooled_velocity_vector_relative_l2'],np.linalg.norm(b[:,:3]-a[:,:3])/np.linalg.norm(a[:,:3]),places=12)
   self.assertNotAlmostEqual(summary['results']['test']['pooled_relative_l2'][0],summary['results']['test']['mean_case_relative_l2'][0],places=4)
   self.assertEqual(len(summary['plots'][0]['images']),6)
   for image in summary['plots'][0]['images']:self.assertTrue((root/'evaluation'/image).is_file())
   with zipfile.ZipFile(root/'evaluation.zip') as z:
    self.assertIn('evaluation/field_metrics.csv',z.namelist());self.assertIn('evaluation/velocity_vector_metrics.csv',z.namelist())
    self.assertTrue(any('/case_00_slice_00/' in name for name in z.namelist()))
    self.assertFalse(any('/predictions/' in name for name in z.namelist()))
   self.assertIn('CR15',(root/'evaluation/index.html').read_text())
 def test_node_order_mismatch_is_rejected(self):
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);run,prepared,_=self.fixture(root,reverse=True)
   result=subprocess.run(self.command(root,run,prepared),cwd=ROOT,env=dict(os.environ,MPLCONFIGDIR=str(root/'mpl')),capture_output=True,text=True,timeout=30)
   self.assertNotEqual(result.returncode,0);self.assertIn('Original node IDs differ',result.stderr)
   self.assertFalse((root/'evaluation.zip').exists())
 def test_submission_cpu_only_and_paths_forwarded(self):
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);stub=root/'sbatch';trace=root/'trace'
   stub.write_text('#!'+sys.executable+'\nimport os,json,sys\nfrom pathlib import Path\nPath(os.environ["TRACE"]).write_text(json.dumps(dict(args=sys.argv[1:],env=dict(os.environ))))\n');stub.chmod(0o755)
   env=dict(os.environ,PATH=directory+':'+os.environ['PATH'],TRACE=str(trace),SBATCH_GRES='gpu:8',SBATCH_GPUS='16')
   result=subprocess.run(['bash','scripts/submit_cr15_evaluate.sh','--run-root','runs/original'],cwd=ROOT,env=env,capture_output=True,text=True)
   self.assertEqual(result.returncode,0,result.stderr);data=json.loads(trace.read_text())
   self.assertEqual(data['args'],['scripts/slurm_cr15_evaluate.sh','--run-root','runs/original'])
   self.assertNotIn('SBATCH_GRES',data['env']);self.assertNotIn('SBATCH_GPUS',data['env'])
   script=(ROOT/'scripts/slurm_cr15_evaluate.sh').read_text();self.assertNotIn('#SBATCH --gres=gpu',script);self.assertIn("CUDA_VISIBLE_DEVICES=''",script)

if __name__=='__main__':unittest.main()
