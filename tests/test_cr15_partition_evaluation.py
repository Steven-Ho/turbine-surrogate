"""Check exact regional metrics, point coverage, zero norms and reordered IDs."""
import importlib.util,json,os,subprocess,sys,tempfile,unittest,zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))

class PartitionTests(unittest.TestCase):
 def fixture(self,root):
  import analyze_cr15_partitions as m
  run=root/'run/GeoTransolver';run.mkdir(parents=True);prepared=root/'prepared';(prepared/'samples').mkdir(parents=True)
  report=dict(state='complete',model='GeoTransolver',dataset='CR15',best_epoch=799,completed_epochs=800,fields=m.FIELDS,cache_identity='same')
  rows=[];truths=[];preds=[];stored=[]
  for case,ni in enumerate([4,5]):
   shapes=np.array([[ni,4,4]]);n=int(shapes.prod());ids=np.arange(n);i=ids%ni;j=ids//ni%4;k=ids//(ni*4)
   flag=np.where((k==0)|(k==3),3,0).astype('int32');known=np.ones(n,dtype=bool)
   if case==0:known[(i==0)&(j==1)&(k==1)]=False
   role=np.concatenate(m.classify(shapes,[flag],[known]))
   truth=np.column_stack([ids+1,ids*2-20,np.sin(ids),1e6+ids*100,1600+ids*.5]).astype('float32')
   truth[role==1,:3]=0
   # An internal zero-velocity point must never be reclassified as a wall.
   truth[np.flatnonzero(role==0)[0],:3]=0
   error=np.tile(np.array([1,2,3,10,1],dtype='float32'),(n,1));error[role==1,:3]=[100,200,50]
   prediction=truth+error;permutation=np.arange(n) if case==0 else np.random.default_rng(42).permutation(n)
   name=f'case_{case}';source=prepared/'samples'/(name+'.npz');path=run/'predictions/test'/(name+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
   np.savez(source,targets=truth[permutation],original_node_ids=ids[permutation],output_names=np.array(m.FIELDS),
            block_shapes=shapes,block_offsets=np.array([0,n]),grid_integer_flags=flag[permutation],grid_flags_present=known[permutation])
   np.savez(path,prediction=prediction[permutation],original_node_ids=ids[permutation],output_names=np.array(m.FIELDS),source=np.array('/old/prepared/samples/'+name+'.npz'))
   e=prediction.astype(float)-truth
   rows.append(dict(sample=name,source='/old/prepared/samples/'+name+'.npz',prediction_file='/old/run/GeoTransolver/predictions/test/'+name+'.npz',nodes=n,rmse=np.sqrt((e**2).mean(0)).tolist(),mae=np.abs(e).mean(0).tolist()))
   truths.append(truth);preds.append(prediction);stored.append((truth,prediction,role))
  a=np.concatenate(truths).astype(float);b=np.concatenate(preds).astype(float);e=b-a
  report['test']=dict(cases=2,nodes=len(a),samples=rows,rmse=np.sqrt((e**2).mean(0)).tolist(),mae=np.abs(e).mean(0).tolist())
  (run/'report.json').write_text(json.dumps(report));return run,prepared,stored
 def command(self,root,run,prepared):
  return [sys.executable,'scripts/analyze_cr15_partitions.py','--run-root',str(run.parent),'--prepared',str(prepared),'--splits','test','--output',str(root/'evaluation')]
 def test_full_regional_metrics_and_reconstruction(self):
  import analyze_cr15_partitions as m
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);run,prepared,cases=self.fixture(root)
   before={p:p.read_bytes() for p in prepared.rglob('*.npz')}
   result=subprocess.run(self.command(root,run,prepared),cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',MPLCONFIGDIR=str(root/'mpl')),capture_output=True,text=True,timeout=90)
   self.assertEqual(result.returncode,0,result.stdout+result.stderr)
   report=json.loads((root/'evaluation/summary.json').read_text())['results']['test'];groups=report['groups']
   self.assertEqual(sum(groups[n]['nodes'] for n in m.ROLES),groups['all_points']['nodes'])
   self.assertAlmostEqual(sum(groups[n]['velocity_sse_fraction'] for n in m.ROLES),1.,places=12)
   for code,name in enumerate(m.ROLES):
    aa=[a[r==code].astype(float) for a,b,r in cases];bb=[b[r==code].astype(float) for a,b,r in cases]
    a=np.concatenate(aa);b=np.concatenate(bb);error=b-a;g=groups[name]
    np.testing.assert_allclose(g['rmse'],np.sqrt((error**2).mean(0)),rtol=1e-10,atol=1e-10)
    self.assertAlmostEqual(g['velocity_error_rms'],np.sqrt((error[:,:3]**2).sum()/len(a)),places=10)
    for j in range(5):
     if np.linalg.norm(a[:,j])>0:self.assertAlmostEqual(g['pooled_relative_l2'][j],np.linalg.norm(error[:,j])/np.linalg.norm(a[:,j]),places=12)
     else:self.assertIsNone(g['pooled_relative_l2'][j])
   wall=groups['face_flag3_candidate_wall'];self.assertIsNone(wall['velocity_vector_relative_l2']);self.assertEqual(wall['zero_velocity_fraction'],1.)
   self.assertEqual(groups['cell_center']['zero_velocity_nodes'],2)
   self.assertEqual(groups['unknown_face']['cases_present'],1);self.assertEqual(groups['unknown_face']['empty_cases'],1)
   self.assertGreater(groups['edge_corner_output']['nodes'],0)
   for path,data in before.items():self.assertEqual(path.read_bytes(),data)
   with zipfile.ZipFile(root/'evaluation.zip') as z:
    self.assertIn('evaluation/region_velocity_metrics.csv',z.namelist());self.assertIn('evaluation/error_budget.png',z.namelist())
    self.assertFalse(any(n.endswith('.pt') or n.endswith('.npz') for n in z.namelist()))
 def test_missing_flags_stay_unknown_and_bad_alignment_rejected(self):
  import analyze_cr15_partitions as m
  shape=np.array([[4,4,4]]);ids=np.arange(64)
  role=m.partition_ids(shape,np.array([0,64]),np.full(64,3),np.zeros(64,dtype=bool),ids)
  self.assertFalse(np.any(role==1));self.assertGreater(int((role==3).sum()),0)
  with self.assertRaises(ValueError):m.partition_ids(shape,np.array([0,63]),np.zeros(64),np.ones(64,dtype=bool),ids)
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);run,prepared,_=self.fixture(root);path=run/'predictions/test/case_0.npz'
   with np.load(path) as d:values={k:d[k] for k in d.files}
   values['original_node_ids']=values['original_node_ids'][::-1];np.savez(path,**values)
   result=subprocess.run(self.command(root,run,prepared),cwd=ROOT,env=dict(os.environ,MPLCONFIGDIR=str(root/'mpl')),capture_output=True,text=True,timeout=30)
   self.assertNotEqual(result.returncode,0);self.assertIn('alignment differs',result.stderr);self.assertFalse((root/'evaluation.zip').exists())
 def test_cpu_submission(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);stub=root/'sbatch';trace=root/'trace'
   stub.write_text('#!'+sys.executable+'\nimport os,json,sys\nfrom pathlib import Path\nPath(os.environ["TRACE"]).write_text(json.dumps(dict(args=sys.argv[1:],env=dict(os.environ))))\n');stub.chmod(0o755)
   env=dict(os.environ,PATH=tmp+':'+os.environ['PATH'],TRACE=str(trace),SBATCH_GRES='gpu:8')
   result=subprocess.run(['bash','scripts/submit_cr15_partition_evaluate.sh','--run-root','runs/test'],cwd=ROOT,env=env,capture_output=True,text=True)
   self.assertEqual(result.returncode,0,result.stderr);r=json.loads(trace.read_text());self.assertNotIn('SBATCH_GRES',r['env'])
   self.assertEqual(r['args'],['scripts/slurm_cr15_partition_evaluate.sh','--run-root','runs/test'])
   self.assertIn("CUDA_VISIBLE_DEVICES=''",(ROOT/'scripts/slurm_cr15_partition_evaluate.sh').read_text())

if __name__=='__main__':unittest.main()
