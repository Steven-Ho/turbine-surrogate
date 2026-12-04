"""Direct physical metrics, independent velocity best and checkpoint migration."""
import json,unittest
import numpy as np
import torch
import test_cr15_region_training as helpers
class VelocityTests(unittest.TestCase):
 setUp=helpers.RegionTrainingTests.setUp
 run_model=helpers.RegionTrainingTests.run_model
 def test_exact_resume_and_metrics(self):
  a=self.root/'full';b=self.root/'resume';self.run_model(a,['--track-velocity']);self.run_model(b,['--track-velocity','--max-updates','1']);self.run_model(b,['--track-velocity','--resume'])
  x=torch.load(a/'GeoTransolver/last.pt',weights_only=False);y=torch.load(b/'GeoTransolver/last.pt',weights_only=False)
  self.assertEqual(x['history'],y['history']);self.assertEqual(x['best_velocity_score'],y['best_velocity_score'])
  report=json.loads((b/'GeoTransolver/report_velocity.json').read_text());sample=report['test']['samples'][0]
  with np.load(sample['source']) as d:truth=d['targets'].astype(float)
  with np.load(sample['prediction_file']) as d:pred=d['prediction'].astype(float)
  sse=((pred-truth)**2).sum(0);sq=(truth**2).sum(0);den=((truth-truth.mean(0))**2).sum(0)
  np.testing.assert_allclose(report['test']['relative_l2'],np.sqrt(sse/sq),rtol=1e-6)
  np.testing.assert_allclose(report['test']['vrmse'],np.sqrt(sse/den),rtol=1e-5)
  self.assertAlmostEqual(report['test']['velocity_vector_relative_l2'],float(np.sqrt(sse[:3].sum()/sq[:3].sum())),places=6)
  self.assertEqual(report['best_epoch'],min(x['history'],key=lambda r:r['validation_velocity_vector_relative_l2'])['epoch'])
 def test_legacy_extension_and_ddp(self):
  a=self.root/'extended';self.run_model(a);old=torch.load(a/'GeoTransolver/last.pt',weights_only=False)
  stop=a/'GeoTransolver/STOP';stop.touch()
  self.run_model(a,['--resume','--track-velocity','--epochs','3','--patience','61'])
  interrupted=torch.load(a/'GeoTransolver/last.pt',weights_only=False);self.assertFalse(interrupted['velocity_tracking_initialized'])
  stop.unlink()
  self.run_model(a,['--resume','--track-velocity','--epochs','3','--patience','61'])
  new=torch.load(a/'GeoTransolver/last.pt',weights_only=False);self.assertEqual(new['completed_epochs'],3);self.assertEqual(new['global_step'],6)
  self.assertEqual(new['history'][:2],old['history']);self.assertTrue((a/'GeoTransolver/report_velocity.json').is_file())
  b=self.root/'ddp';self.run_model(b,['--track-velocity'],ddp=True)
  self.assertTrue((b/'GeoTransolver/report_velocity.json').is_file())
if __name__=='__main__':unittest.main()
