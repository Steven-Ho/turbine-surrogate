"""Logical point-role masks are target-independent and centering is geometric."""
import importlib.util,sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('cr15_boundary',ROOT/'scripts/diagnose_cr15_boundaries.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class BoundaryTests(unittest.TestCase):
 def test_wall_faces_exclude_flagged_edges_and_missing_flags_stay_unknown(self):
  shape=(4,5,6);ni,nj,nk=shape;n=ni*nj*nk;ids=np.arange(n)
  k=ids//(ni*nj);flag=np.where((k==0)|(k==nk-1),3,0).astype('int32');known=np.ones(n,dtype=bool)
  roles=m.classify([shape],[flag],[known])[0]
  self.assertEqual(int((roles==0).sum()),(ni-2)*(nj-2)*(nk-2))
  self.assertEqual(int((roles==1).sum()),2*(ni-2)*(nj-2))
  self.assertTrue(np.any((flag==3)&(roles==4)))
  targets=np.ones((n,5));targets[roles==1,:3]=0
  rows,_=m.count_roles('case',[shape],[flag],[known],[targets]);d={r['role']:r for r in rows}
  self.assertEqual(d['face_flag3_candidate_wall']['nodes'],d['face_flag3_candidate_wall']['exact_zero_velocity_nodes'])
  self.assertEqual(d['edge_corner_output']['exact_zero_velocity_nodes'],0)
  other=m.classify([shape],[flag],[np.zeros(n,dtype=bool)])[0]
  self.assertFalse(np.any(other==1));self.assertGreater(int((other==3).sum()),0)
 def test_coordinate_centering_on_warped_vertex_mesh(self):
  ni,nj,nk=3,4,5;z,y,x=np.meshgrid(np.arange(nk),np.arange(nj),np.arange(ni),indexing='ij')
  vertices=np.stack([x+.1*y*z,y+.03*x*z,z+.05*x*y],-1).astype(float)
  output=np.zeros((nk+1,nj+1,ni+1,3))
  output[1:-1,1:-1,1:-1]=sum(vertices[k:k+nk-1,j:j+nj-1,i:i+ni-1] for k in [0,1] for j in [0,1] for i in [0,1])/8
  for axis in range(3):
   for side in [0,-1]:
    plane=np.take(vertices,side,axis=axis);face=(plane[:-1,:-1]+plane[1:,:-1]+plane[:-1,1:]+plane[1:,1:])/4
    selector=[slice(1,-1)]*3;selector[axis]=side;output[tuple(selector)]=face
  result=m.compare_geometry([(ni,nj,nk)],[vertices.reshape(-1,3)],[(ni+1,nj+1,nk+1)],[output.reshape(-1,3)])[0]
  self.assertEqual(result['cell_center_max_coordinate_error_m'],0)
  self.assertTrue(all(r['max_coordinate_error_m']==0 for r in result['faces']))
  with self.assertRaises(ValueError):m.compare_geometry([(ni,nj,nk)],[vertices.reshape(-1,3)],[(ni,nj,nk)],[vertices.reshape(-1,3)])

if __name__=='__main__':unittest.main()
