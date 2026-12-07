"""Cylindrical cut uses cell fields, with exact zero/nonzero vector-error checks."""
import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from plot_cr15_s1 import grids,section
class S1Tests(unittest.TestCase):
 def test_cell_error_and_cylinder_cut(self):
  xyz=np.array([(i,j,k) for k in [0,1] for j in [1,2] for i in [0,1]],float)
  truth=np.tile([1.,2.,3.,1e5,1800],(27,1));pred=truth.copy();pred[:,:3]+=[0,3,4]
  mesh=grids([(2,2,2)],[xyz],[(3,3,3)],truth,pred);polys,values=section(mesh,1.5)
  self.assertTrue(polys);np.testing.assert_allclose(values['error'],5.,rtol=0,atol=0)
  same=grids([(2,2,2)],[xyz],[(3,3,3)],truth,truth);_,values=section(same,1.5);self.assertEqual(max(values['error']),0.)
 def test_reject_wrong_shape(self):
  with self.assertRaises(ValueError):grids([(2,2,2)],[np.zeros((8,3))],[(4,3,3)],np.zeros((36,5)),np.zeros((36,5)))
if __name__=='__main__':unittest.main()
