import unittest
import numpy as np
from study_counts import estimates,block_weights,by_adjust
class Tests(unittest.TestCase):
 def test_weighted_rates(self):
  n=np.array([[1.,4],[9,2],[5,7],[5,8]]);d=np.ones((4,2))*10;y=np.array([0,0,1,1])
  low,high,diff,logor=estimates(n,d,y)
  self.assertAlmostEqual(low[0],.5);self.assertAlmostEqual(high[1],.75);self.assertAlmostEqual(diff[1],.45)
 def test_zero_exposure(self):
  self.assertTrue(np.isnan(estimates(np.zeros((2,1)),np.zeros((2,1)),np.array([0,1]))[2][0]))
 def test_same_hour_together(self):
  h=np.array(['a','a','b','c','c','d']);w=block_weights(h,2,np.random.default_rng(7));self.assertEqual(w[0],w[1]);self.assertEqual(w[3],w[4])
 def test_boundary_or_missing(self):
  self.assertTrue(np.isnan(estimates(np.array([[0.],[1.]]),np.ones((2,1)),np.array([0,1]))[3][0]))
 def test_by(self):
  p=np.array([.01,.02,np.nan,.9]);q=by_adjust(p);self.assertTrue(np.all(q[[0,1,3]]>=p[[0,1,3]]));self.assertTrue(np.isnan(q[2]))
if __name__=='__main__':unittest.main()
