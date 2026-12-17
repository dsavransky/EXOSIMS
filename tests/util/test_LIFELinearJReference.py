"""Reference revisit filtering and cost traversal regression tests."""
import unittest
import numpy as np
from EXOSIMS.util.LIFELinearJReference import (
    revisit_candidates, incremental_visit_counts, cost_choice, select_reference_visits
)


class TestLIFELinearJReference(unittest.TestCase):
    def test_upstream_filter_early_and_overdue(self):
        counts=np.array([1,1,2,5])
        due=np.array([91.,91.,10.,10.])
        np.testing.assert_array_equal(revisit_candidates([0,1,2,3],counts,due,20.,5),[0,1,2])
        np.testing.assert_array_equal(revisit_candidates([0,1,2],counts,due,5.,5),[0,1])
        np.testing.assert_array_equal(revisit_candidates([3],counts,due,100.,5),[])

    def test_incremental_not_repeat(self):
        d=np.array([[[1,0],[0,0]],[[1,1],[0,1]],[[1,1],[1,1]]],bool)
        c,p=incremental_visit_counts(d)
        np.testing.assert_array_equal(c,[[1,0],[1,1],[0,1]])
        np.testing.assert_array_equal(p,[[1,0],[0,1],[0,0]])

    def test_early_revisit_no_hard_wait(self):
        t=np.array([1.,1.])
        w=[np.array([[0.,10.]])]*2
        c=np.ones((2,2,3),int)
        p=np.ones((2,2,3),bool)
        visits=select_reference_visits(t,w,c,p,10.,0.,1.,2.,'P',cap=2)
        self.assertEqual(len(visits),4)
        self.assertEqual(sorted(v.star for v in visits),[0,0,1,1])
        self.assertEqual(visits[-1].end,4.)

    def test_zero_completeness_not_ineligible(self):
        c=np.zeros((1,2,3),int)
        v=select_reference_visits([1.],[np.array([[0.,3.]])],c,c,3.,0.,1.,2.,'E',cap=2)
        self.assertEqual(len(v),2)

    def test_cost_matrix_against_upstream(self):
        c=np.array([0,1,2,1])
        r=np.array([.2,.15,.1,.08])
        candidates=np.arange(4)
        old=1; epoch=20.; budget=100.
        rng=np.random.default_rng(1)
        A=np.tile(1-r-(c==0)*(epoch/budget)**2+(c==0),(4,1))
        np.fill_diagonal(A,np.inf)
        idx=np.argmin(np.tile(A[old,:],(4,1)).flatten('F')+A.flatten())
        self.assertEqual(cost_choice(candidates,old,c,r,epoch,budget,rng),idx//4)

    def test_keepout_and_cap(self):
        t=np.array([1.,1.])
        w=[np.array([[2.,3.],[5.,6.]]),np.array([[0.,1.]])]
        c=np.ones((2,5,3),int)
        v=select_reference_visits(t,w,c,c,7.,0.,1.,2.,'E',cap=5)
        self.assertEqual([(x.star,x.start,x.end) for x in v],[(1,0.,1.),(0,2.,3.),(0,5.,6.)])


if __name__ == '__main__':
    unittest.main()
