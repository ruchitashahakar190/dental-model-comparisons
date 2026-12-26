import unittest
from experiments.semantic_reports.grounded_audit import grounded_matching, audit


class TestGroundedNumbering(unittest.TestCase):
    def test_identity_independent_spatial_matching_and_correction_operations(self):
        truth=[{'bbox':[0,0,10,10],'fdi':11},{'bbox':[20,0,30,10],'fdi':12}]
        candidates=[{'bbox':[0,0,10,10],'fdi':12,'confidence':.9},
            {'bbox':[0,0,10,10],'fdi':11,'confidence':.8}]
        matching=grounded_matching(candidates,truth)
        assert len(matching)==1
        assert matching[0][1]==0
        result=audit(candidates,truth)
        assert result['deletions']==1 and result['insertions']==1
        # Matching resolves equal-IoU ties deterministically without using FDI.
        assert result['relabels']==1
