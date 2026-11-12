import unittest
import numpy as np
from robustness_analysis.semantic import retrieval

class RetrievalTests(unittest.TestCase):
    def test_correct_identity_and_duplicate_captions(self):
        text=np.eye(64);labels=[str(i) for i in range(64)]
        for encoder in ['tmr','omg']:
            score=retrieval(text,text,labels,encoder)
            np.testing.assert_allclose(score['top1'],1)
            np.testing.assert_allclose(score['matching_distance'],0)
            duplicate=text.copy();duplicate[1]=duplicate[0]
            swapped=duplicate.copy();swapped[[0,1]]=swapped[[1,0]]
            labels[1]=labels[0]
            score=retrieval(swapped,duplicate,labels,encoder)
            np.testing.assert_allclose(score['top1'],1)

if __name__=='__main__':unittest.main()
