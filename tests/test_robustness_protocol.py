import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from robustness.protocol import force_events,sampled_past_indices

class ProtocolTests(unittest.TestCase):
    def test_paired_forces_and_physical_impulse(self):
        a=force_events(42); self.assertEqual(a,force_events(42))
        self.assertNotEqual(a,force_events(43))
        for event in a:
            self.assertGreaterEqual(event['step'],100)
            self.assertAlmostEqual(np.linalg.norm(event['force'])*event['steps']*.02,10.)
            self.assertIn(event['body'],['pelvis','torso_link'])
        zero=force_events(42,magnitude=0.)
        self.assertEqual([x['step'] for x in a],[x['step'] for x in zero])
        self.assertTrue(all(np.linalg.norm(x['force'])==0 for x in zero))
    def test_feedback_never_reads_future(self):
        for step in range(1601):
            times=sampled_past_indices(step)
            self.assertLessEqual(times[-1],step)
            np.testing.assert_allclose(np.diff(times),2.5)
            self.assertEqual(len(times),step*20//50+1)

if __name__=='__main__': unittest.main()
