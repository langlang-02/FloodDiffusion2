import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import math
import unittest
from g1_fd2.schedule import learning_rate, cosine_progress


class ScheduleTests(unittest.TestCase):
    def test_legacy_schedule_unchanged(self):
        for step in [0,999,1000,3880,77599]:
            old=2e-5*min((step+1)/1000,1.) if step<1000 else 1e-6+.5*(2e-5-1e-6)*(1+math.cos(math.pi*(step-1000)/(77600-1001)))
            self.assertAlmostEqual(learning_rate(step,77600,2e-5),old,places=15)

    def test_batch_migration_preserves_lr_and_finishes_at_floor(self):
        step,old_total,new_total=3880,77600,10815
        anchor=dict(step=step,progress=cosine_progress(step,old_total))
        self.assertEqual(learning_rate(step,old_total,2e-5),learning_rate(step,new_total,2e-5,anchor))
        self.assertAlmostEqual(learning_rate(new_total-1,new_total,2e-5,anchor),1e-6,places=15)
        values=[learning_rate(s,new_total,2e-5,anchor) for s in range(step,new_total,100)]
        self.assertTrue(all(a>=b for a,b in zip(values,values[1:])))


if __name__=='__main__':unittest.main()
