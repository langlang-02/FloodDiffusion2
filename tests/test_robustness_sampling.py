import unittest
import numpy as np
from robustness.evaluate import resample

class SamplingTests(unittest.TestCase):
    def test_endpoints_and_interpolation(self):
        x=np.zeros((2,1601,38),dtype='f4');x[:,:,3]=1;x[:,:,7]=1
        x[:,:,0]=np.arange(1601)[None]*.02
        for length in [1,11,31,101,1601]:
            y=resample(x[:,:length])
            self.assertEqual(y.shape,(2,(length-1)*20//50+1,38))
            np.testing.assert_allclose(y[0,:,0],np.arange(y.shape[1])*.05,atol=2e-6)
            self.assertLessEqual(y[0,-1,0],x[0,length-1,0]+1e-6)

if __name__=='__main__':unittest.main()
