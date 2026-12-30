import unittest
import numpy as np
from match import locate

class MatchTests(unittest.TestCase):
    def test_last_window(self):
        x = np.random.default_rng(1).normal(size=500)
        self.assertEqual(locate(x, x[-100:]*.25, 1000)[0],400)

    def test_stereo(self):
        x = np.random.default_rng(2).normal(size=500)
        self.assertEqual(locate(np.column_stack((x,x)), x[200:300],1000)[0],200)

    def test_silence(self):
        with self.assertRaises(ValueError):
            locate(np.ones(500),np.zeros(100),1000)

    def test_length(self):
        with self.assertRaises(ValueError):
            locate(np.ones(50),np.ones(100),1000)
