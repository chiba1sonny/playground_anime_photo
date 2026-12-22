import unittest
import numpy as np
from anime import stylize


class StylizeTest(unittest.TestCase):
    def test_shape_and_palette(self):
        image = np.full((20, 30, 3), 128, dtype=np.uint8)
        np.testing.assert_array_equal(stylize(image, colors=1), image)
        with self.assertRaises(ValueError):
            stylize(image, colors=0)
