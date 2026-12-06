import unittest

import numpy as np
from phylotypy import bootstrap


class TestBootstrap(unittest.TestCase):
    def setUp(self) -> None:
        self.ref_genera = np.array(["A;a;A", "A;a;B", "A;a;C", "A;b;A", "A;b;B", "A;b;C"])

    def test_bootstrap_consensus_batch_confidence_is_percentage_non_default_num_bs(self):
        num_bs = 10
        bs_res = np.zeros((1, num_bs), dtype=int)  # all votes -> "A;a;A"

        result = bootstrap.bootstrap_consensus_batch(bs_res, self.ref_genera)

        self.assertTrue(np.array_equal(result["confidence"], np.array([[100, 100, 100]])))

    def test_bootstrap_consensus_batch_confidence_partial_support(self):
        num_bs = 10
        bs_res = np.array([[0] * 7 + [3] * 3])

        result = bootstrap.bootstrap_consensus_batch(bs_res, self.ref_genera)

        self.assertEqual(result["confidence"][0, 0], 100)
        self.assertEqual(result["confidence"][0, 1], 70)


if __name__ == "__main__":
    unittest.main()
