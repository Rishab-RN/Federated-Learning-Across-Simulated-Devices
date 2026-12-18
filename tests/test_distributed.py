import unittest
from itertools import combinations, product

import numpy as np

from src.diagnostics import sandbox
from src.distributed import batches, fedavg, partition, sgd
from src.model import loss_gradient


class DistributedChecks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.x = self.rng.normal(size=(23, 4))
        self.y = np.arange(23) % 3
        self.w = self.rng.normal(size=(4, 3))

    def test_partitions_and_full_step_identity(self):
        for split in ["iid", "label-skew", "unequal", "dir-0.1", "dir-1"]:
            ids = partition(self.y, 5, split, 7)
            self.assertTrue(all(map(len, ids)))
            np.testing.assert_array_equal(np.sort(np.concatenate(ids)), np.arange(23))
            w = v = self.w
            for _ in range(4):
                v, work = fedavg(self.x, self.y, v, .2, .1, ids, self.rng)
                w = w - .1*loss_gradient(self.x, self.y, w, .2)[1]
                self.assertEqual(work, 23)
                np.testing.assert_allclose(w, v, atol=1e-13, rtol=0)

    def test_uniform_partial_expected_delta(self):
        groups = partition(self.y, 4, "unequal", 1)
        def update(a, rng):
            return fedavg(self.x, self.y, self.w, .2, .1, groups, rng, 3, active=a)[0]
        class Fixed:
            def choice(self, *args, **kwargs):
                return pair
        partial = []
        for pair in combinations(range(4), 2):
            partial.append(update(2, Fixed()))
        np.testing.assert_allclose(np.mean(partial, axis=0), update(4, None), atol=1e-13)

    def test_minibatch_expectation_and_variance(self):
        def gradient(ids):
            return loss_gradient(self.x[ids], self.y[ids], self.w, .2)[1]
        g = gradient(np.arange(5))
        variance = np.mean([np.sum((gradient([i])-g)**2) for i in range(5)])
        for pairs, factor in [(product(range(5), repeat=2), 1), (combinations(range(5), 2), .75)]:
            values = np.array([gradient(list(p)) for p in pairs])
            np.testing.assert_allclose(values.mean(0), g, atol=1e-14)
            self.assertAlmostEqual(np.sum((values-g)**2)/len(values), variance*factor/2)

    def test_distributed_batch_and_replay(self):
        ids = np.array([2,2,3,5,8])
        args = self.x, self.y, self.w, .2, .1, ids
        distributed, count = sgd(*args, np.arange(23)%3)
        self.assertEqual(count, 2)
        np.testing.assert_allclose(distributed, sgd(*args)[0])
        batches1 = batches(23, 8, self.rng, "shuffle")
        np.testing.assert_array_equal(np.sort(np.concatenate([next(batches1) for _ in range(3)])),
                                      np.arange(23))
        def run():
            return fedavg(self.x, self.y, self.w, .2, .1, partition(self.y, 5, "iid", 9),
                          np.random.default_rng(42), 4, 3, 2)
        self.assertEqual(run()[1], 24)
        np.testing.assert_array_equal(run()[0], run()[0])

    def test_quadratic(self):
        for k in [1,2,4,8,32]:
            row = sandbox(k)
            self.assertAlmostEqual(row["predicted"], row["measured"])
            self.assertAlmostEqual(sandbox(k, h=(2.,2.))["bias"], 0)
        self.assertLess(sandbox(4)["bias"], -.2)
