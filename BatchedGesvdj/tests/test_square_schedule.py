"""CPU checks for the wavefront and two row-pair schedules in square_aiv."""

import itertools
import unittest

import numpy as np


class SquareSchedule(unittest.TestCase):
    def test_qr_offsets_and_elimination(self):
        rng = np.random.default_rng(9103)
        for n, count, q in itertools.product((16, 24, 32), range(1, 17), (False, True)):
            if n > 16 and count > 8:
                continue
            a = rng.standard_normal((n, count, n))
            identity = np.broadcast_to(np.eye(n)[:, None], a.shape)
            rows = np.concatenate((a, identity), axis=2) if q else a.copy()
            panel = np.concatenate((rows[::2], rows[1::2])).reshape(n * count, -1)
            size = panel.shape[1]
            visited = set()
            for t in range(2 * n - 3):
                first = max(0, t - n + 2)
                start = n - 2 - t + 2 * first
                k = np.arange((t // 2 + 1 - first) * count)
                i = ((t % 2) * (n // 2) + start // 2) * count + k
                j = ((1 - t % 2) * (n // 2) + (start + 1) // 2) * count + k
                self.assertFalse(np.intersect1d(i, j).size)
                self.assertTrue(np.array_equal(i % count, j % count))
                offsets = (k * size + k // count) + first
                x = panel.ravel()[i[0] * size + offsets]
                y = panel.ravel()[j[0] * size + offsets]
                norm = np.hypot(x, y)
                c, s = (x / norm)[:, None], (y / norm)[:, None]
                panel[i], panel[j] = c * panel[i] + s * panel[j], c * panel[j] - s * panel[i]
                for column in range(first, t // 2 + 1):
                    visited.add((n - 1 - t + 2 * column, column))
            self.assertEqual(visited, {(i, j) for i in range(n) for j in range(i)})
            permutation = [i // 2 + (i % 2) * (n // 2) for i in range(n)]
            result = panel.reshape(n, count, size)[permutation].transpose(1, 0, 2)
            r = result[:, :, :n]
            np.testing.assert_allclose(np.tril(r, -1), 0, atol=1e-13)
            if q:
                np.testing.assert_allclose(result[:, :, n:] @ a.transpose(1, 0, 2), r, atol=1e-13)

    def test_ring_and_sparse_coverage(self):
        for n in (16, 24, 32):
            expected = set(itertools.combinations(range(n), 2))
            order = [i * (n // 2) % (n - 1) for i in range(n - 1)] + [n - 1]
            ring = []
            for r in range(n - 1):
                for p in range(n // 2):
                    i = order[(r + p) % (n - 1)] if p else n - 1
                    j = order[(r - p) % (n - 1)]
                    ring.append(tuple(sorted((i, j))))
            self.assertEqual(len(ring), len(expected))
            self.assertEqual(set(ring), expected)
            widths = {16: range(1, 17), 24: (2, 4, 6, 8), 32: range(1, 9)}
            for width in widths[n]:
                lanes = [set() for _ in range(width)]
                words, tail = divmod(n * n * width // 2, 64)
                self.assertEqual(tail, 0)
                for bit in range(words * 64):
                    pair, lane = divmod(bit, width)
                    distance, i = divmod(pair, n)
                    j = (i + distance + 1) % n
                    lanes[lane].add(tuple(sorted((i, j))))
                self.assertTrue(all(lane == expected for lane in lanes))
