"""Check the fork's two-batch reader without checkpoints or a ComfyUI install."""
import sys
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.dual_prefetch import DualBankReader, ordered_prefetch
from backend.weights import Matrix


class OrderedPrefetchTest(unittest.TestCase):
    def test_overlapping_reads_are_consumed_in_order(self):
        second = Event()

        def stage(i):
            if i == 0:
                self.assertTrue(second.wait(5), "the second read must overlap the first")
            if i == 1:
                second.set()
            return i * 10

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(list(ordered_prefetch(pool, stage, iter(()))), [])
            self.assertEqual(list(ordered_prefetch(pool, stage, iter(range(6)))),
                             [0, 10, 20, 30, 40, 50])

    def test_bounded_lookahead_and_early_close(self):
        # Resolve only the first read. The remaining queued work cannot race
        # ahead of close() as it could on a live thread pool.
        pool = Mock()
        first, second, third = Future(), Future(), Future()
        first.set_result("first")
        pool.submit.side_effect = [first, second, third]
        batches = ordered_prefetch(pool, str, iter(range(20)))
        self.assertEqual(next(batches), "first")
        self.assertIn(pool.submit.call_count, (2, 3))
        batches.close()
        self.assertTrue(second.cancelled())
        if pool.submit.call_count == 3:
            self.assertTrue(third.cancelled())

    def test_failed_read_propagates_and_cancels_queued_read(self):
        pool = Mock()
        first, second = Future(), Future()
        first.set_exception(OSError("read failed"))
        pool.submit.side_effect = [first, second]
        with self.assertRaisesRegex(OSError, "read failed"):
            next(ordered_prefetch(pool, str, iter(range(2))))
        self.assertTrue(second.cancelled())


def bank(values):
    handle = Mock()
    handle.keys.return_value = ["weights"]
    handle.get_tensor.return_value = values
    return Matrix(handle, "weights", values.shape)


class DualBankReaderTest(unittest.TestCase):
    @torch.inference_mode()
    def check_reader(self, source, target, prefetch, expect_pool):
        gate = torch.arange(72, dtype=torch.float32).reshape(9, 4, 2).bfloat16()
        down = -gate
        spans = [(0, 2), (2, 5), (5, 7), (7, 8), (8, 9)]
        with DualBankReader(bank(gate.to(source)), bank(down.to(source)),
                            target, prefetch) as reader:
            self.assertEqual(reader.pool is not None, expect_pool)
            # Consume each copy on the current stream before moving on.
            pairs = [(g[0].clone(), d[0].clone()) for g, d in reader.batches(iter(spans))]
        self.assertEqual(len(pairs), len(spans))
        for n, expected in enumerate((gate, down)):
            actual = torch.cat([pair[n] for pair in pairs])
            self.assertEqual(actual.device, torch.device(target))
            self.assertTrue(torch.equal(actual.cpu(), expected))

    def test_cpu_fallback(self):
        for prefetch in (False, True):
            self.check_reader("cpu", "cpu", prefetch, False)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_transfer_and_fast_paths(self):
        self.check_reader("cpu", "cuda:0", True, True)
        self.check_reader("cpu", "cuda:0", False, False)
        self.check_reader("cuda:0", "cuda:0", True, False)


if __name__ == "__main__":
    unittest.main()
