"""Optional bounded two-worker port of the original MAGI-2 dual-prefetch sampler.

Keep this separate from the upstream slab reader. Its slab cursor and pinned
buffers are owned by a single producer and cannot be shared between workers.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import islice

import torch

from .weights import BankReader


def ordered_prefetch(pool, stage, spans):
    """Keep two requests in flight, preserving the routing order on consumption."""
    source = iter(spans)
    pending = deque()
    try:
        for span in islice(source, 2):
            pending.append(pool.submit(stage, span))
        while pending:
            result = pending.popleft().result()
            for span in islice(source, 1):
                pending.append(pool.submit(stage, span))
            yield result
            del result
    finally:
        # A cancelled layer must not release its mmap while a worker reads it.
        for future in pending:
            future.cancel()
        for future in pending:
            if not future.cancelled():
                future.exception()  # wait without masking an earlier failure


class DualBankReader(BankReader):
    """Use two workers for independent pinned copies and one CUDA copy stream."""

    def __enter__(self):
        if self.stream is not None and not self._on_device:
            # Some parts can already be on the GPU via the model cache.
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="magi-dual")
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None

    @torch.inference_mode()
    def _stage(self, span):
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            batch = self._transfer(span)
            return batch, self.stream.record_event()

    def batches(self, spans):
        if self.pool is None:
            for span in spans:
                yield self._transfer(span)
            return
        consumer = torch.cuda.current_stream(self.device)
        with closing(ordered_prefetch(self.pool, self._stage, spans)) as batches:
            for batch, ready in batches:
                consumer.wait_event(ready)
                for group in batch:
                    for tensor in group:
                        tensor.record_stream(consumer)
                yield batch
                del batch
