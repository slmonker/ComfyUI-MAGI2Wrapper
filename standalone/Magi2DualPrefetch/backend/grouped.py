"""Grouped expert projections for single-device inference.

Inputs are already sorted by expert. The CUDA path uses a small table of row
tiles, so a busy expert never pads unrelated experts to its token count.
"""
import logging
from operator import index

import torch

log = logging.getLogger(__name__)

try:
    import triton
    import triton.language as tl
except (ImportError, OSError, RuntimeError):
    triton = None

_failed_devices = set()
_failed_swiglu = set()

if triton is not None:
    @triton.jit
    def _grouped_kernel(X, W, Y, Tiles,
                        N: tl.constexpr, K: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid = tl.program_id(0)
        tile = pid // (N // BN)
        col = pid % (N // BN) * BN + tl.arange(0, BN)
        start = tl.load(Tiles + tile * 3)
        end = tl.load(Tiles + tile * 3 + 1)
        expert = tl.load(Tiles + tile * 3 + 2)
        row = start + tl.arange(0, BM)
        kk = tl.arange(0, BK)
        base = W + expert * (N * K)
        acc = tl.zeros((BM, BN), tl.float32)
        for t in range(0, K // BK):
            a = tl.load(X + row[:, None] * K + (kk[None, :] + t * BK),
                        mask=row[:, None] < end, other=0.0)
            b = tl.load(base + col[:, None] * K + (kk[None, :] + t * BK))
            acc = tl.dot(a, tl.trans(b), acc)
        tl.store(Y + row[:, None] * N + col[None, :], acc, mask=row[:, None] < end)


    @triton.jit
    def _swiglu7_kernel(Pairs, Out, count, D: tl.constexpr, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        # Each source row is [gate | up]. Only gate has an unbounded lower tail.
        src = i + i // D * D
        gate = tl.load(Pairs + src, mask=i < count, other=0.0).to(tl.float32)
        up = tl.load(Pairs + src + D, mask=i < count, other=0.0).to(tl.float32)
        gate = tl.minimum(gate, 7.0)
        up = tl.clamp(up, -7.0, 7.0)
        v = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
        tl.store(Out + i, v, mask=i < count)


def swiglu7(pair, *, fast=True):
    """Apply MAGI-2's clamped SwiGLU in FP32, returning the input dtype."""
    if pair.ndim < 1 or not pair.shape[-1] or pair.shape[-1] % 2:
        raise ValueError("SwiGLU expects two equal projections along the last axis")
    if (fast and triton is not None and pair.is_cuda and pair.device not in _failed_swiglu
            and pair.dtype == torch.bfloat16 and pair.is_contiguous()
            and 0 < pair.numel() < 2**31 and not (torch.is_grad_enabled() and pair.requires_grad)
            and torch.cuda.get_device_capability(pair.device)[0] >= 8):
        try:
            d = pair.shape[-1] // 2
            with torch.cuda.device(pair.device):
                out = pair.new_empty((*pair.shape[:-1], d))
                _swiglu7_kernel[(triton.cdiv(out.numel(), 1024),)](
                    pair, out, out.numel(), d, 1024, num_warps=4)
            return out
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_swiglu.add(pair.device)
            log.warning("MAGI-2 Triton SwiGLU unavailable on %s, using PyTorch: %s", pair.device, exc)
    gate, up = pair.chunk(2, dim=-1)
    gate, up = gate.float().clamp(max=7.0), up.float().clamp(-7.0, 7.0)
    return (gate * torch.sigmoid(1.702 * gate) * (up + 1)).to(pair.dtype)


class _Groups:
    """One routed row batch. Share its tile map across gate/up and down."""

    def __init__(self, counts):
        self.counts = tuple(index(n) for n in counts)
        if any(n < 0 for n in self.counts):
            raise ValueError("Expert row counts cannot be negative")
        self.rows = sum(self.counts)
        self.bm = 32 if self.rows <= len(self.counts) * 32 else 64
        self.table = self.stream = None

    def device_table(self, device):
        # Keep the table local to this batch and stream. Portable execution
        # never builds a table or allocates pinned host memory.
        stream = torch.cuda.current_stream(device)
        if self.table is None or self.stream != stream:
            tiles, offset = [], 0
            for i, count in enumerate(self.counts):
                end = offset + count
                tiles.extend((start, end, i) for start in range(offset, end, self.bm))
                offset = end
            tab = torch.tensor(tiles, dtype=torch.int32, device="cpu", pin_memory=True)
            self.table = tab.to(device, non_blocking=True)
            self.stream = stream
        return self.table


def prepare_groups(counts):
    """Prepare a reusable per-batch grouping from a CPU list of row counts."""
    return counts if isinstance(counts, _Groups) else _Groups(counts)


def _fast(x, w, groups):
    _, n, k = w.shape
    bn, bk = 128, 64
    with torch.cuda.device(x.device):
        tab = groups.device_table(x.device)
        out = x.new_empty((x.shape[0], n))
        _grouped_kernel[(len(tab) * (n // bn),)](
            x, w, out, tab, n, k, groups.bm, bn, bk, num_warps=4, num_stages=3)
    return out


def _portable(x, w, counts):
    # Avoid a second output-sized allocation for cat().
    out = x.new_empty((x.shape[0], w.shape[1]))
    start = 0
    for i, count in enumerate(counts):
        if count:
            end = start + count
            torch.mm(x[start:end], w[i].T, out=out[start:end])
            start = end
    return out


def grouped_mm(x, w, counts, *, fast=True):
    """Apply [E,N,K] expert weights to consecutive groups of [M,K] tokens.

    counts is a CPU sequence of E row counts or prepare_groups output. Fast mode
    accelerates aligned BF16 inference on supported CUDA cards. Other devices
    use one PyTorch matmul per nonempty expert.
    """
    if x.ndim != 2 or w.ndim != 3 or x.shape[1] != w.shape[2]:
        raise ValueError(f"Expected x[M,K] and w[E,N,K], got {x.shape} and {w.shape}")
    if x.device != w.device or x.dtype != w.dtype:
        raise ValueError("Inputs and weights must share a dtype and device")
    groups = prepare_groups(counts)
    counts = groups.counts
    if len(counts) != w.shape[0] or groups.rows != x.shape[0]:
        raise ValueError("Expected one nonnegative count per expert summing to the number of input rows")
    if torch.is_grad_enabled() and (x.requires_grad or w.requires_grad) and counts:
        return torch.cat([torch.nn.functional.linear(a, b) for a, b in zip(x.split(counts), w)])
    _, n, k = w.shape
    if (fast and triton is not None and x.is_cuda and x.device not in _failed_devices
            and x.dtype == torch.bfloat16 and x.is_contiguous() and w.is_contiguous()
            and x.numel() and n and n % 128 == 0 and k % 64 == 0
            and max(x.numel(), w.numel(), x.shape[0] * n) < 2**31
            and torch.cuda.get_device_capability(x.device)[0] >= 8):
        try:
            return _fast(x, w, groups)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            _failed_devices.add(x.device)
            log.warning("MAGI-2 Triton expert projection unavailable on %s, using PyTorch: %s", x.device, exc)
    return _portable(x, w, counts)
