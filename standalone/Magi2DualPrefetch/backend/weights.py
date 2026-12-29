# Local change: two bounded prefetch workers and GPU cache shortcut.
"""Read contiguous tiles of one MAGI-2 safetensors shard at a time."""
from __future__ import annotations

import json
import logging
from collections import deque
from itertools import islice
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open

from .unpack import fast_unpack


@dataclass(frozen=True)
class Swap:
    experts_per_batch: int = 16
    token_chunk: int = 512
    prefetch: bool = True
    fast_grouped_mm: bool = True
    ram_cache_gb: int = 0
    vram_cache_gb: int = 0

    def __post_init__(self):
        if min(self.ram_cache_gb, self.vram_cache_gb) < 0:
            raise ValueError("Cache sizes cannot be negative")
        if not 1 <= self.experts_per_batch <= 128 or self.token_chunk < 1:
            raise ValueError("Invalid expert batch or token chunk size")


def inspect_checkpoint(root, layers=40):
    """Validate all file references up front without reading tensor payloads."""
    root = Path(root)
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        raise FileNotFoundError(f"Missing {index}. Download a complete MAGI-2 model folder.")
    keys = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    files = []
    for i in range(-1, layers):
        prefix = "block.layers.%d." % i
        names = {path for k, path in keys.items() if k.startswith(
            ("pre_adapter.", "post_adapter.") if i == -1 else prefix)}
        if len(names) != 1:
            raise ValueError(f"Expected one shard for {'adapters' if i < 0 else prefix}, found {len(names)}")
        name, = names
        if not name.endswith(".safetensors") or Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError(f"Invalid MAGI-2 shard filename {name}")
        file = root / name
        if not file.is_file():
            raise FileNotFoundError(f"Incomplete MAGI-2 download, missing {file}")
        # A partial download should fail before Qwen or a denoising pass runs.
        with safe_open(file, framework="pt", device="cpu") as f:
            if set(f.keys()) != {k for k, v in keys.items() if v == name}:
                raise ValueError(f"Shard and index disagree for {name}")
        files.append(file)
    return files


@lru_cache(maxsize=8)
def _hadamard(device, dtype):
    h = 1 - 2 * torch.eye(4, device="cpu").flip(1)
    h = torch.kron(h, h)
    return (torch.kron(h, h) / 16).to(device=device, dtype=dtype)


def rotate(x):
    """ConvRot is orthogonal. Rotate the much smaller input instead of the weights."""
    return torch.mm(x.reshape(-1, 256), _hadamard(x.device, x.dtype)).view_as(x)


@lru_cache(maxsize=8)
def _levels(device):
    mag = (0., .5, 1., 1.5, 2., 3., 4., 6.)
    return torch.tensor(mag + tuple(-v for v in mag), device=device, dtype=torch.float32)


AUX = {
    "int8_tensorwise": ("weight_scale",),
    "convrot_w4a4": ("weight_scale",),
    "asym_w4a8_int8": ("weight_s_rel", "weight_s_channel", "weight_codebook"),
    "nvfp4": ("weight_scale", "weight_scale_2"),
    "bf16": (),
}


def unpack(fmt, data):
    """Return dense BF16 in the stored basis. Expert dimensions are preserved."""
    q, *aux = data
    if fmt == "bf16":
        return q
    fused = fast_unpack(fmt, data)
    if fused is not None:
        return fused
    if fmt == "int8_tensorwise":
        return (q.float() * aux[0]).bfloat16()
    if fmt == "convrot_w4a4":
        v = torch.stack(((q << 4) >> 4, q >> 4), -1).flatten(-2)
        return v.float().mul_(aux[0].unsqueeze(-1)).bfloat16()
    if fmt == "nvfp4":
        tiles, scale = aux
        rows, cols = tiles.shape[-2:]
        s = tiles.view(torch.uint8).reshape(-1, rows // 128, cols // 4, 32, 4, 4)
        s = s.permute(0, 1, 4, 3, 2, 5).reshape(-1, rows, cols).view(torch.float8_e4m3fn)
        s = s.float().mul_(scale.reshape(-1, 1, 1))
        codes = torch.stack((q >> 4, q & 15), -1)
        v = torch.nn.functional.embedding(codes.int(), _levels(q.device)[:, None])
        return v.view(*s.shape, 16).mul_(s[..., None]).reshape(*q.shape[:-1], -1).bfloat16()
    if fmt == "asym_w4a8_int8":
        relative, channel, lut = aux
        codes = torch.stack((q & 15, (q >> 4) & 15), -1)
        v = torch.nn.functional.embedding(codes.int(), lut[:, None]).view(*relative.shape, 16)
        v.mul_(relative.float()[..., None]).round_().clamp_(-127, 127)
        return v.flatten(-2).mul_(channel[..., None]).bfloat16()
    raise ValueError(f"Unsupported MAGI-2 format {fmt}")


class HostCache:
    """Hold packed tensors across steps in optional VRAM and host memory budgets.

    Use a fixed set of weights, as rotating LRU caches have no hits with
    repeated sequential passes over a model larger than host RAM.
    """
    def __init__(self, budget_gb, vram_gb=0, device="cpu"):
        self.remaining = int(budget_gb * 1024**3)
        self.device = torch.device(device)
        self.vram_remaining = 0
        if vram_gb and self.device.type == "cuda":
            free, total = torch.cuda.mem_get_info(self.device)
            fraction = getattr(torch.cuda, "get_per_process_memory_fraction", lambda d: 1.0)(self.device)
            headroom = min(free + torch.cuda.memory_reserved(self.device), total * fraction)
            headroom -= torch.cuda.memory_allocated(self.device) + 8 * 1024**3
            self.vram_remaining = int(max(0, min(vram_gb * 1024**3, headroom)))
        self.tensors = {}
        self.frozen = False

    def get(self, handle, key):
        if key in self.tensors:
            return self.tensors[key]
        value = handle.get_tensor(key)
        if self.frozen or value.nbytes < 1024**2:
            return value
        if value.nbytes <= self.vram_remaining:
            try:
                self.tensors[key] = value.to(self.device)
                self.vram_remaining -= value.nbytes
                return self.tensors[key]
            except torch.cuda.OutOfMemoryError:
                self.vram_remaining = 0
                logging.getLogger(__name__).warning("Stopping MAGI-2 VRAM cache growth")
        if value.nbytes > self.remaining:
            return value
        import psutil
        free = psutil.virtual_memory().available
        # The user sets an upper bound. Leave working space for the OS, file
        # cache, transient pinned batches, and other running applications.
        if free < value.nbytes + 8 * 1024**3:
            logging.getLogger(__name__).warning("Stopping MAGI-2 host cache growth to preserve free RAM")
            self.frozen = True
            return value
        self.tensors[key] = value.clone()
        self.remaining -= value.nbytes
        return self.tensors[key]


class Matrix:
    """Readers refer to a live CPU memory map. Slices select rows or whole experts."""
    def __init__(self, handle, key, shape, cache=None):
        self.shape = tuple(shape)
        self.bank = len(shape) == 3
        prefix = key if self.bank else key.removesuffix(".weight")
        meta = prefix + ".comfy_quant"
        if meta in handle.keys():
            cfg = json.loads(bytes(handle.get_tensor(meta).tolist()))
            self.fmt = cfg["format"]
            if self.fmt not in AUX or cfg.get("convrot_groupsize", 256) != 256:
                raise ValueError(f"Unknown MAGI-2 quantization for {key}: {cfg}")
            if self.bank and cfg["num_experts"] != shape[0]:
                raise ValueError(f"Incorrect expert count in {key}")
            names = [prefix + "." + s for s in ("weight", *AUX[self.fmt])]
        else:
            self.fmt = "bf16"
            names = [key]
        self.parts = [cache.get(handle, name) if cache else handle.get_tensor(name) for name in names]
        packed = self.fmt in ("nvfp4", "convrot_w4a4", "asym_w4a8_int8")
        expected = (*self.shape[:-1], self.shape[-1] // (2 if packed else 1))
        if tuple(self.parts[0].shape) != expected:
            raise ValueError(f"Incorrect shape in {key}: expected {expected}")
        self.rotated = self.fmt in ("convrot_w4a4", "int8_tensorwise", "asym_w4a8_int8")

    def read(self, begin, end, pin=False):
        result = []
        for i, t in enumerate(self.parts):
            shared = (self.fmt == "asym_w4a8_int8" and i == 3) or (
                self.fmt == "nvfp4" and i == 2 and not self.bank)
            part = t if shared else t[begin:end]
            result.append(part.pin_memory() if pin and part.device.type == "cpu" else part)
        return result

    def materialize(self, start, end, device):
        # Bound peak scratch for the large dense GLUs. All projection widths
        # and modality boundaries in MAGI-2 align with the NVFP4 scale tiles.
        k = self.shape[-1]
        rows = max(128, (16 * 1024**2 // k // 128) * 128)
        out = torch.empty((end - start, k), device=device, dtype=torch.bfloat16)
        for pos in range(start, end, rows):
            stop = min(end, pos + rows)
            data = [v.to(device) for v in self.read(pos, stop)]
            out[pos-start:stop-start].copy_(unpack(self.fmt, data))
        return out

    def apply(self, x, start, end):
        w = self.materialize(start, end, x.device)
        return torch.nn.functional.linear(rotate(x) if self.rotated else x, w)


@lru_cache(maxsize=8)
def _copy_stream(device):
    # Reuse the same CUDA allocator pool for all heads, layers and steps.
    return torch.cuda.Stream(device=device)


class BankReader:
    """Pipeline file reads, host-to-device transfer and expert execution.

    The producer owns one copy stream for the layer. The main thread waits
    only for the current batch, and records the consuming stream so CUDA's
    allocator cannot reuse a buffer before the GEMM input has been decoded.
    """
    def __init__(self, gate, down, device, prefetch):
        self.gate, self.down = gate, down
        self.device = torch.device(device)
        self.stream = _copy_stream(self.device) if (
            prefetch and self.device.type == "cuda") else None
        self.pool = None

    def __enter__(self):
        if self.stream is not None:
            # Cached GPU banks need neither a host worker nor a cross-stream handoff.
            if all(t.is_cuda for bank in (self.gate, self.down) for t in bank.parts):
                return self
            # Ensure any GPU-resident cache entries are ready before staging.
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="magi-read")
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def _transfer(self, span):
        a, b = span
        pin = self.stream is not None
        return tuple([t.to(self.device, non_blocking=pin) for t in bank.read(a, b, pin)]
                     for bank in (self.gate, self.down))

    @torch.inference_mode()
    def _stage(self, span):
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            data = self._transfer(span)
            return data, self.stream.record_event()

    def batches(self, spans):
        if not spans:
            return
        if self.pool is None:
            for span in spans:
                yield self._transfer(span)
            return
        consumer = torch.cuda.current_stream(self.device)
        # Two independent page-in / pin workers. Keep a single copy stream.
        # Consume in routing order, even when the second read completes first.
        source = iter(spans)
        pending = deque(self.pool.submit(self._stage, span) for span in islice(source, 2))
        try:
            while pending:
                batch, ready = pending.popleft().result()
                span = next(source, None)
                if span is not None:
                    pending.append(self.pool.submit(self._stage, span))
                consumer.wait_event(ready)
                for group in batch:
                    for t in group:
                        t.record_stream(consumer)
                yield batch
                del batch
        finally:
            for future in pending:
                future.cancel()
