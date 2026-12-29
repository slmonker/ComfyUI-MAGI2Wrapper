"""Read contiguous tiles of one MAGI-2 safetensors shard at a time."""
from __future__ import annotations

import ctypes
import errno
import json
import logging
import math
import os
import struct
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open

from .unpack import fast_unpack

_GIB = 1024**3
_MIN_CACHE_BYTES = 1024**2
_WARM_CHUNK_BYTES = 4 * 1024**2
_WARM_LOOKAHEAD_CHUNKS = 4
_MIN_WARM_BYTES = 64 * 1024**2
_WARM_RESERVE_BYTES = 2 * _GIB
_EVICT_RESERVE_BYTES = 4 * _GIB


def _container_available(root=Path("/sys/fs/cgroup"), *, for_readahead=False):
    """Bound cache growth by the pod's memory limit, including reclaimable cache."""
    if not root.is_dir():
        return None
    try:
        # Docker with a private cgroup namespace exposes this process's limits
        # at the mount root. Honour v1 mounts on older Linux hosts as well.
        if (root / "memory.max").is_file():
            limit = (root / "memory.max").read_text().strip()
            if limit == "max":
                return None
            used = int((root / "memory.current").read_text())
            reclaimable = "inactive_file"
        else:
            root = root / "memory"
            limit = (root / "memory.limit_in_bytes").read_text()
            used = int((root / "memory.usage_in_bytes").read_text())
            reclaimable = "total_inactive_file"
        stats = dict(row.split() for row in (root / "memory.stat").read_text().splitlines())
        file_bytes = int(stats.get(reclaimable, 0))
        # Only the read-ahead budget subtracts the current shard explicitly.
        # Its pages can already have moved from inactive to active on first use.
        if for_readahead:
            file_bytes += int(stats.get(reclaimable.replace("inactive", "active"), 0))
        return max(0, int(limit) - used + min(used, file_bytes))
    except (OSError, ValueError):
        return None


def _available_ram(*, for_readahead=False):
    import psutil
    available = psutil.virtual_memory().available
    pod = _container_available(for_readahead=for_readahead)
    return min(available, pod) if pod is not None else available


def _readahead_capacity():
    return _available_ram(for_readahead=True)


def supports_readahead():
    # Keep ordinary expert prefetch on every platform. The extra disk readers
    # depend on Linux file-cache accounting and eviction hints.
    return sys.platform.startswith("linux") and hasattr(os, "posix_fadvise")


def _load_libc_io():
    """Return (pread_fn, memcpy_fn) for GIL-releasing host staging without OpenMP contention."""
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        return None, None
    try:
        if sys.platform == "win32":
            mc = ctypes.cdll.msvcrt.memcpy
            mc.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            mc.restype = ctypes.c_void_p
            return None, mc
        libc = ctypes.CDLL(None, use_errno=True)
        mc = getattr(libc, "memcpy", None)
        if mc is not None:
            mc.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
            mc.restype = ctypes.c_void_p
        pr = getattr(libc, "pread", None)
        if pr is not None:
            pr.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
            pr.restype = ctypes.c_ssize_t
        return pr, mc
    except OSError:
        return None, None


_LIBC_PREAD, _LIBC_MEMCPY = _load_libc_io()
_PARALLEL_COPY_MIN_BYTES = 2 * 1024**2


def _cgroup_cpu_quota(root=Path("/sys/fs/cgroup")):
    """Return effective CPU ceiling from Linux cgroup v2/v1 quota, or None if uncapped."""
    if not root.is_dir():
        return None
    try:
        v2 = root / "cpu.max"
        if v2.is_file():
            parts = v2.read_text().split()
            if len(parts) >= 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    return max(1, math.ceil(quota / period))
            return None
        q_file = root / "cpu" / "cpu.cfs_quota_us"
        p_file = root / "cpu" / "cpu.cfs_period_us"
        if q_file.is_file() and p_file.is_file():
            quota = int(q_file.read_text().strip())
            period = int(p_file.read_text().strip())
            if quota > 0 and period > 0:
                return max(1, math.ceil(quota / period))
    except (OSError, ValueError):
        pass
    return None


def _effective_cpu_count():
    """Return usable CPU count respecting both affinity masks and Linux cgroup CPU quotas."""
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1
    quota = _cgroup_cpu_quota()
    if quota is not None:
        cores = min(cores, quota)
    return max(1, int(cores))


def _staging_copy_workers():
    """Bound host-to-pinned copy threads to avoid OpenMP/cgroup CFS throttling."""
    return max(1, min(6, _effective_cpu_count() // 2 or 1))


def _pread_exact(fd, dst_ptr, nbytes, offset):
    done = 0
    while done < nbytes:
        r = _LIBC_PREAD(fd, dst_ptr + done, nbytes - done, offset + done)
        if r > 0:
            done += r
        elif r < 0 and ctypes.get_errno() == errno.EINTR:
            continue
        else:
            raise OSError(ctypes.get_errno() or errno.EIO, "Short or failed pread")


def readahead_workers(device, cache):
    """Choose sequential read streams from effective CPU cores and available memory."""
    cores = _effective_cpu_count()
    if cores < 4:
        return 1
    ram, vram = cache.used_gib() if cache else (0, 0)
    total_ram = _readahead_capacity() / _GIB + ram
    if cores >= 16 and _cuda_headroom(device) / _GIB + vram >= 48 and total_ram >= 128:
        return 8
    if cores >= 8 and total_ram >= 40:
        return 6
    if cores >= 4 and total_ram >= 20:
        return 4
    return 2


def _host_headroom():
    # Leave space for the OS, file cache, transient pinned batches and other apps.
    return max(0, _available_ram() - 8 * _GIB)


def _canonical_device(device):
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return target


def _cuda_headroom(device):
    """Usable free CUDA bytes respecting any active per-process allocator cap."""
    device = torch.device(device)
    if device.type != "cuda":
        return 0
    free, total = torch.cuda.mem_get_info(device)
    fraction = getattr(torch.cuda, "get_per_process_memory_fraction", lambda d: 1.0)(device)
    headroom = min(free + torch.cuda.memory_reserved(device), total * fraction)
    return int(max(0, headroom - torch.cuda.memory_allocated(device)))


@dataclass(frozen=True)
class Swap:
    experts_per_batch: int = 16
    token_chunk: int = 512
    prefetch: bool = True
    fast_grouped_mm: bool = True
    ram_cache_gb: float = 0
    vram_cache_gb: float = 0
    dual_prefetch: bool = False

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
        self.remaining = int(budget_gb * _GIB)
        self.device = torch.device(device)
        self.vram_remaining = 0
        if vram_gb and self.device.type == "cuda":
            headroom = _cuda_headroom(self.device) - 8 * _GIB
            self.vram_remaining = int(max(0, min(vram_gb * _GIB, headroom)))
        self.tensors = {}
        self.frozen = False
        self.ram_used = self.vram_used = 0

    def limits_gib(self):
        """Effective startup budgets. Host headroom is also checked on every insertion."""
        ram = min(self.remaining, _host_headroom()) if self.remaining else 0
        return ram / _GIB, self.vram_remaining / _GIB

    def used_gib(self):
        # A safety stop can zero a remaining budget without using it.
        return self.ram_used / _GIB, self.vram_used / _GIB

    def get(self, handle, key):
        if key in self.tensors:
            return self.tensors[key]
        value = handle.get_tensor(key)
        if self.frozen or value.nbytes < _MIN_CACHE_BYTES:
            return value
        if value.nbytes <= self.vram_remaining:
            try:
                self.tensors[key] = value.to(self.device)
                self.vram_remaining -= value.nbytes
                self.vram_used += value.nbytes
                return self.tensors[key]
            except torch.cuda.OutOfMemoryError:
                self.vram_remaining = 0
                logging.getLogger(__name__).warning("Stopping MAGI-2 VRAM cache growth")
        if value.nbytes > self.remaining:
            return value
        if _host_headroom() < value.nbytes:
            logging.getLogger(__name__).warning("Stopping MAGI-2 host cache growth to preserve free RAM")
            # A later, smaller tensor can still fit in the GPU cache.
            self.remaining = 0
            self.frozen = self.vram_remaining < _MIN_CACHE_BYTES
            return value
        if isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.is_contiguous() and _LIBC_MEMCPY is not None and value.nbytes >= _PARALLEL_COPY_MIN_BYTES:
            dst = torch.empty_like(value)
            nw = _staging_copy_workers()
            if nw > 1:
                nb = value.nbytes
                ch = ((nb + nw - 1) // nw + 4095) & ~4095
                src_ptr, dst_ptr = value.data_ptr(), dst.data_ptr()
                with ThreadPoolExecutor(max_workers=nw, thread_name_prefix="magi-cache") as pool:
                    futs = []
                    o = 0
                    while o < nb:
                        sz = min(ch, nb - o)
                        futs.append(pool.submit(_LIBC_MEMCPY, dst_ptr + o, src_ptr + o, sz))
                        o += sz
                    for fut in futs:
                        fut.result()
            else:
                _LIBC_MEMCPY(dst.data_ptr(), value.data_ptr(), value.nbytes)
            self.tensors[key] = dst
        else:
            self.tensors[key] = value.clone()
        self.remaining -= value.nbytes
        self.ram_used += value.nbytes
        return self.tensors[key]


@lru_cache(maxsize=64)
def _tensor_offsets(path_str, size, mtime_ns):
    """Cached safetensors key -> (abs_start, abs_end) map for direct pread staging."""
    try:
        with open(path_str, "rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                return None
            header_len, = struct.unpack("<Q", raw_len)
            if header_len > min(size - 8, 100_000_000):
                return None
            header = json.loads(f.read(header_len).decode("utf-8"))
    except (OSError, ValueError, struct.error):
        return None
    if not isinstance(header, dict):
        return None
    base = 8 + header_len
    out = {}
    for k, info in header.items():
        if k == "__metadata__" or not isinstance(info, dict):
            continue
        offs = info.get("data_offsets")
        if offs and len(offs) == 2:
            a, b = base + int(offs[0]), base + int(offs[1])
            if 0 <= a <= b <= size:
                out[k] = (a, b)
    return out


class Matrix:
    """Readers refer to a live CPU memory map. Slices select rows or whole experts."""
    def __init__(self, handle, key, shape, cache=None, *, source=None):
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
        self._file_parts = None
        if source is not None and self.bank and _LIBC_PREAD is not None:
            path = Path(source)
            try:
                st = path.stat()
                offsets = _tensor_offsets(str(path), st.st_size, st.st_mtime_ns)
            except OSError:
                offsets = None
            if offsets:
                cached = cache.tensors if cache is not None else ()
                specs = []
                any_file = False
                for i, (name, t) in enumerate(zip(names, self.parts)):
                    shared = self.fmt == "asym_w4a8_int8" and i == 3
                    if (name not in cached and isinstance(t, torch.Tensor)
                            and t.device.type == "cpu" and t.is_contiguous() and t.nbytes
                            and name in offsets):
                        a, b = offsets[name]
                        if b - a == t.nbytes and (shared or (t.shape[0] > 0 and t.nbytes % t.shape[0] == 0)):
                            row_bytes = 0 if shared else t.nbytes // t.shape[0]
                            specs.append((str(path), a, row_bytes, shared))
                            any_file = True
                            continue
                    specs.append(None)
                if any_file:
                    self._file_parts = tuple(specs)

    def read_file_specs(self, begin, end):
        """Return per-part (path_str, abs_offset, nbytes) for uncached file-backed slices, or None."""
        if self._file_parts is None:
            return None
        out = []
        for spec, t in zip(self._file_parts, self.parts):
            if spec is None:
                out.append(None)
            else:
                path_str, base_off, row_bytes, shared = spec
                if shared:
                    out.append((path_str, base_off, t.nbytes))
                else:
                    out.append((path_str, base_off + begin * row_bytes, (end - begin) * row_bytes))
        return out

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
        if end - start <= rows:
            data = [v.to(device) for v in self.read(start, end)]
            return unpack(self.fmt, data)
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


def evict_file(path):
    """Best-effort hint to drop a consumed shard from the OS page cache."""
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        return
    try:
        with open(path, "rb") as f:
            fadvise(f.fileno(), 0, 0, dontneed)
    except OSError:
        pass


def _tensor_ranges(path, size):
    """Absolute safetensors payload offsets for optional page-cache hints."""
    try:
        with open(path, "rb") as f:
            length, = struct.unpack("<Q", f.read(8))
            if length > min(size - 8, 100_000_000):
                return None
            header = json.loads(f.read(length).decode("utf-8"))
    except (OSError, ValueError, struct.error):
        return None
    if not isinstance(header, dict):
        return None
    base = 8 + length
    spans = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        offsets = info.get("data_offsets") if isinstance(info, dict) else None
        if not (isinstance(offsets, list) and len(offsets) == 2 and
                all(isinstance(n, int) for n in offsets) and 0 <= offsets[0] <= offsets[1] <= size - base):
            return None
        if offsets[0] != offsets[1]:
            spans[key] = (base + offsets[0], base + offsets[1])
    return spans


def uncached_file_ranges(path, cached_keys=None, *, min_gap=None, min_bytes=None):
    """Return merged [start, end) byte intervals of tensors in path not present in cached_keys."""
    if min_gap is None:
        min_gap = _WARM_CHUNK_BYTES
    if min_bytes is None:
        min_bytes = _MIN_WARM_BYTES
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError:
        return []
    if size < min_bytes:
        return []
    if not cached_keys:
        return [(0, size)]
    offsets = _tensor_ranges(path, size)
    if offsets is None:
        return [(0, size)]
    spans = [span for name, span in offsets.items() if name not in cached_keys]
    # Check raw uncached payload before gap merging so small non-cached params
    # straddling cached matrices never trigger warming of a cached shard.
    if sum(b - a for a, b in spans) < min_bytes:
        return []
    return _merge_ranges(spans, min_gap)


def _merge_ranges(ranges, min_gap=0):
    """Coalesce overlapping or adjacent [start, end) byte intervals."""
    clean = sorted((a, b) for a, b in ranges if b > a)
    if not clean:
        return []
    merged = [clean[0]]
    for a, b in clean[1:]:
        pa, pb = merged[-1]
        if a <= pb + min_gap:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def _intersect_ranges(ranges, mask):
    """Return sorted byte intervals present in both sorted interval lists."""
    out = []
    i = j = 0
    while i < len(ranges) and j < len(mask):
        a1, b1 = ranges[i]
        a2, b2 = mask[j]
        lo = max(a1, a2)
        hi = min(b1, b2)
        if hi > lo:
            out.append((lo, hi))
        if b1 <= b2:
            i += 1
        else:
            j += 1
    return out


def _subtract_ranges(ranges, cut):
    """Return sorted byte intervals in ranges with all intervals in cut removed."""
    if not cut:
        return list(ranges)
    out = []
    j = 0
    for a, b in ranges:
        cur = a
        while j < len(cut) and cut[j][1] <= cur:
            j += 1
        k = j
        while k < len(cut) and cut[k][0] < b:
            ca, cb = cut[k]
            if ca > cur:
                out.append((cur, ca))
            cur = max(cur, cb)
            if cur >= b:
                break
            k += 1
        if cur < b:
            out.append((cur, b))
    return out


def _slice_ranges(ranges, limit):
    """Split ordered byte ranges into (prefix up to limit bytes, remaining suffix)."""
    taken = []
    rest = []
    remain = max(0, int(limit))
    for a, b in ranges:
        span = b - a
        if span <= 0:
            continue
        if remain <= 0:
            rest.append((a, b))
        elif span <= remain:
            taken.append((a, b))
            remain -= span
        else:
            mid = a + remain
            taken.append((a, mid))
            rest.append((mid, b))
            remain = 0
    return taken, rest


def _partition_ranges(ranges, parts):
    """Partition non-empty ranges evenly into parts contiguous sub-lists."""
    total = sum(b - a for a, b in ranges)
    if total <= 0:
        return []
    parts = max(1, int(parts))
    if parts == 1:
        return [list(ranges)]
    out = []
    idx = 0
    pos = ranges[0][0]
    for p in range(parts):
        want = total * (p + 1) // parts - total * p // parts
        bucket = []
        while want > 0 and idx < len(ranges):
            a, b = ranges[idx]
            start = max(a, pos)
            take = min(b - start, want)
            if take > 0:
                bucket.append((start, start + take))
                want -= take
                pos = start + take
            if pos >= b:
                idx += 1
                pos = ranges[idx][0] if idx < len(ranges) else pos
        out.append(bucket)
    return out


@lru_cache(maxsize=64)
def _shard_layout(path_str, size, mtime_ns):
    """Cached safetensors tensor offsets for access-order MoE shard warming."""
    spans = _tensor_ranges(path_str, size)
    if not spans:
        return None
    gate_w = down_w = None
    gate_aux = []
    down_aux = []
    post_spans = []
    for key, (a, b) in spans.items():
        if key.endswith((".W_gate_up.weight", ".W_gate_up")):
            gate_w = (a, b)
        elif key.endswith((".W_down.weight", ".W_down")):
            down_w = (a, b)
        elif ".W_gate_up." in key and not key.endswith((".comfy_quant", ".weight_codebook", ".weight_scale_2")):
            gate_aux.append((a, b))
        elif ".W_down." in key and not key.endswith((".comfy_quant", ".weight_codebook", ".weight_scale_2")):
            down_aux.append((a, b))
        elif ".mlp.merge_linear" in key or ".mlp.shared_" in key or ".mlp.modality_" in key:
            post_spans.append((a, b))
    if gate_w is None or down_w is None:
        return None
    return gate_w, down_w, tuple(sorted(gate_aux)), tuple(sorted(down_aux)), tuple(_merge_ranges(post_spans))


def _order_shard_ranges(path, ranges, chunk_bytes):
    """Order uncached MoE shard ranges to match run_layer's paired expert access.

    MAGI-2 safetensors shards store W_down and W_gate_up as separate multi-GiB
    tensors, while BankReader consumes matching expert slices from both in
    lockstep. Interleaving synchronized stripes of W_gate_up, W_down and their
    scales ensures that even a partially warmed shard serves both banks hot from
    expert 0 onward instead of stalling on cold mmap faults in the second bank.
    """
    if not ranges:
        return []
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return list(ranges)
    layout = _shard_layout(str(path), st.st_size, st.st_mtime_ns)
    if layout is None:
        return list(ranges)
    gate_w, down_w, gate_aux, down_aux, post_mask = layout
    sorted_ranges = _merge_ranges(ranges)
    gate_r = _intersect_ranges(sorted_ranges, [gate_w])
    down_r = _intersect_ranges(sorted_ranges, [down_w])
    min_bank = max(1, 2 * int(chunk_bytes))
    if (sum(b - a for a, b in gate_r) < min_bank
            or sum(b - a for a, b in down_r) < min_bank):
        return list(ranges)
    banks = [gate_r, down_r]
    for aux in (*gate_aux, *down_aux):
        aux_r = _intersect_ranges(sorted_ranges, [aux])
        if sum(b - a for a, b in aux_r) >= int(chunk_bytes):
            banks.append(aux_r)
    bank_mask = _merge_ranges([span for bank in banks for span in bank])
    other = _subtract_ranges(sorted_ranges, bank_mask)
    post_ranges = _intersect_ranges(other, post_mask)
    pre_ranges = _subtract_ranges(other, post_mask)

    bank_total = sum(b - a for bank in banks for a, b in bank)
    stripe_bytes = max(1, 32 * int(chunk_bytes))
    stripes = max(1, min(64, bank_total // stripe_bytes))
    if stripes < 2:
        return pre_ranges + [span for bank in banks for span in bank] + post_ranges

    bank_parts = [_partition_ranges(bank, stripes) for bank in banks]
    ordered = list(pre_ranges)
    for s in range(stripes):
        for parts in bank_parts:
            ordered.extend(parts[s])
    ordered.extend(post_ranges)
    return ordered


def _split_ranges(ranges, parts, limit):
    """Truncate merged byte ranges to limit bytes and partition evenly across parts."""
    clipped, _ = _slice_ranges(ranges, limit)
    total = sum(b - a for a, b in clipped)
    if total <= 0:
        return []
    if parts <= 1 or total < 2 * _WARM_CHUNK_BYTES:
        return [clipped]
    return [bucket for bucket in _partition_ranges(clipped, parts) if bucket]


@dataclass
class _ActiveWarm:
    path: Path
    cancel: threading.Event
    futures: list
    remaining: int
    hold_queued: bool = False


class ShardWarmer:
    """Read ahead into the OS page cache using one 4 MiB buffer per worker."""
    def __init__(self, enabled, *, workers=2, chunk_bytes=_WARM_CHUNK_BYTES,
                 reserve_bytes=_WARM_RESERVE_BYTES, min_bytes=_MIN_WARM_BYTES,
                 available_fn=_readahead_capacity):
        self.enabled = bool(enabled)
        self.workers = max(1, int(workers))
        self.chunk_bytes = int(chunk_bytes)
        self.reserve_bytes = int(reserve_bytes)
        self.min_bytes = int(min_bytes)
        self._available_fn = available_fn
        self._pool = None
        self._evict_pool = None
        self._lock = threading.Lock()
        self._local = threading.local()
        self._closed = False
        self._active = None    # _ActiveWarm
        self._queued = None    # (path, ranges, current_bytes)
        self._deferred = None  # (path, ordered_ranges, warmed_bytes, ready)

    def __enter__(self):
        if self.enabled:
            self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="magi-warm")
            self._evict_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi-evict")
        return self

    def __exit__(self, *exc):
        with self._lock:
            self._closed = True
            self._queued = None
            self._deferred = None
            active = self._active
        if active is not None:
            active.cancel.set()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        if self._evict_pool is not None:
            self._evict_pool.shutdown(wait=True, cancel_futures=False)
            self._evict_pool = None
        with self._lock:
            self._active = None
        self._local = threading.local()

    def _read_worker(self, active, blocks, cursor, job_lock):
        buf = getattr(self._local, "buf", None)
        if buf is None or len(buf) != self.chunk_bytes:
            buf = memoryview(bytearray(self.chunk_bytes))
            self._local.buf = buf
        fadvise = getattr(os, "posix_fadvise", None)
        willneed = getattr(os, "POSIX_FADV_WILLNEED", None)
        sequential = getattr(os, "POSIX_FADV_SEQUENTIAL", None)
        lookahead = _WARM_LOOKAHEAD_CHUNKS * self.chunk_bytes
        try:
            with open(active.path, "rb", buffering=0) as f:
                fd = f.fileno()
                if fadvise is not None and sequential is not None:
                    try:
                        fadvise(fd, 0, 0, sequential)
                    except OSError:
                        pass
                can_advise = fadvise is not None and willneed is not None
                file_pos = 0
                while not active.cancel.is_set():
                    with job_lock:
                        idx = cursor[0]
                        if idx >= len(blocks):
                            break
                        cursor[0] = idx + 1
                    for a, b in blocks[idx]:
                        if active.cancel.is_set():
                            break
                        if a != file_pos:
                            f.seek(a)
                            file_pos = a
                        pos = a
                        advise_end = a
                        while pos < b and not active.cancel.is_set():
                            if can_advise:
                                target = min(b, pos + lookahead)
                                if target > advise_end:
                                    try:
                                        fadvise(fd, advise_end, target - advise_end, willneed)
                                    except OSError:
                                        can_advise = False
                                    advise_end = target
                            take = min(self.chunk_bytes, b - pos)
                            n = f.readinto(buf[:take])
                            if not n:
                                break
                            pos += n
                            file_pos += n
        except OSError:
            pass
        finally:
            with self._lock:
                active.remaining -= 1
                if active.remaining == 0:
                    if self._active is active:
                        self._active = None
                    if not self._closed and not active.hold_queued:
                        if self._deferred is not None and self._deferred[3]:
                            dpath, dranges, dwarmed, _ = self._deferred
                            self._deferred = None
                            self._submit_locked(dpath, dranges, dwarmed, ordered=True)
                        elif self._queued is not None:
                            queued = self._queued
                            self._queued = None
                            self._submit_locked(*queued)

    def _submit_locked(self, path, ranges, current_bytes, *, ordered=False):
        if self._pool is None or self._closed or not ranges:
            return
        total = sum(b - a for a, b in ranges)
        if total < self.min_bytes:
            return
        try:
            avail = self._available_fn()
        except Exception:
            return
        ordered_ranges = list(ranges) if ordered else _order_shard_ranges(path, ranges, self.chunk_bytes)
        budget = avail - current_bytes - self.reserve_bytes
        if budget < self.min_bytes:
            # On modest RAM, remember this shard so it can warm immediately once
            # finish_layer evicts the previous shard and frees current_bytes.
            if current_bytes > 0:
                self._deferred = (path, ordered_ranges, 0, False)
            return
        if budget < total:
            taken, remainder = _slice_ranges(ordered_ranges, budget)
            taken_bytes = sum(b - a for a, b in taken)
            if taken_bytes < self.min_bytes:
                if current_bytes > 0:
                    self._deferred = (path, ordered_ranges, 0, False)
                return
            rem_bytes = sum(b - a for a, b in remainder)
            if current_bytes > 0 and rem_bytes >= self.min_bytes:
                self._deferred = (path, remainder, taken_bytes, False)
            elif self._deferred is not None and self._deferred[0] == path:
                self._deferred = None
            work_ranges, work_limit = taken, taken_bytes
        else:
            if self._deferred is not None and self._deferred[0] == path:
                self._deferred = None
            work_ranges, work_limit = ordered_ranges, total
        block_bytes = max(1, 8 * self.chunk_bytes)
        num_blocks = max(self.workers, (work_limit + block_bytes - 1) // block_bytes)
        blocks = _split_ranges(work_ranges, num_blocks, work_limit)
        if not blocks:
            return
        num_workers = min(self.workers, len(blocks))
        active = _ActiveWarm(path=path, cancel=threading.Event(), futures=[], remaining=num_workers)
        cursor = [0]
        job_lock = threading.Lock()
        self._active = active
        active.futures = [
            self._pool.submit(self._read_worker, active, blocks, cursor, job_lock)
            for _ in range(num_workers)
        ]

    def schedule(self, path, ranges, current_bytes=0):
        """Start warming path now, or queue it immediately behind the active warm."""
        if not self.enabled or self._pool is None or not ranges:
            return
        path = Path(path)
        with self._lock:
            if self._closed:
                return
            if self._active is None:
                if self._deferred is not None and self._deferred[0] != path:
                    self._deferred = None
                self._submit_locked(path, ranges, current_bytes)
            elif self._active.path != path:
                self._queued = (path, ranges, current_bytes)

    def finish_layer(self, path, *, evict=False):
        """Stop any still-running warm of path, then optionally evict its clean pages."""
        path = Path(path)
        to_wait = None
        held = False
        with self._lock:
            if self._active is not None and self._active.path == path:
                self._active.cancel.set()
                if evict:
                    self._active.hold_queued = True
                    held = True
                to_wait = list(self._active.futures)
            if self._queued is not None and self._queued[0] == path:
                self._queued = None
            if self._deferred is not None and self._deferred[0] == path:
                self._deferred = None
        if to_wait is not None:
            for fut in to_wait:
                fut.result()
        if evict:
            with self._lock:
                needs_sync = (
                    held
                    or self._evict_pool is None
                    or self._closed
                    or (self._deferred is not None and self._deferred[0] != path)
                )
            if not needs_sync:
                self._evict_pool.submit(evict_file, path)
                return
            evict_file(path)
            with self._lock:
                if self._closed:
                    return
                if self._deferred is not None and self._deferred[0] != path:
                    dpath, dranges, dwarmed, _ = self._deferred
                    if self._active is None:
                        self._deferred = None
                        self._submit_locked(dpath, dranges, dwarmed, ordered=True)
                    else:
                        self._deferred = (dpath, dranges, dwarmed, True)
                elif held and self._active is None and self._queued is not None:
                    qpath, qranges, _ = self._queued
                    self._queued = None
                    self._submit_locked(qpath, qranges, 0)


class PinnedStaging:
    """Two-slot reusable pinned host slab for BankReader H2D copies.

    Avoids per-span cudaHostAlloc/free churn while keeping pinned RAM bounded
    to two expert batches across the entire sampling run. Uses bounded C
    pread/memcpy workers to bypass Linux mmap page-fault/munmap overhead and
    avoid PyTorch OpenMP thread oversubscription inside CPU-quota containers.
    """
    def __init__(self):
        self._slabs = [None, None]
        self._events = [None, None]
        self._next = 0
        self._pageable = False
        self._pool = None
        self._copy_pool = None
        self._copy_workers = _staging_copy_workers()

    def _get_pool(self):
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi-read")
        return self._pool

    def _get_copy_pool(self):
        if self._copy_workers > 1 and self._copy_pool is None:
            self._copy_pool = ThreadPoolExecutor(
                max_workers=self._copy_workers, thread_name_prefix="magi-copy"
            )
        return self._copy_pool

    def _clear_buffers(self):
        for ev in self._events:
            if ev is not None:
                ev.synchronize()
        self._slabs = [None, None]
        self._events = [None, None]

    def stage_to(self, groups, device, stream, *, file_specs=None, fds=None):
        slot = self._next & 1
        self._next += 1
        prev = self._events[slot]
        if prev is not None:
            prev.synchronize()
            self._events[slot] = None
        total = 0
        for group in groups:
            for t in group:
                if t.device.type == "cpu" and t.nbytes:
                    total = ((total + 255) & ~255) + t.nbytes
        slab = self._slabs[slot]
        if total and not self._pageable and (slab is None or slab.numel() < total):
            try:
                slab = torch.empty(total, dtype=torch.uint8, device='cpu', pin_memory=True)
                self._slabs[slot] = slab
            except (RuntimeError, MemoryError) as error:
                self._clear_buffers()
                self._pageable = True
                logging.getLogger(__name__).warning(
                    "MAGI-2 could not pin the transfer buffer. Using pageable copies: %s", error)
        if self._pageable:
            with torch.cuda.device(device), torch.cuda.stream(stream):
                out = tuple([t.to(device, non_blocking=False) for t in group] for group in groups)
                return out, stream.record_event()
        slab_ptr = slab.data_ptr() if slab is not None else 0
        copy_pool = self._get_copy_pool() if (_LIBC_PREAD is not None or _LIBC_MEMCPY is not None) else None
        nw = self._copy_workers
        offset = 0
        plan = []
        futs = []
        fallback_copies = []
        for gi, group in enumerate(groups):
            gspecs = file_specs[gi] if (file_specs is not None and file_specs[gi] is not None) else None
            gplan = []
            for ti, t in enumerate(group):
                if t.device.type == "cpu" and t.nbytes:
                    offset = (offset + 255) & ~255
                    nb = t.nbytes
                    spec = gspecs[ti] if gspecs is not None else None
                    fd = fds.get(spec[0]) if (spec is not None and fds is not None) else None
                    if fd is not None and _LIBC_PREAD is not None and spec[2] == nb:
                        file_off = spec[1]
                        if copy_pool is not None and nb >= _PARALLEL_COPY_MIN_BYTES:
                            ch = ((nb + nw - 1) // nw + 4095) & ~4095
                            o = 0
                            while o < nb:
                                sz = min(ch, nb - o)
                                futs.append((
                                    copy_pool.submit(_pread_exact, fd, slab_ptr + offset + o, sz, file_off + o),
                                    offset, t,
                                ))
                                o += sz
                        else:
                            try:
                                _pread_exact(fd, slab_ptr + offset, nb, file_off)
                            except OSError:
                                fallback_copies.append((offset, t))
                    elif _LIBC_MEMCPY is not None and t.is_contiguous():
                        src_ptr = t.data_ptr()
                        if copy_pool is not None and nb >= _PARALLEL_COPY_MIN_BYTES:
                            ch = ((nb + nw - 1) // nw + 4095) & ~4095
                            o = 0
                            while o < nb:
                                sz = min(ch, nb - o)
                                futs.append((
                                    copy_pool.submit(_LIBC_MEMCPY, slab_ptr + offset + o, src_ptr + o, sz),
                                    offset, t,
                                ))
                                o += sz
                        else:
                            _LIBC_MEMCPY(slab_ptr + offset, src_ptr, nb)
                    else:
                        fallback_copies.append((offset, t))
                    gplan.append((True, offset, nb, t.dtype, t.shape, None))
                    offset += nb
                else:
                    gplan.append((False, 0, 0, None, None, t))
            plan.append(gplan)
        if futs:
            failed_offsets = set()
            for fut, off, t in futs:
                try:
                    fut.result()
                except OSError:
                    if off not in failed_offsets:
                        failed_offsets.add(off)
                        fallback_copies.append((off, t))
        for off, t in fallback_copies:
            slab[off:off + t.nbytes].view(t.dtype).view(t.shape).copy_(t)
        with torch.cuda.device(device), torch.cuda.stream(stream):
            gpu_slab = slab[:offset].to(device, non_blocking=True) if offset else None
            out = tuple(
                [
                    gpu_slab[off:off + nb].view(dtype).view(shape) if staged
                    else t.to(device, non_blocking=False)
                    for staged, off, nb, dtype, shape, t in gplan
                ]
                for gplan in plan
            )
            ready = stream.record_event()
        self._events[slot] = ready
        return out, ready

    def clear(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        if self._copy_pool is not None:
            self._copy_pool.shutdown(wait=True, cancel_futures=True)
            self._copy_pool = None
        self._clear_buffers()


class BankReader:
    """Pipeline file reads, host-to-device transfer and expert execution.

    The producer owns one copy stream for the layer. The main thread waits
    only for the current batch, and records the consuming stream so CUDA's
    allocator cannot reuse a buffer before the GEMM input has been decoded.
    """
    def __init__(self, gate, down, device, prefetch, staging=None):
        self.gate, self.down = gate, down
        self.device = torch.device(device)
        self._on_device = all(t.device == self.device for t in (*gate.parts, *down.parts))
        self.stream = _copy_stream(self.device) if (
            prefetch and self.device.type == "cuda") else None
        self._staging = staging
        self._owns_staging = False
        self.pool = None
        self._pending = None
        self._fds = {}

    def __enter__(self):
        if self.stream is not None and not self._on_device:
            if self._staging is None:
                self._staging = PinnedStaging()
                self._owns_staging = True
            self.pool = self._staging._get_pool()
            if _LIBC_PREAD is not None:
                for bank in (self.gate, self.down):
                    for spec in (getattr(bank, "_file_parts", None) or ()):
                        if spec is not None and spec[0] not in self._fds:
                            try:
                                self._fds[spec[0]] = os.open(spec[0], os.O_RDONLY)
                            except OSError:
                                pass
        return self

    def _drain_pending(self):
        pending = self._pending
        self._pending = None
        if pending is not None and not pending.cancel():
            try:
                pending.result()
            except BaseException:
                pass

    def __exit__(self, *exc):
        self._drain_pending()
        self.pool = None
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()
        if self._owns_staging and self._staging is not None:
            self._staging.clear()
            self._staging = None

    def _transfer(self, span):
        a, b = span
        pin = self.stream is not None and not self._on_device
        return tuple([t.to(self.device, non_blocking=pin) for t in bank.read(a, b, pin)]
                     for bank in (self.gate, self.down))

    @torch.inference_mode()
    def _stage(self, span):
        a, b = span
        groups = (self.gate.read(a, b, False), self.down.read(a, b, False))
        if self._fds:
            file_specs = (self.gate.read_file_specs(a, b), self.down.read_file_specs(a, b))
            return self._staging.stage_to(groups, self.device, self.stream,
                                          file_specs=file_specs, fds=self._fds)
        return self._staging.stage_to(groups, self.device, self.stream)

    def batches(self, spans):
        if not spans:
            return
        if self.pool is None:
            for span in spans:
                yield self._transfer(span)
            return
        consumer = torch.cuda.current_stream(self.device)
        self._pending = self.pool.submit(self._stage, spans[0])
        try:
            for i in range(len(spans)):
                pending = self._pending
                self._pending = None
                batch, ready = pending.result()
                if i + 1 < len(spans):
                    self._pending = self.pool.submit(self._stage, spans[i+1])
                consumer.wait_event(ready)
                for group in batch:
                    for t in group:
                        t.record_stream(consumer)
                yield batch
                del batch
        finally:
            self._drain_pending()
