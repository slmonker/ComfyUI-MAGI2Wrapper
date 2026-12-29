"""One-device MAGI-2 with mmap-backed blocks and bounded batches of routed experts."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import magi2 as m
from .grouped import grouped_mm, prepare_groups, swiglu7
from .magi2_config import load_config
from .weights import BankReader, HostCache, Matrix, Swap, inspect_checkpoint, rotate, unpack


def config():
    return load_config(str(Path(__file__).with_name("magi2.json")))


def chunks(sizes, step):
    """Contiguous token intervals with their modality and corresponding RMSNorm sizes."""
    start = 0
    for i, size in enumerate(sizes):
        for offset in range(0, size, step):
            n = min(size - offset, step)
            yield slice(start + offset, start + offset + n), i, [n if j == i else 0 for j in range(len(sizes))]
        start += size


class Projector(torch.nn.Module):
    def __init__(self, source, matrix):
        super().__init__()
        self.matrix = matrix
        self.out_features = source.out_features
        self.num_modality = source.num_modality

    def weight_for(self, kind, device):
        d = self.out_features
        i = kind if self.num_modality > 1 else 0
        return self.matrix.materialize(i*d, (i+1)*d, device)

    def forward(self, x, step):
        # Split/merge projections have one weight across all modalities.
        weight = self.weight_for(0, x.device)
        out = x.new_empty(len(x), self.out_features)
        for src, dst in zip(x.split(step), out.split(step)):
            torch.mm(rotate(src) if self.matrix.rotated else src, weight.T, out=dst)
        return out


def _load(handle, module, prefix, device, cache=None):
    """Install small tensors directly. Large projections retain just their file views."""
    for name, old in list(module.named_modules()):
        if not isinstance(old, m.GroupedLinear) or old.weight.dtype != torch.bfloat16:
            continue
        matrix = Matrix(handle, prefix + name + ".weight", old.weight.shape, cache)
        parent, _, attr = name.rpartition(".")
        setattr(module.get_submodule(parent), attr, Projector(old, matrix))
    for name, param in list(module.named_parameters()) + list(module.named_buffers()):
        if name.endswith("rope.bands"):
            module.rope.bands = m._freq_bands(module.rope.head_dim // 8).to(device)
            continue
        parent, _, attr = name.rpartition(".")
        obj = module.get_submodule(parent)
        if attr in ("W_gate_up", "W_down"):
            setattr(obj, "source_" + attr, Matrix(handle, prefix + name, param.shape, cache))
            delattr(obj, attr)
            continue
        v = handle.get_tensor(prefix + name)
        if v.dtype != param.dtype or v.shape != param.shape:
            raise ValueError(f"Unexpected tensor {prefix}{name}, got {v.dtype} {list(v.shape)}")
        # Only used while preparing a step. Keep the 480 MiB text projection
        # on its CPU mapping across the 40 transformer layers.
        if not (isinstance(module, m.PreAdapter) and parent == "text_embedder"):
            v = v.to(device)
        if isinstance(param, torch.nn.Parameter):
            v = torch.nn.Parameter(v, requires_grad=False)
        setattr(obj, attr, v)
    return module.eval()


def _ffn(x, gate_up, down, sizes, options, add_to=None):
    """Reuse the active modality's two matrices across bounded token chunks."""
    result = torch.empty_like(x) if add_to is None else add_to
    g, p = gate_up.matrix, down.matrix
    for i, (rows, dst) in enumerate(zip(x.split(sizes), result.split(sizes))):
        if not len(rows):
            continue
        n, d = gate_up.out_features, down.out_features
        left = g.materialize(i*n, (i+1)*n, x.device)
        right = p.materialize(i*d, (i+1)*d, x.device)
        for a, b in zip(rows.split(options.token_chunk), dst.split(options.token_chunk)):
            pair = F.linear(rotate(a) if g.rotated else a, left)
            h = swiglu7(pair, fast=options.fast_grouped_mm)
            del pair
            projected = rotate(h) if p.rotated else h
            if add_to is None:
                torch.mm(projected, right.T, out=b)
            else:
                b.add_(torch.mm(projected, right.T))
            del projected
            del h
        del left, right
    return result


def _experts(moe, x, options, interrupt):
    """Route one head at a time, then load paired gate/up and down tiles in expert order."""
    rows, d, E, H = len(x), moe.d_head, moe.num_experts, moe.num_heads
    src = x.view(rows, H, d)
    gate, down = moe.source_W_gate_up, moe.source_W_down
    out = torch.empty_like(src)
    prefetch = options.prefetch and x.is_cuda
    routing = moe.router.weight.view(H, E, d)
    bias = moe.router.expert_bias.view(H, E)
    with BankReader(gate, down, x.device, prefetch) as reader:
        return _heads(moe, options, interrupt, reader, src, out, routing, bias)


def _heads(moe, options, interrupt, reader, src, out, routing, bias):
    rows, H, d = src.shape
    E, batch = moe.num_experts, options.experts_per_batch
    gate, down = reader.gate, reader.down
    for h in range(H):
        interrupt()
        head = src[:, h]
        scores = torch.sigmoid(F.linear(head.float(), routing[h]))
        ids = (scores + bias[h]).topk(moe.top_k, dim=-1).indices
        weights = F.normalize(scores.gather(1, ids), p=1, dim=-1, eps=1e-12) * moe.route_scale
        flat = ids.flatten()
        order = flat.argsort(stable=True)
        counts = torch.bincount(flat, minlength=E).tolist()
        tokens, weights = order // moe.top_k, weights.flatten()[order]
        del scores, flat, ids, order
        if gate.rotated:
            head = rotate(head)
        acc = torch.zeros(rows, d, device=src.device, dtype=torch.float32)
        spans = [(h*E+i, h*E+min(E, i+batch)) for i in range(0, E, batch) if any(counts[i:i+batch])]
        begin = 0
        # A small queue of CUDA events prevents an unbounded backlog of pinned host reads.
        events = []
        for (lo, hi), (gs, ds) in zip(spans, reader.batches(spans)):
            lengths = counts[lo-h*E:hi-h*E]
            end = begin + sum(lengths)
            idx = tokens[begin:end]
            if len(events) >= 2:
                events.pop(0).synchronize()
            wg = unpack(gate.fmt, gs)
            wd = unpack(down.fmt, ds)
            # A very hot expert can receive every token. Bound the FP32 SwiGLU
            # temporaries independently from the number of loaded experts.
            limit = max(2048, options.token_chunk * 8)
            for offset in range(0, len(idx), limit):
                take = idx[offset:offset+limit]
                size = lengths
                if len(idx) > limit:
                    size, cursor = [], 0
                    for n in lengths:
                        size.append(max(0, min(cursor+n, offset+limit) - max(cursor, offset)))
                        cursor += n
                groups = prepare_groups(size)
                pair = grouped_mm(head.index_select(0, take), wg, groups, fast=options.fast_grouped_mm)
                hidden = swiglu7(pair, fast=options.fast_grouped_mm)
                del pair
                args = rotate(hidden) if down.rotated else hidden
                y = grouped_mm(args, wd, groups, fast=options.fast_grouped_mm)
                scale = weights[begin+offset:begin+offset+len(take)]
                acc.index_add_(0, take, y.float().mul_(scale[:, None]))
                del hidden, args, y
            if reader.stream is not None:
                events.append(torch.cuda.current_stream(src.device).record_event())
            del wg, wd, gs, ds
            begin = end
        out[:, h].copy_(acc)
        del acc, head
    return out.flatten(1)


def _mlp(module, x, ctx, options, interrupt):
    for sl, _, sizes in chunks(ctx.sizes, options.token_chunk):
        x[sl].copy_(module.pre_norm(x[sl], sizes))
    if isinstance(module, m.MLP):
        return _ffn(x, module.gate_up_proj, module.down_proj, ctx.sizes, options)
    routed = _experts(module.moe_mlp, module.split_linear(x, options.token_chunk), options, interrupt)
    routed = module.merge_linear(routed, options.token_chunk)
    shared = _ffn(x, module.shared_gate_up_proj, module.shared_down_proj, [len(x)], options)
    _ffn(x, module.modality_gate_up_proj, module.modality_down_proj, ctx.sizes, options, add_to=shared)
    return routed.add_(shared)


def _attention(a, x, rope, ctx, options):
    """Bound FP32 Q/K normalization, rotary and gate work to a slice of the sequence."""
    H, G, D = a.num_heads_q, a.num_heads_kv, a.head_dim
    gates = x.new_empty((len(x), H), dtype=torch.float32)
    q = x.new_empty((len(x), H, D))
    k = x.new_empty((len(x), G, D))
    v = torch.empty_like(k)
    # Construct Q/K/V directly in sequence order. Holding a second copy of
    # every token's unnormalized QKV is expensive at 720p.
    active = -1
    for sl, kind, sizes in chunks(ctx.sizes, options.token_chunk):
        idx = kind if a.linear_qkv.num_modality > 1 else 0
        if idx != active:
            w = a.linear_qkv.weight_for(idx, x.device)
            active = idx
        rows = a.pre_norm(x[sl], sizes)
        gates[sl].copy_(a.linear_g(rows.float(), sizes).sigmoid_())
        raw = F.linear(rotate(rows) if a.linear_qkv.matrix.rotated else rows, w)
        qr, kr, vr = raw.split([a.q_size, a.kv_size, a.kv_size], dim=-1)
        pos = ctx.perm[sl]
        coord = rope[pos]
        q[pos] = m.apply_rope(a.q_norm(qr.reshape(-1, H, D), sizes), coord)
        k[pos] = m.apply_rope(a.k_norm(kr.reshape(-1, G, D), sizes), coord)
        v[pos] = vr.reshape(-1, G, D)
    del qr, kr, vr, raw, w, rows
    attended = m.attention_with_sinks(q, k, v, a.sinks, ctx.valid)
    del q, k, v
    # x is scratch owned by this branch. Reuse it for the output projection.
    active = -1
    for sl, kind, _ in chunks(ctx.sizes, options.token_chunk):
        idx = kind if a.linear_proj.num_modality > 1 else 0
        if idx != active:
            w = a.linear_proj.weight_for(idx, x.device)
            active = idx
        part = attended[ctx.perm[sl]].float().mul_(gates[sl, :, None]).flatten(1).bfloat16()
        torch.mm(rotate(part) if a.linear_proj.matrix.rotated else part, w.T, out=x[sl])
    return x


@torch.inference_mode()
def run_layer(path, i, hidden, rope, ctx, cfg, options=Swap(), interrupt=lambda: None, cache=None):
    """Update a contiguous, modality-sorted hidden state in place."""
    with safe_open(path, framework="pt", device="cpu") as f:
        with torch.device("meta"):
            layer = m.TransformerLayer(cfg, i)
        _load(f, layer, f"block.layers.{i}.", hidden.device, cache)
        s = hidden.view(len(hidden), layer.n, -1)
        for is_attn, branch in ((True, layer.mhc_attn), (False, layer.mhc_mlp)):
            interrupt()
            x = hidden.new_empty((len(s), cfg.hidden_size))
            post = hidden.new_empty(len(s), layer.n)
            res = hidden.new_empty(len(s), layer.n, layer.n)
            for sl, _, sizes in chunks(ctx.sizes, options.token_chunk):
                post[sl], res[sl], x[sl] = branch.pre(s[sl], SimpleNamespace(sizes=sizes))
            out = (_attention(layer.attention, x, rope, ctx, options) if is_attn
                   else _mlp(layer.mlp, x, ctx, options, interrupt))
            del x
            for sl, _, _ in chunks(ctx.sizes, options.token_chunk):
                s[sl].copy_(branch.post(s[sl], out[sl], post[sl], res[sl]))
            del out, res, post
    return hidden


class StreamingTransformer:
    def __init__(self, root, options, device, on_layer, interrupt, cfg=None):
        self.cfg = cfg or config().arch_config
        self.cache = (HostCache(options.ram_cache_gb, options.vram_cache_gb, device)
                      if options.ram_cache_gb or options.vram_cache_gb else None)
        self.files = inspect_checkpoint(root, self.cfg.num_layers)
        self.options, self.on_layer, self.interrupt = options, on_layer, interrupt
        with safe_open(self.files[0], framework="pt", device="cpu") as f:
            with torch.device("meta"):
                pre, post = m.PreAdapter(self.cfg), m.PostAdapter(self.cfg)
            self.pre = _load(f, pre, "pre_adapter.", device)
            self.post = _load(f, post, "post_adapter.", device)

    @torch.inference_mode()
    def __call__(self, x, text, coords, modality, time_features, valid):
        ctx = m.ForwardContext(modality, valid)
        rope = self.pre.rope(coords)
        size = self.options.token_chunk
        hidden = x.new_empty(len(x), self.pre.width, dtype=torch.bfloat16)
        p = 0
        for sl, kind, sizes in chunks(ctx.sizes, size):
            idx = ctx.perm[sl]
            n = sizes[m.TEXT]
            # Each token interval has one modality. Avoid nonzero() and
            # device synchronizations for the two empty modalities.
            if kind == m.TEXT:
                emb = self.pre.text_embedder
                hidden[sl] = F.linear(text[p:p+n].float(), emb.weight.to(x.device), emb.bias.to(x.device))
            else:
                emb = self.pre.video_embedder if kind == m.VIDEO else self.pre.audio_embedder
                hidden[sl] = emb(x[idx, :emb.in_features].float())
            hidden[sl, :time_features.shape[1]] = time_features[idx]
            p += n
        for i, file in enumerate(self.files[1:]):
            run_layer(file, i, hidden, rope, ctx, self.cfg, self.options, self.interrupt, self.cache)
            self.on_layer()
        if self.cache:
            self.cache.frozen = True
        out = x.new_zeros(len(x), self.post.out_dim)
        for sl, kind, _ in chunks(ctx.sizes, size):
            if kind == m.TEXT:
                continue
            linear = self.post.final_linear_video if kind == m.VIDEO else self.post.final_linear_audio
            normed = m.rms_norm(hidden[sl], None, [], 1e-6, torch.float32)
            out[ctx.perm[sl], :linear.out_features] = linear(normed).to(out.dtype)
        return out
