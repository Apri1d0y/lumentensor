"""Operator comparisons using matching inputs and alternating timing order."""

import statistics
from dataclasses import dataclass
from time import perf_counter
from typing import Callable

import torch
import torch.nn.functional as F

from .common import BLOCK


@dataclass
class Trial:
    shape: dict
    reference: Callable
    lumen: Callable
    wall: bool = False
    supported: Callable | None = None

    def validate(self):
        left, right = self.reference(), self.lumen()
        if self.supported is not None:
            if not self.supported(left) or not self.supported(right):
                raise ValueError("sample outside the top-k/top-p candidate set")
            return None
        if not isinstance(left, tuple):
            left, right = (left,), (right,)
        error = 0.0
        for ref, got in zip(left, right, strict=True):
            if isinstance(ref, torch.Tensor) and ref.is_floating_point():
                torch.testing.assert_close(got, ref, atol=0.06, rtol=0.03)
                error = max(error, (got - ref).abs().max().item())
            else:
                torch.testing.assert_close(got, ref, atol=0, rtol=0)
        return error


def timed(fn, wall, args):
    for _ in range(args.warmup):
        fn()
    torch.cuda.synchronize()
    if not wall:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(args.iterations):
                fn()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
    for _ in range(args.repeats):
        if wall:
            t0 = perf_counter()
            for _ in range(args.iterations):
                fn()
            torch.cuda.synchronize()
            us = (perf_counter() - t0) * 1e6
        else:
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            us = start.elapsed_time(end) * 1000
        yield us / args.iterations


def norm(x, weight, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight


def dense(name, n, cfg, opts):
    from lumentensor.layer import RMSNorm, SiluAndMul
    from lumentensor.model.qwen3 import Qwen3MLP
    from lumentensor.utils.loader import skip_param_init

    h, width = cfg.hidden_size, cfg.intermediate_size
    shape = dict(tokens=n, hidden=h)
    if name == "silu":
        packed = torch.randn(n, 2 * width, **opts)
        gate, up = packed.chunk(2, dim=1)
        silu = SiluAndMul()
        return Trial(shape, lambda: F.silu(gate) * up, lambda: silu(packed))

    x = torch.randn(n, h, **opts)
    if name in ("rmsnorm", "add_rmsnorm"):
        layer = RMSNorm(h, eps=cfg.rms_norm_eps).to(**opts)
        if name == "rmsnorm":
            return Trial(shape, lambda: norm(x, layer.weight, layer.eps), lambda: layer(x)[0])
        residual = torch.randn_like(x)
        a, b = torch.empty_like(x), torch.empty_like(x)

        def reference():
            a.copy_(x)
            b.copy_(residual)
            summed = (a.float() + b.float()).to(x.dtype)
            return norm(summed, layer.weight, layer.eps), summed

        def fused():
            a.copy_(x)
            b.copy_(residual)
            return layer(a, b)

        return Trial(shape, reference, fused)

    with skip_param_init():
        if name == "lm_head":
            layer = torch.nn.Linear(h, cfg.vocab_size, bias=False, **opts)
        else:
            layer = Qwen3MLP(h, width).to(**opts)
    for param in layer.parameters():
        param.normal_(std=0.02)
    if name == "lm_head":
        return Trial(shape, lambda: F.linear(x, layer.weight), lambda: layer(x))
    gate, up = layer.gate_up_proj.weight.chunk(2)

    def unfused_mlp():
        hidden = F.silu(F.linear(x, gate)) * F.linear(x, up)
        return F.linear(hidden, layer.down_proj.weight)

    return Trial(shape, unfused_mlp, lambda: layer(x))


def rotary(name, n, cfg, opts):
    from lumentensor.layer import RopeEmbedding
    from lumentensor.ops import qk_norm_rope

    rope = RopeEmbedding.from_config(cfg).cuda()
    d = rope.head_size
    if n > len(rope.cos_sin_cache):
        raise ValueError("too many positions for the model's RoPE cache")
    pos = torch.arange(n, device="cuda")
    q = torch.randn(n, cfg.num_attention_heads, d, **opts)
    k = torch.randn(n, cfg.num_key_value_heads, d, **opts)
    weight = torch.ones(d, **opts)
    eps = cfg.rms_norm_eps

    def rotate(tensor):
        if name == "qk_norm_rope":
            tensor = norm(tensor, weight, eps)
        x, y = tensor.float().chunk(2, -1)
        cos, sin = rope.cos_sin_cache[pos, None].chunk(2, -1)
        return torch.cat((x * cos - y * sin, y * cos + x * sin), -1).to(tensor.dtype)

    def optimized():
        if name == "rope":
            return rope(pos, q, k)
        return qk_norm_rope(q, k, weight, weight, pos, rope.cos_sin_cache, eps)

    return Trial(dict(tokens=n, head_dim=d), lambda: (rotate(q), rotate(k)), optimized)


def cache_write(n, cfg, opts):
    from lumentensor.ops import store_kvcache

    heads, d = cfg.num_key_value_heads, cfg.head_dim
    k = torch.randn(n, heads, d, **opts)
    v = torch.randn_like(k)
    slots = torch.arange(n, dtype=torch.int32, device="cuda")
    expected = torch.zeros(2, ((n + BLOCK - 1) // BLOCK) * BLOCK, heads, d, **opts)
    actual = torch.zeros_like(expected)

    def scatter():
        expected[0, slots.long()] = k
        expected[1, slots.long()] = v
        return expected

    def store():
        store_kvcache(k, v, actual[0], actual[1], slots)
        return actual

    return Trial(dict(tokens=n, kv_heads=heads), scatter, store)


def attention(n, cfg, opts, length):
    from lumentensor.layer.attention import Attention, AttnInputs, AttnMetadata, attention_context

    heads, kv, d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    pages = (length + BLOCK - 1) // BLOCK
    pool = torch.randn(2, 1, n * pages, BLOCK, kv, d, **opts)
    q = torch.randn(n, heads, d, **opts)
    k = torch.randn(n, kv, d, **opts)
    v = torch.randn_like(k)
    tables = torch.arange(n * pages, device="cuda", dtype=torch.int32).reshape(n, pages)
    slots = tables[:, -1] * BLOCK + (length - 1) % BLOCK
    lengths = torch.full((n,), length, dtype=torch.int32, device="cuda")
    meta = AttnMetadata(kv_cache=pool)
    args = AttnInputs(slots, False, block_tables=tables, cache_seqlens=lengths)
    layer = Attention(layer_id=0, head_dim=d, num_heads=heads, num_kv_heads=kv)
    dense_kv = pool.view(2, n, pages * BLOCK, kv, d)
    dense_kv[0, :, length - 1] = k
    dense_kv[1, :, length - 1] = v
    keys, values = dense_kv[:, :, :length].transpose(2, 3).unbind()

    def sdpa():
        return F.scaled_dot_product_attention(q.unsqueeze(2), keys, values, enable_gqa=True).squeeze(2)

    def paged():
        with attention_context(meta):
            return layer(q, k, v, args).view_as(q)

    return Trial(dict(batch=n, context=length), sdpa, paged)


def sampling(name, n, cfg, opts):
    from lumentensor.utils import Sampler

    sampler = Sampler()
    scores = torch.randn(n, cfg.vocab_size, **opts)
    if name == "sampler":
        zero = torch.zeros(n, device="cuda")
        return Trial(dict(batch=n), lambda: scores.argmax(-1).tolist(),
                     lambda: sampler(scores, zero, all_greedy=True).tolist(), wall=True)

    k, p, temp = 20, 0.95, 0.6
    temps = torch.full((n,), temp, device="cuda")
    ks = torch.full((n,), k, dtype=torch.int32, device="cuda")
    ps = torch.full((n,), p, device="cuda")

    def candidates():
        values, ids = (scores.float() / temps[:, None]).topk(k)
        probs = values.softmax(-1)
        return ids, probs.masked_fill(probs.cumsum(-1) - probs > p, 0.0)

    def reference():
        ids, weights = candidates()
        return ids.gather(1, torch.multinomial(weights, 1)).flatten().tolist()

    def optimized():
        return sampler(scores, temps, top_ps=ps, top_ks=ks,
                       use_top_p=True, use_top_k=True, max_top_k=k).tolist()

    def supported(result):
        ids, weights = candidates()
        match = ids == torch.tensor(result, device="cuda")[:, None]
        return ((weights > 0) & match).any(-1).all().item()

    return Trial(dict(batch=n, temperature=temp, top_k=k, top_p=p),
                 reference, optimized, wall=True, supported=supported)


def inputs(n, cfg):
    from lumentensor.engine import Sequence
    from lumentensor.runtime import Batch

    seqs = [Sequence.from_prompt(list(range(129)), block_size=BLOCK) for _ in range(n)]
    for i, seq in enumerate(seqs):
        seq.block_table = [i]
        seq.num_cached_tokens = 128
        seq.num_scheduled_tokens = 1
    batch = Batch(max_bs=n, max_tokens=max(n, 512), max_blocks=16,
                  vocab_size=cfg.vocab_size, device=torch.device("cuda"))

    def naive():
        return (
            torch.tensor([s.last_token for s in seqs], device="cuda"),
            torch.tensor([len(s) - 1 for s in seqs], device="cuda"),
            torch.tensor([s.block_table[0] * BLOCK + 128 for s in seqs], dtype=torch.int32, device="cuda"),
            torch.tensor([len(s) for s in seqs], dtype=torch.int32, device="cuda"),
            torch.tensor([s.block_table + [-1] * 15 for s in seqs], dtype=torch.int32, device="cuda"),
        )

    def packed():
        batch.build_decode(seqs)
        x = batch.decode
        return x.input_ids, x.positions, x.slot_mapping, x.cache_seqlens, x.block_tables

    return Trial(dict(batch=n), naive, packed, wall=True)


def make_trial(name, n, cfg, opts, context):
    if name in ("rope", "qk_norm_rope"):
        return rotary(name, n, cfg, opts)
    if name == "kv_write":
        return cache_write(n, cfg, opts)
    if name == "attention":
        return attention(n, cfg, opts, context)
    if name in ("sampler", "sampling"):
        return sampling(name, n, cfg, opts)
    if name == "inputs":
        return inputs(n, cfg)
    return dense(name, n, cfg, opts)


@torch.inference_mode()
def run(args, report):
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(args.model, local_files_only=True)
    opts = dict(dtype=getattr(torch, args.dtype), device="cuda")
    report.data["method"] = (
        "Reference and LumenTensor in ABBA order, microseconds per iteration. "
        "Device time for captured operations, wall time for input assembly and sampler readback. "
        "Test stochastic draws for membership in the candidate set."
    )
    for n in args.tokens:
        for name in args.operations:
            trial = make_trial(name, n, cfg, opts, args.context_tokens)
            error = trial.validate()
            samples = {"reference": [], "lumentensor": []}
            for key in ("reference", "lumentensor", "lumentensor", "reference"):
                fn = trial.reference if key == "reference" else trial.lumen
                samples[key].extend(timed(fn, trial.wall, args))
            ref, lt = (statistics.median(v) for v in samples.values())
            report.save(dict(operation=name, shape=trial.shape, samples_us=samples,
                             timing="wall" if trial.wall else "cuda_graph", max_abs=error,
                             reference_us=ref, lumentensor_us=lt, speedup=ref / lt))
            print(f"{name:<15} {n:4d}  {lt:9.2f} us  reference {ref:9.2f} us  {ref / lt:.2f}x", flush=True)
            del fn, trial
