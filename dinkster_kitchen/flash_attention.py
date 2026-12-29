from __future__ import annotations

import math
from functools import cache

import torch

from .backends import cuda as _cuda_backend

if getattr(torch.version, "hip", None):
    from .backends import hip as _hip_backend
else:
    _hip_backend = None

_MINIMUM_CAPABILITY = (8, 0)


@cache
def _ring_capability(device):
    # Tensor devices have explicit indices, including on mixed-SM hosts.
    return torch.cuda.get_device_capability(device)


def _ring_stream(device):
    # Query the calling thread on every launch, including during graph capture.
    raw = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    if raw is not None and device.index is not None:
        return raw(device.index)
    return torch.cuda.current_stream().cuda_stream


def _ring_inputs(*tensors):
    device = tensors[0].device
    plain = True
    for t in tensors:
        if device.type != "cuda" or t.device != device or t.requires_grad:
            raise ValueError("Ring requires inference tensors on one CUDA device")
        if type(t) is not torch.Tensor or t.layout != torch.strided or t.is_conj():
            plain = False
    if (
        _hip_backend
        or not hasattr(_cuda_backend._C, "ring_partial")
        or _ring_capability(device) < _MINIMUM_CAPABILITY
    ):
        raise RuntimeError("Ring requires the Kitchen CUDA extension on SM80 or newer")
    # Both callers consume the map inside this device's guard. Plain inputs
    # need no further current-device queries. Each argument gets a new capsule.
    if plain and not torch.overrides.has_torch_function(tensors):
        return map(torch.utils.dlpack.to_dlpack, tensors)
    return map(_cuda_backend._wrap_for_dlpack, tensors)


def attend_bf16(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float | None = None):
    """Whole noncausal BF16 [B,H,S,128] attention without a Ring LSE allocation."""
    return _ring_attention(q, k, v, scale, ck_int8=False, partial=False)


def ring_partial_bf16(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float | None = None):
    """Attend over one noncausal partition of BF16 [B,H,S,128] keys and values.

    Uses 1/sqrt(128). Returns BF16 [B,H,Q,128] backed by packed [B,Q,H,128]
    rows and contiguous FP32 natural log-sum-exp [B,H,Q].
    """
    return _ring_attention(q, k, v, scale, ck_int8=False, partial=True)


def ring_partial_ck_int8(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float | None = None):
    """Run CK INT8 over a BF16 Ring partition, with the same layout as ring_partial_bf16.

    Transport stays BF16. Each call quantizes its own keys and values and
    restores the key anchor in the natural log mass before ring_update.
    """
    return _ring_attention(q, k, v, scale, ck_int8=True, partial=True)


def _ring_attention(q, k, v, scale, *, ck_int8, partial):
    if scale is not None and scale != 128**-0.5:
        raise ValueError("Ring attention requires the standard 1/sqrt(128) scale")
    b, h, s, d = q.shape
    inputs = _ring_inputs(q, k, v)
    with torch.cuda.device(q.device):
        scratch = None
        if ck_int8:
            size = _cuda_backend._C.ring_ck_bytes(b, h, s, k.size(2))
            scratch = _cuda_backend._wrap_for_dlpack(q.new_empty((size,), dtype=torch.uint8))
        out = q.new_empty((b, s, h, d))
        lse = q.new_empty((b, h, s), dtype=torch.float32) if partial else None
        _cuda_backend._C.ring_partial(
            *inputs, _cuda_backend._wrap_for_dlpack(out),
            _cuda_backend._wrap_for_dlpack(lse) if partial else None,
            128**-0.5, _ring_stream(q.device), scratch,
        )
    out = out.transpose(1, 2)
    return (out, lse) if partial else out


def ring_update(acc, acc_lse, part, lse, step: int, out=None) -> None:
    """Merge packed BF16 [B,S,H,128] rows and FP32 natural LSE [B,H,S] in place.

    Step zero initializes both contiguous FP32 accumulators. Each accumulator
    needs storage independent of the other accumulator and all inputs and
    outputs. Disjoint slices of one allocation are valid. Supply a packed
    BF16 output on the last step to round the joined rows without another copy.
    Output rows must be disjoint and may only overlap part for an exact
    in-place update. Read-only partial rows may broadcast.
    """
    inputs = _ring_inputs(acc, acc_lse, part, lse, part if out is None else out)
    with torch.cuda.device(acc.device):
        a, weights, rows, mass, dest = inputs
        _cuda_backend._C.ring_update(
            a, weights, rows, mass, step, dest, out is not None, _ring_stream(acc.device),
        )


def is_available(device: torch.device | None = None) -> bool:
    """Return whether flash attention decode is available on the requested device."""
    if device is not None and device.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    if _hip_backend is not None:
        # torch.cuda is the ROCm API here, and get_device_capability reports
        # something SM-shaped for a gfx part, so the compute capability test
        # below would wave AMD hardware through to a CUDA extension that never
        # loaded. Ask the HIP backend instead, which answers for the process
        # rather than for one device: its arch gates take the intersection over
        # every visible device, the way int8 attention and the op registry do.
        return _hip_backend.flash_attention_decode_is_available()
    if (
        not _cuda_backend._EXT_AVAILABLE
        or _cuda_backend._C is None
        or not hasattr(_cuda_backend._C, "flash_attention_decode")
    ):
        return False
    capability = torch.cuda.get_device_capability(device)
    return capability >= _MINIMUM_CAPABILITY or (
        capability == (7, 5) and hasattr(_cuda_backend._C, "turing_cache_decode")
    )


def _num_splits(batch_heads: int, kv_capacity: int, multiprocessors: int, block_n: int) -> int:
    blocks = (kv_capacity + block_n - 1) // block_n
    max_splits = min(32, multiprocessors * 2, blocks)
    best = 0.0
    efficiencies = []
    for splits in range(1, max_splits + 1):
        eligible = splits == 1 or math.ceil(blocks / splits) != math.ceil(
            blocks / (splits - 1)
        )
        efficiency = batch_heads * splits / (multiprocessors * 2)
        efficiency = efficiency / math.ceil(efficiency) if eligible else 0.0
        efficiencies.append(efficiency)
        best = max(best, efficiency)
    return next(
        splits
        for splits, efficiency in enumerate(efficiencies, 1)
        if efficiency >= 0.85 * best
    )


def _turing_cache_decode(q, k, v, kv_lengths, causal):
    batch, heads, rows, dim = q.shape
    # Graph replay grows the prefix inside a fixed cache. At low occupancy,
    # spread the live keys over more CTAs even early in the sequence.
    if dim == 256 and batch * heads * rows <= 16:
        splits = min(32, (k.shape[2] + 63) // 64)
    else:
        splits = _num_splits(batch * heads * rows, k.shape[2],
                             torch.cuda.get_device_properties(q.device).multi_processor_count, 128)
    out = torch.empty((batch, rows, heads * dim), device=q.device, dtype=q.dtype)
    lse = torch.empty(batch * heads * rows, device=q.device, dtype=torch.float32)
    partial_lse = lse.new_empty(splits * lse.numel()) if splits > 1 else lse[:0]
    partial_out = lse.new_empty(partial_lse.numel() * dim)
    _cuda_backend._C.turing_cache_decode(
        *map(_cuda_backend._wrap_for_dlpack, (q, k, v, kv_lengths, out, lse, partial_lse, partial_out)),
        splits, causal, torch.cuda.current_stream(q.device).cuda_stream,
    )
    return out, lse.view(batch, heads, rows)


def flash_attention_decode(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kv_lengths: torch.Tensor
) -> torch.Tensor:
    """Decode [batch, 1, heads, head_dim] queries over a fixed KV cache.

    Turing uses FP16 or FP32 inputs. The Ampere-or-newer and HIP kernels use BF16.

    CUDA and HIP support head dimensions 64, 128 and 256.
    """
    batch, _, query_heads, head_dim = q.shape
    _, kv_capacity, kv_heads, _ = k.shape
    if not is_available(q.device):
        raise RuntimeError(
            "flash_attention_decode requires the HIP extension on an AMD device "
            "with bf16 support (RDNA3 or newer)"
            if _hip_backend is not None
            else "flash_attention_decode requires the CUDA extension on SM75 or newer"
        )

    if _hip_backend is None and torch.cuda.get_device_capability(q.device) == (7, 5):
        if q.shape[1] != 1:
            raise ValueError("fixed-cache decode requires a single query token")
        out, _ = _turing_cache_decode(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), kv_lengths, False)
        return out.view(batch, 1, query_heads, head_dim)

    groups = query_heads // kv_heads
    query = (
        q.reshape(batch, kv_heads, groups, head_dim)
        .transpose(1, 2)
        .reshape(batch * groups, kv_heads, head_dim)
    )
    output = torch.empty_like(query)
    # Match the CUDA split-KV tile width; HIP uses the same estimate for every head size.
    block_n = 128 if _hip_backend is not None else {64: 256, 128: 128, 256: 64}.get(head_dim, 128)
    num_splits = _num_splits(
        batch * kv_heads,
        kv_capacity,
        torch.cuda.get_device_properties(q.device).multi_processor_count,
        block_n,
    )
    softmax_lse = torch.empty(batch * kv_heads * groups, dtype=torch.float32, device=q.device)
    if num_splits > 1:
        softmax_lse_accum = torch.empty(
            num_splits, batch, kv_heads, groups, dtype=torch.float32, device=q.device
        )
        output_accum = torch.empty(
            num_splits,
            batch,
            kv_heads,
            groups,
            head_dim,
            dtype=torch.float32,
            device=q.device,
        )
    else:
        softmax_lse_accum = output_accum = softmax_lse[:0]
    if _hip_backend is not None:
        _hip_backend.flash_decode(
            query, k, v, kv_lengths, output, softmax_lse, softmax_lse_accum, output_accum,
            num_splits,
        )
    else:
        _cuda_backend._C.flash_attention_decode(
            *map(
                _cuda_backend._wrap_for_dlpack,
                (query, k, v, kv_lengths, output, softmax_lse, softmax_lse_accum, output_accum),
            ),
            num_splits,
            torch.cuda.current_stream(q.device).cuda_stream,
        )
    return output.view(batch, groups, kv_heads, head_dim).transpose(1, 2).reshape_as(q)


def flash_attention_decode_gqa_is_available(
    device: torch.device | int | None = None, dtype: torch.dtype = torch.bfloat16
) -> bool:
    """Return whether native GQA decode runs on ``device`` for head dimensions 128/256,
    and tree merge for head dimension 256. Turing accepts FP16 and FP32 decode inputs.
    Ampere-or-newer CUDA and RDNA3-or-newer HIP accept BF16."""
    if isinstance(device, int):
        device = torch.device("cuda", device)
    if not is_available(device):
        return False
    if _hip_backend is None and torch.cuda.get_device_capability(device) == (7, 5):
        return dtype in (torch.float16, torch.float32) and hasattr(_cuda_backend._C, "turing_cache_decode")
    if dtype != torch.bfloat16:
        return False
    if _hip_backend is not None:
        return _hip_backend.flash_attention_decode_gqa_is_available()
    return hasattr(_cuda_backend._C, "flash_attention_decode_gqa")


def _hip_groups_per_pass(rows: int, head_dim: int) -> int:
    # Mirrors groups_per_pass in ops/flash_decode.hip: the largest power of two up to 8
    # (4 for head_dim 256) dividing the rows of one kv head.
    gpp = 1
    while gpp < (4 if head_dim == 256 else 8) and rows % (gpp * 2) == 0:
        gpp *= 2
    return gpp


def _decode_gqa_torch(q, k, v, kv_lengths, causal, window=0):
    batch, heads, query_length, head_dim = q.shape
    _, kv_heads, kv_capacity, _ = k.shape
    groups = heads // kv_heads
    scores = torch.matmul(q.float().reshape(batch, kv_heads, groups * query_length, head_dim),
                          k.float().transpose(-1, -2)) * head_dim ** -0.5
    end = kv_lengths.to(torch.int64).view(batch, 1, 1)
    limit = end if window else end.clamp(0, kv_capacity)
    if causal:
        limit = limit - query_length + 1 + torch.arange(query_length, device=q.device)
    limit = limit.expand(batch, 1, query_length).repeat(1, 1, groups).unsqueeze(-1)
    slots = torch.arange(kv_capacity, device=q.device)
    if window:
        positions = end.unsqueeze(-1) - 1 - ((end.unsqueeze(-1) - 1 - slots) % kv_capacity)
        visible = (positions >= 0) & (positions < limit) & (positions >= limit - window)
        scores.masked_fill_(~visible, float("-inf"))
    else:
        scores.masked_fill_(slots >= limit, float("-inf"))
    lse = scores.logsumexp(-1)
    # an empty range (no slot) is written as zeros, not 0/0
    probs = torch.exp(scores - lse.masked_fill(lse == float("-inf"), 0.0).unsqueeze(-1))
    out = torch.matmul(probs, v.float()).view(batch, kv_heads, groups, query_length, head_dim)
    return (out.permute(0, 3, 1, 2, 4).reshape(batch, query_length, heads * head_dim).to(q.dtype),
            lse.view(batch, heads, query_length))


def flash_attention_decode_gqa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kv_lengths: torch.Tensor, return_lse: bool = False,
    causal: bool = True, window: int = 0,
) -> torch.Tensor:
    """GQA decode attention for q [B, H, S, D] over k/v [B, Hk, capacity, D].

    Causal: query row j of batch b attends cache slots < kv_lengths[b] - S + j + 1 (the
    speculative verify staircase; S == 1 is plain decode). Otherwise every row attends slots <
    kv_lengths[b], which is how a verify tree reads its committed prefix. Returns
    [B, S, H*D], with the fp32 log-sum-exp of the scaled scores [B, H, S] as a second value
    when return_lse. At head dimensions 128/256 the native kernel takes FP16 or FP32 on
    Turing and BF16 on newer CUDA devices and supported HIP devices. Other inputs use torch.

    With window > 0, kv_lengths are absolute exclusive end positions, not clamped lengths.
    Logical position t occupies slot t % capacity. Each row sees its last window tokens;
    causal=False gives every row the same window ending at kv_lengths[b].
    """
    batch, heads, query_length, head_dim = q.shape
    _, kv_heads, kv_capacity, _ = k.shape
    if window < 0 or window > kv_capacity or (window and causal and window + query_length - 1 > kv_capacity):
        raise ValueError("ring decode requires capacity >= window + query_length - 1")
    if head_dim not in (128, 256) or not flash_attention_decode_gqa_is_available(q.device, q.dtype) or (window and q.dtype != torch.bfloat16):
        output, softmax_lse = _decode_gqa_torch(q, k, v, kv_lengths, causal, window)
        if return_lse:
            return output, softmax_lse
        return output
    if _hip_backend is None and q.dtype in (torch.float16, torch.float32):
        output, softmax_lse = _turing_cache_decode(q, k, v, kv_lengths, causal)
        return (output, softmax_lse) if return_lse else output
    output = torch.empty((batch, query_length, heads * head_dim), dtype=q.dtype, device=q.device)
    multiprocessors = torch.cuda.get_device_properties(q.device).multi_processor_count
    rows = batch * heads * query_length
    softmax_lse = torch.empty(rows, dtype=torch.float32, device=q.device)
    if _hip_backend is not None:
        # The HIP kernel always runs the G*S rows of a kv head together, groups_per_pass rows
        # per CTA.
        per_head = heads // kv_heads * query_length
        num_splits = _num_splits(
            batch * kv_heads * (per_head // _hip_groups_per_pass(per_head, head_dim)),
            kv_capacity, multiprocessors, 128)
    else:
        # S == 1 folds the group heads into query rows (one pass over K/V per kv head), so the
        # kernel then runs kv_heads CTAs per split rather than heads.
        num_splits = _num_splits(
            batch * (kv_heads if query_length == 1 else heads), kv_capacity, multiprocessors,
            128 if head_dim == 128 else 64)
    if num_splits > 1:
        softmax_lse_accum = torch.empty(num_splits * rows, dtype=torch.float32, device=q.device)
        output_accum = torch.empty(num_splits * rows * head_dim, dtype=torch.float32, device=q.device)
    else:
        softmax_lse_accum = output_accum = softmax_lse[:0]
    if _hip_backend is not None:
        _hip_backend.flash_decode_gqa(
            q, k, v, kv_lengths, output, softmax_lse, softmax_lse_accum, output_accum, num_splits,
            causal, window)
    else:
        _cuda_backend._C.flash_attention_decode_gqa(
            *map(
                _cuda_backend._wrap_for_dlpack,
                (q, k, v, kv_lengths, output, softmax_lse, softmax_lse_accum, output_accum),
            ),
            num_splits,
            causal,
            torch.cuda.current_stream(q.device).cuda_stream,
            window,
        )
    if return_lse:
        return output, softmax_lse.view(batch, heads, query_length)
    return output


def _tree_merge_torch(out, lse, q, k, v, mask, merged):
    batch, heads, rows, head_dim = q.shape
    groups = heads // k.shape[1]
    kf = k.float().repeat_interleave(groups, dim=1)
    vf = v.float().repeat_interleave(groups, dim=1)
    scores = torch.matmul(q.float(), kf.transpose(-1, -2)) * head_dim ** -0.5  # [B, H, row, t]
    allowed = (mask.view(rows, 1) >> torch.arange(rows, device=q.device)) & 1
    scores.masked_fill_(allowed == 0, float("-inf"))
    m = torch.maximum(lse, scores.amax(-1))
    w_flash = torch.exp(lse - m)
    w = torch.exp(scores - m.unsqueeze(-1))
    denom = w_flash + w.sum(-1)
    acc = out.view(batch, rows, heads, head_dim).transpose(1, 2).float() * w_flash.unsqueeze(-1)
    # One verification row has a single weight per head. Expressing the scale
    # directly also avoids compiling a batched outer-product kernel on Turing.
    acc = acc + (w * vf if rows == 1 else torch.matmul(w, vf))
    merged.copy_((acc / denom.unsqueeze(-1)).transpose(1, 2).reshape(batch, rows, heads * head_dim))
    return merged


def flash_attention_decode_tree_merge(
    out: torch.Tensor, lse: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    mask: torch.Tensor, merged: torch.Tensor,
) -> torch.Tensor:
    """Fold a verify tree's own rows into a prefix-only decode result.

    ``out`` [B, S, H*D] and ``lse`` [B, H, S] come from flash_attention_decode_gqa over the
    committed prefix with causal=False; q [B, H, S, D] and k/v [B, Hk, S, D] are the verify
    rows' own rotated query/key/value, and mask [S] int32 the rows each row attends inside the
    step (bit t = row t, including itself). Writes and returns ``merged`` [B, S, H*D]."""
    if q.shape[-1] != 256 or not flash_attention_decode_gqa_is_available(q.device, q.dtype):
        return _tree_merge_torch(out, lse, q, k, v, mask, merged)
    if _hip_backend is not None:
        _hip_backend.flash_decode_tree_merge(out, lse, q, k, v, mask, merged)
        return merged
    kernel = (_cuda_backend._C.flash_attention_decode_tree_merge if q.dtype == torch.bfloat16
              else _cuda_backend._C.turing_tree_merge)
    kernel(
        *map(_cuda_backend._wrap_for_dlpack, (out, lse, q, k, v, mask, merged)),
        torch.cuda.current_stream(q.device).cuda_stream,
    )
    return merged


def flash_attention_decode_step_merge(
    out: torch.Tensor, lse: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    merged: torch.Tensor,
) -> torch.Tensor:
    """Fold the current step's rows causally into a prefix-only decode result."""
    mask = (1 << torch.arange(1, q.shape[2] + 1, device=q.device, dtype=torch.int32)) - 1
    return flash_attention_decode_tree_merge(out, lse, q, k, v, mask, merged)
