"""Opt-in, single-process Ulysses transport for equal CUDA BF16 partitions.

Call from one thread with each device's producer stream current. Results are
ready on those same streams. Peer access stays enabled for the CUDA contexts.
Only the native, non-expandable Torch allocator is supported.
"""

from functools import cache

import torch
from torch.utils.dlpack import to_dlpack

from dinkster_kitchen.backends.cuda import _C


@cache
def _enable_peers(devices):
    pairs = [(a, b) for a in devices for b in devices if a != b]
    if not all(torch.cuda.can_device_access_peer(a, b) for a, b in pairs):
        raise RuntimeError("Ulysses requires bidirectional CUDA peer access")
    for device, peer in pairs:
        with torch.cuda.device(device):
            _C._enable_ulysses_peer(peer)


def _barrier(streams):
    # Record all events before waiting: an earlier wait must never depend on
    # a later stream's wait. No host synchronization on the successful path.
    events = [stream.record_event() for stream in streams]
    for i, stream in enumerate(streams):
        for j, event in enumerate(events):
            if i != j:
                stream.wait_event(event)


def _scatter(inputs, reverse):
    world = len(inputs)
    if not 2 <= world <= 8:
        raise ValueError("Ulysses requires 2 to 8 ranks")
    shape = inputs[0].shape
    if len(shape) != 4 or min(shape) < 1 or shape[1 if reverse else 2] % world:
        raise ValueError("Expected nonempty BSHD with equal Ulysses partitions")
    b, s, h, d = shape
    for x in inputs:
        if (
            x.shape != shape
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or x.layout != torch.strided
            or x.requires_grad
            or x.is_neg()
            or x.stride(3) != 1
            or (h > 1 and x.stride(2) != d)
            or (reverse and not x.is_contiguous())
        ):
            raise ValueError("Expected matching CUDA BF16 BSHD inference tensors with packed heads")
    devices = tuple(x.get_device() for x in inputs)
    if len(set(devices)) != world:
        raise ValueError("Each Ulysses rank needs its own CUDA device")
    if _C is None or not hasattr(_C, "_ulysses_scatter"):
        raise RuntimeError("Kitchen CUDA peer scatter is unavailable")
    settings = getattr(torch._C, "_accelerator_getAllocatorSettings", None)
    if (
        torch.cuda.get_allocator_backend() != "native"
        or settings is None
        or "expandable_segments:true" in settings().lower().replace(" ", "")
    ):
        raise RuntimeError("Ulysses requires the native non-expandable CUDA allocator")
    streams = [torch.cuda.current_stream(device) for device in devices]
    for device in devices:
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Ulysses peer scatter does not support CUDA graph capture")
    _enable_peers(devices)
    target = (b, s // world, h * world, d) if reverse else (b, s * world, h // world, d)
    outputs = [torch.empty(target, dtype=x.dtype, device=x.device) for x in inputs]
    # A recycled destination may still have work pending on its own stream.
    _barrier(streams)
    try:
        for rank, (x, stream) in enumerate(zip(inputs, streams, strict=True)):
            with torch.cuda.device(x.device):
                x.record_stream(stream)
                _C._ulysses_scatter(
                    to_dlpack(x), [to_dlpack(y) for y in outputs], rank, reverse, stream.cuda_stream
                )
        # Join remote writes before either consuming or recycling any output.
        _barrier(streams)
    except BaseException as error:
        # A partial launch cannot release peer buffers while writers are live.
        for stream in streams:
            try:
                stream.synchronize()
            except RuntimeError as failure:
                error.add_note(f"Ulysses stream cleanup: {failure}")
        raise
    return outputs


def seq_to_heads(inputs):
    """Split heads across ranks and concatenate sequences, including fused QKV views."""
    return _scatter(inputs, False)


def heads_to_seq(inputs, counts):
    """Split packed BSHD attention results into equal token counts and restore heads."""
    if (
        not inputs
        or inputs[0].ndim != 4
        or list(counts) != [inputs[0].shape[1] // len(inputs)] * len(inputs)
    ):
        raise ValueError("Expected equal sequence counts covering the attention result")
    return _scatter(inputs, True)
