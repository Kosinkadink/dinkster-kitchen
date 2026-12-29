"""Calls the Ring attention wrappers of whichever dinkster_kitchen is first on the path, on one
CUDA device, and reports what they returned and how long a call took to enqueue.

Two installs that differ in flash_attention.py alone are compared by running this once for each
and giving both reports to summary.py. Nothing wraps or counts the wrappers while they are timed.

  --mode check   outputs as SHA-256, on the default stream, on other streams and threads, through
                 graph capture and replay, with tensor subclasses, and what bad input raises
  --mode time    time from call to return with no wait inside, one call at a time on an idle
                 device and as blocks of three partial and three update calls
  --mode settle  the one-call timing of whole and partial at the rank shape again, with the
                 calling thread kept spinning for a set time between the wait and the call
"""
import argparse
import contextlib
import functools
import gc
import hashlib
import itertools
import json
import os
import threading
import time
from pathlib import Path

options = argparse.ArgumentParser()
options.add_argument("--mode", choices=("check", "time", "settle"), required=True)
options.add_argument("--name", required=True)
options.add_argument("--out", type=Path, required=True)
options.add_argument("--no-raw-stream", action="store_true",
                     help="remove torch._C._cuda_getCurrentRawStream before any wrapper is called")
options.add_argument("--calls", type=int, default=200)
options.add_argument("--blocks", type=int, default=200)
options.add_argument("--warm", type=int, default=20)
options.add_argument("--core", type=int, help="pin the calling thread to this CPU while timing")
options.add_argument("--rank-tokens", type=int, default=22565)
options = options.parse_args()

import torch  # noqa: E402

import dinkster_kitchen as ck  # noqa: E402
import dinkster_kitchen.flash_attention as fa  # noqa: E402
from dinkster_kitchen.backends import cuda as backend  # noqa: E402

# PyTorch imports the call by name while it loads, so it is removed only now. The wrappers look
# it up on every launch.
removed = False
if options.no_raw_stream and hasattr(torch._C, "_cuda_getCurrentRawStream"):
    del torch._C._cuda_getCurrentRawStream
    removed = True

DEVICE = torch.device("cuda", 0)
NAN = float("nan")
# batch, heads, queries, keys, where the keys are split in two
SHAPES = {"kitchen": (2, 3, 133, 115, 37), "h3": (1, 56, 2048, 3072, 1021)}
report = {"name": options.name, "mode": options.mode, "cases": {}, "errors": {}}
report["setup"] = {
    "flash_attention": str(Path(fa.__file__).resolve()),
    "flash_attention_sha256": hashlib.sha256(Path(fa.__file__).read_bytes()).hexdigest(),
    "extension": str(Path(backend._C.__file__).resolve()),
    "extension_sha256": hashlib.sha256(Path(backend._C.__file__).read_bytes()).hexdigest(),
    "torch": torch.__version__, "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0),
    "capability": list(torch.cuda.get_device_capability(0)),
    "allocator": torch.cuda.get_allocator_backend(),
    "raw_stream_removed": removed, "raw_stream": hasattr(torch._C, "_cuda_getCurrentRawStream"),
    "has_ring_stream": hasattr(fa, "_ring_stream"),
    "has_ck": hasattr(backend._C, "ring_ck_bytes"),
}


def digest(tensor):
    # The copy to the host is made on the calling thread's current stream.
    data = tensor.detach().as_subclass(torch.Tensor).cpu().contiguous()
    return hashlib.sha256(data.view(torch.uint8).numpy().tobytes()).hexdigest()


def operands(shape, seed, subclass=None):
    """Queries and keys as packed rows seen as [B,H,S,128], values contiguous, as callers hold them."""
    b, h, q, k, split = SHAPES[shape] if isinstance(shape, str) else shape
    generator = torch.Generator().manual_seed(seed)
    queries = torch.randn(b, q, h, 128, generator=generator).bfloat16().to(DEVICE).transpose(1, 2)
    keys = torch.randn(b, k, h, 128, generator=generator).bfloat16().to(DEVICE).transpose(1, 2)
    values = torch.randn(b, h, k, 128, generator=generator).bfloat16().to(DEVICE)
    if subclass is not None:
        queries, keys, values = (
            t.as_subclass(kind) if kind else t
            for t, kind in zip((queries, keys, values), subclass, strict=True)
        )
    torch.cuda.synchronize()
    return queries, keys, values, split


def ring(queries, keys, values, split, partial=None, seen=None):
    """Two uneven partitions joined, as tests/test_flash_attention.py joins them."""
    partial = partial or ck.ring_partial_bf16
    seen = {} if seen is None else seen
    b, h, q, _ = queries.shape
    plain = queries.as_subclass(torch.Tensor)
    acc = torch.full((b, q, h, 128), NAN, device=DEVICE)
    mass = torch.full((b, h, q), NAN, device=DEVICE)
    dest = plain.new_zeros(b, 2 * q, h, 128)
    for step, span in enumerate((slice(0, split), slice(split, None))):
        part, lse = partial(queries, keys[:, :, span], values[:, :, span])
        seen[f"part{step}"], seen[f"lse{step}"] = digest(part), digest(lse)
        ck.ring_update(acc, mass, part.transpose(1, 2), lse, step, dest[:, ::2] if step else None)
        seen[f"acc{step}"], seen[f"mass{step}"] = digest(acc), digest(mass)
    seen["dest"] = digest(dest)
    return seen, acc, mass, dest


def whole(queries, keys, values, split=None):
    return {"whole": digest(ck.attend_bf16(queries, keys, values))}


def case(name, body):
    try:
        report["cases"][name] = body()
    except Exception as error:  # an arm that fails is reported, and the other arm must fail alike
        report["errors"][name] = f"{type(error).__name__}: {error}"[:400]
    torch.cuda.synchronize()


def raises(body):
    try:
        body()
    except Exception as error:
        return f"{type(error).__name__}: {error}"[:300]
    return "nothing raised"


def stream_selection():
    """What the candidate hands the extension as the stream, against PyTorch's current stream."""
    if not hasattr(fa, "_ring_stream"):
        return None
    return fa._ring_stream(DEVICE) == torch.cuda.current_stream(DEVICE).cuda_stream


def busy(stream, seconds=2.5):
    """Queues products on a stream that keep it occupied for about the given time. Nothing is
    allocated or freed while they are queued; the caller holds what is returned until it has
    waited for the device."""
    with torch.cuda.stream(stream):
        a = torch.randn(6144, 6144, device=DEVICE) / 78
        b, c = a.clone(), a.clone()
        for _ in range(2):
            torch.mm(a, b, out=c)
        torch.cuda.current_stream().synchronize()
        start = time.perf_counter()
        torch.mm(a, c, out=b)
        torch.cuda.current_stream().synchronize()
        one = max(time.perf_counter() - start, 1e-4)
        for _ in range(int(seconds / one / 2) + 1):
            torch.mm(a, b, out=c)
            torch.mm(a, c, out=b)
    return a, b, c


def on_callers_stream(caller, other, seed, body, idle=None):
    """Runs body where `caller` is the current stream (None: whatever the thread has) while
    `other` is occupied, waits for the
    caller's stream alone, and reads the result. The inputs are new, so memory that an earlier
    call left behind cannot pass for the result. Returns what was read and whether the other
    stream was still occupied when it was read."""
    inputs = operands("h3", seed)
    held = busy(other)
    occupied_before = not other.query()
    with contextlib.nullcontext() if caller is None else torch.cuda.stream(caller):
        calling = torch.cuda.current_stream(DEVICE).cuda_stream
        selection = stream_selection()
        read = body(*inputs)
    occupied_after = not other.query()
    torch.cuda.synchronize()
    del held
    expected = (idle or body)(*inputs)
    return {"read": read, "expected_when_idle": expected, "right": read == expected,
            "calling_stream_is_default": calling == torch.cuda.default_stream(DEVICE).cuda_stream,
            "other_stream_occupied_before": occupied_before,
            "other_stream_occupied_when_read": occupied_after, "stream_selection": selection}


def in_thread(body):
    result = {}

    def run():
        try:
            result["value"] = body()
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"[:400]

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    if "error" in result:
        raise RuntimeError(result["error"])
    return result["value"]


def captured(what):
    """Captures one wrapper call in a graph, changes its inputs in place, replays it, and compares
    with a call outside any graph on the changed inputs."""
    first = operands("h3", 4101)
    second = operands("h3", 4102)
    queries, keys, values, split = first
    keys, values = keys[:, :, :split], values[:, :, :split]
    b, h, q, _ = queries.shape
    part0, lse0 = ck.ring_partial_bf16(queries, keys, values)
    part0, acc = part0.transpose(1, 2).contiguous(), torch.zeros(b, q, h, 128, device=DEVICE)
    mass, dest = torch.zeros(b, h, q, device=DEVICE), part0.new_zeros(b, q, h, 128)
    ck.ring_update(acc, mass, part0, lse0, 0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):  # warm, as Kitchen's graph tests do
        ck.attend_bf16(queries, keys, values)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    def call():
        if what == "whole":
            return (ck.attend_bf16(queries, keys, values),)
        if what == "partial":
            return ck.ring_partial_bf16(queries, keys, values)
        if what == "ck":
            return ck.ring_partial_ck_int8(queries, keys, values)
        ck.ring_update(acc, mass, part0, lse0, 1, dest)
        return acc, mass, dest

    saved = acc.clone(), mass.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selection = stream_selection()
        outputs = call()
    torch.cuda.synchronize()
    queries.copy_(second[0])
    keys.copy_(second[1][:, :, :split])
    values.copy_(second[2][:, :, :split])
    if what == "update":
        part1, lse1 = ck.ring_partial_bf16(queries, keys, values)
        part0.copy_(part1.transpose(1, 2))
        lse0.copy_(lse1)
        acc.copy_(saved[0])
        mass.copy_(saved[1])
        dest.zero_()
    torch.cuda.synchronize()
    graph.replay()
    torch.cuda.synchronize()
    replayed = [digest(t) for t in outputs]
    if what == "update":
        acc.copy_(saved[0])
        mass.copy_(saved[1])
        dest.zero_()
    eager = [digest(t) for t in call()]
    return {"replayed": replayed, "outside_a_graph": eager, "right": replayed == eager,
            "stream_selection_during_capture": selection}


def reference_check():
    """Kitchen's own tolerances against FP32 PyTorch, at its test shape."""
    queries, keys, values, split = operands("kitchen", 1064)
    _, acc, mass, dest = ring(queries, keys, values, split)
    scores = (queries.float() @ keys.float().transpose(-1, -2)) / 128**0.5
    expected = scores.softmax(-1) @ values.float()
    joined = ck.attend_bf16(queries, keys, values)
    return {
        "mass_largest_error": float((mass - scores.logsumexp(-1)).abs().max()),
        "rows_largest_error": float((acc.transpose(1, 2) - expected).abs().max()),
        "whole_largest_error": float((joined.float() - expected).abs().max()),
        "mass_within_2e-5": bool(torch.allclose(mass, scores.logsumexp(-1), atol=2e-5, rtol=0)),
        "rows_within_tolerance": bool(torch.allclose(acc.transpose(1, 2), expected, atol=0.005, rtol=0.01)),
        "dest_is_rounded_rows": bool(torch.equal(dest[:, ::2], acc.bfloat16())),
        "dest_gaps_untouched": not bool(dest[:, 1::2].count_nonzero()),
        "whole_equals_one_partition": bool(torch.equal(joined, ck.ring_partial_bf16(queries, keys, values)[0])),
    }


class Sub(torch.Tensor):
    pass


def check_shape(shape):
    case(f"{shape} default stream ring", lambda: ring(*operands(shape, 11))[0])
    case(f"{shape} default stream whole", lambda: whole(*operands(shape, 11)))
    case(f"{shape} default stream ring again", lambda: ring(*operands(shape, 11))[0])

    def other_stream():
        with torch.cuda.stream(torch.cuda.Stream()):
            inputs = operands(shape, 11)
            return {**ring(*inputs)[0], **whole(*inputs), "stream_selection": stream_selection()}

    def other_thread():
        with torch.cuda.stream(torch.cuda.Stream()):
            return in_thread(other_stream)

    case(f"{shape} other stream", other_stream)
    case(f"{shape} other stream in another thread", other_thread)
    case(f"{shape} subclass inputs", lambda: {
        **ring(*operands(shape, 11, (Sub, Sub, Sub)))[0], **whole(*operands(shape, 11, (Sub, Sub, Sub)))})
    case(f"{shape} one subclass input", lambda: {
        **ring(*operands(shape, 11, (None, Sub, None)))[0], **whole(*operands(shape, 11, (None, Sub, None)))})
    case(f"{shape} CK ring", lambda: ring(*operands(shape, 11), partial=ck.ring_partial_ck_int8)[0])


def partial_read(q, k, v, s):
    return [digest(t) for t in ck.ring_partial_bf16(q, k[:, :, :s], v[:, :, :s])]


def check_launch(label, body, seed, made, default):
    case(f"launch on a made stream while the default stream is occupied: {label}",
         lambda: on_callers_stream(made, default, seed, body))
    case(f"launch on the default stream while a made stream is occupied: {label}",
         lambda: on_callers_stream(default, made, seed + 1, body))

    def thread_default():
        # The thread sets no stream, so its current stream is the default one, while the
        # thread that started it has a made stream current and occupied.
        with torch.cuda.stream(made):
            return in_thread(lambda: on_callers_stream(None, made, seed + 2, body))

    def thread_made():
        return in_thread(lambda: on_callers_stream(torch.cuda.Stream(), default, seed + 3, body))

    case(f"launch in a thread with no stream set while its starter's stream is occupied: {label}",
         thread_default)
    case(f"launch in a thread on its own stream while the default stream is occupied: {label}",
         thread_made)


def check():
    case("against FP32 PyTorch", reference_check)
    for shape in SHAPES:
        check_shape(shape)
    case("default stream selection", stream_selection)

    made, default = torch.cuda.Stream(), torch.cuda.default_stream(DEVICE)

    def joined(q, k, v, s):
        return digest(ck.attend_bf16(q, k, v))

    def ck_partial(q, k, v, s):
        return [digest(t) for t in ck.ring_partial_ck_int8(q, k[:, :, :s], v[:, :, :s])]

    def update(q, k, v, s):
        return ring(q, k, v, s)[0]

    for label, body, seed in (("partial", partial_read, 500), ("whole", joined, 510), ("update", update, 520),
                              ("CK partial", ck_partial, 530)):
        check_launch(label, body, seed, made, default)

    def misplaced(q, k, v, s):
        # Launched on purpose on the occupied stream and read on the caller's: what the checks
        # above would read if a wrapper handed the extension the wrong stream.
        occupied = made if torch.cuda.current_stream(DEVICE).cuda_stream == default.cuda_stream else default
        with torch.cuda.stream(occupied):
            outputs = ck.ring_partial_bf16(q, k[:, :, :s], v[:, :, :s])
        return [digest(t) for t in outputs]

    case("control: a launch on the occupied stream is read as wrong on a made stream",
         lambda: on_callers_stream(made, default, 590, misplaced, partial_read))
    case("control: a launch on the occupied stream is read as wrong on the default stream",
         lambda: on_callers_stream(default, made, 591, misplaced, partial_read))

    for what in ("whole", "partial", "update", "ck"):
        case(f"capture and replay: {what}", functools.partial(captured, what))

    queries, keys, values, _ = operands("kitchen", 11)
    grad = queries.clone().requires_grad_()
    report["cases"]["what bad input raises"] = {
        "requires_grad": raises(lambda: ck.ring_partial_bf16(grad, keys, values)),
        "host tensors": raises(lambda: ck.ring_partial_bf16(queries.cpu(), keys.cpu(), values.cpu())),
        "one host tensor": raises(lambda: ck.ring_partial_bf16(queries, keys.cpu(), values)),
        "another scale": raises(lambda: ck.ring_partial_bf16(queries, keys, values, 0.125)),
        "misaligned values": raises(lambda: ck.ring_partial_bf16(queries, keys, values[..., 1:])),
        "update with requires_grad": raises(lambda: ck.ring_update(
            grad.float(), torch.zeros(2, 3, 133, device=DEVICE), queries.transpose(1, 2),
            torch.zeros(2, 3, 133, device=DEVICE), 0)),
    }


def quantiles(samples):
    ordered = sorted(samples)
    pick = lambda fraction: ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]  # noqa: E731
    return {"n": len(ordered), "min": ordered[0], "p10": pick(0.1), "median": pick(0.5), "p90": pick(0.9),
            "mean": sum(ordered) / len(ordered)}


def timed(label, body, count, group=1, settle=0):
    """Nanoseconds from call to return, each call starting on an idle device, `settle`
    nanoseconds after the wait for the device returned."""
    samples = []
    for index in range(options.warm + count):
        torch.cuda.synchronize()
        until = time.perf_counter_ns() + settle
        while time.perf_counter_ns() < until:
            pass
        start = time.perf_counter_ns()
        result = body()
        end = time.perf_counter_ns()
        if index >= options.warm:
            samples.append(end - start)
        del result
    torch.cuda.synchronize()
    report["cases"][label] = {"calls_per_sample": group, **quantiles(samples), "samples": samples}


def time_shape(shape_name, shape):
    queries, keys, values, part_keys = operands(shape, 77)
    b, h, q, _ = queries.shape
    hops = [(keys[:, :, i * part_keys:(i + 1) * part_keys], values[:, :, i * part_keys:(i + 1) * part_keys])
            for i in range(3)]
    acc = torch.zeros(b, q, h, 128, device=DEVICE)
    mass = torch.zeros(b, h, q, device=DEVICE)
    dest = queries.new_zeros(b, q, h, 128)
    part, lse = ck.ring_partial_bf16(queries, *hops[0])
    packed = part.transpose(1, 2)
    ck.ring_update(acc, mass, packed, lse, 0)
    torch.cuda.synchronize()

    def block():
        for step, (k, v) in enumerate(hops):
            rows, weights = ck.ring_partial_bf16(queries, k, v)
            ck.ring_update(acc, mass, rows.transpose(1, 2), weights, step, dest if step == 2 else None)

    def lookups():
        for _ in range(6):
            torch.cuda.current_stream()

    gc.collect()
    gc.disable()
    timed(f"{shape_name}: whole", lambda: ck.attend_bf16(queries, *hops[0]), options.calls)
    timed(f"{shape_name}: partial", lambda: ck.ring_partial_bf16(queries, *hops[0]), options.calls)
    timed(f"{shape_name}: partial CK", lambda: ck.ring_partial_ck_int8(queries, *hops[0]), options.calls)
    timed(f"{shape_name}: update first", lambda: ck.ring_update(acc, mass, packed, lse, 0), options.calls)
    timed(f"{shape_name}: update merge", lambda: ck.ring_update(acc, mass, packed, lse, 1), options.calls)
    ck.ring_update(acc, mass, packed, lse, 0)
    timed(f"{shape_name}: update last", lambda: ck.ring_update(acc, mass, packed, lse, 2, dest), options.calls)
    timed(f"{shape_name}: block of three hops", block, options.blocks, group=6)
    with torch.cuda.stream(torch.cuda.Stream()):
        timed(f"{shape_name}: block of three hops on a made stream", block, options.blocks, group=6)
    if shape_name == "kitchen":
        timed("six torch.cuda.current_stream() calls", lookups, options.calls, group=6)
    gc.enable()
    report["cases"][f"{shape_name}: outputs"] = {"acc": digest(acc), "mass": digest(mass), "dest": digest(dest)}


def timing():
    if options.core is not None:
        os.sched_setaffinity(0, {options.core})  # the calling thread only
    report["setup"]["core"] = options.core
    clock = [time.perf_counter_ns() for _ in range(2001)]
    report["setup"]["clock_ns"] = quantiles([b - a for a, b in itertools.pairwise(clock)])["median"]
    tokens = options.rank_tokens
    time_shape("kitchen", (2, 3, 133, 345, 115))
    torch.cuda.empty_cache()
    time_shape("rank", (1, 56, tokens, 3 * tokens, tokens))


def settling():
    if options.core is not None:
        os.sched_setaffinity(0, {options.core})  # the calling thread only
    report["setup"]["core"] = options.core
    tokens = options.rank_tokens
    queries, keys, values, _ = operands((1, 56, tokens, tokens, tokens), 77)
    ck.attend_bf16(queries, keys, values)
    gc.collect()
    gc.disable()
    for label, settle in (("0", 0), ("20", 20), ("100", 100), ("500", 500), ("0 again", 0)):
        timed(f"rank: whole, spin {label} us", lambda: ck.attend_bf16(queries, keys, values),
              options.calls, settle=settle * 1000)
        timed(f"rank: partial, spin {label} us", lambda: ck.ring_partial_bf16(queries, keys, values),
              options.calls, settle=settle * 1000)
    gc.enable()


started = time.time()
if options.mode == "check":
    check()
elif options.mode == "time":
    timing()
else:
    settling()
report["seconds"] = time.time() - started
options.out.mkdir(parents=True, exist_ok=True)
(options.out / f"{options.name}.json").write_text(json.dumps(report, indent=1) + "\n")
shown = {name: ({k: v for k, v in value.items() if k != "samples"} if isinstance(value, dict) else value)
         for name, value in report["cases"].items()}
print(json.dumps({"name": options.name, "errors": report["errors"],
                  "cases": len(shown) if options.mode == "check" else shown}, indent=1))
