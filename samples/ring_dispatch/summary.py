"""Compares the reports of launch.sh: what the two installs returned, case by case, and how long
their calls took to enqueue.

Usage: summary.py <output directory>
"""
import json
import statistics
import sys
from pathlib import Path

out = Path(sys.argv[1])
# What only the candidate can report about itself; not part of what the wrappers returned.
OWN = {"stream_selection", "stream_selection_during_capture"}


def load(name):
    path = out / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def returned(value):
    if isinstance(value, dict):
        return {key: returned(item) for key, item in value.items() if key not in OWN}
    return value


def flags(value):
    if not isinstance(value, dict):
        return ""
    notes = []
    if "right" in value:
        notes.append("right" if value["right"] else "WRONG")
    if "other_stream_occupied_when_read" in value:
        notes.append("other stream occupied when read" if value["other_stream_occupied_when_read"]
                     else "OTHER STREAM ALREADY IDLE")
        notes.append("calling stream is the default one" if value["calling_stream_is_default"]
                     else "calling stream is a made one")
    return "; ".join(notes)


def own(value):
    """What the candidate says of the stream it hands the extension."""
    if value is True or value is False:
        return "candidate hands over the current stream" if value else "CANDIDATE HANDS OVER ANOTHER STREAM"
    if isinstance(value, dict):
        for key in OWN & value.keys():
            if value[key] is not None:
                return own(value[key])
    return ""


checks = {name: load(f"check-{name}") for name in ("reference", "candidate", "candidate-no-raw-stream")}
reference = checks["reference"]
if reference:
    print("setup")
for name, report in checks.items():
    if report:
        setup = report["setup"]
        print(f"  {name}: flash_attention.py {setup['flash_attention_sha256'][:12]}, extension "
              f"{setup['extension_sha256'][:12]}, torch {setup['torch']}, {setup['device']} SM"
              f"{setup['capability'][0]}{setup['capability'][1]}, allocator {setup['allocator']}, "
              f"raw stream call present {setup['raw_stream']}, {report['seconds']:.0f} s")

different = 0
for name in ("candidate", "candidate-no-raw-stream"):
    report = checks[name]
    if not (reference and report):
        continue
    print(f"\nchecks: reference against {name}")
    for case in sorted(reference["cases"].keys() | report["cases"].keys() | reference["errors"].keys()
                       | report["errors"].keys()):
        ours, theirs = reference["cases"].get(case), report["cases"].get(case)
        our_error, their_error = reference["errors"].get(case), report["errors"].get(case)
        if case == "default stream selection":
            print(f"  {'':<10} {case}  [{own(theirs)}]")
            different += theirs is False
            continue
        if case.startswith("control"):
            caught = ours and theirs and ours["right"] is False and theirs["right"] is False
            different += not caught
            print(f"  {'caught' if caught else 'NOT CAUGHT':<10} {case}  [{flags(ours)} | {flags(theirs)}]")
            continue
        if our_error or their_error:
            same = our_error == their_error
            verdict = f"both raise {our_error}" if same else f"DIFFERENT: reference {our_error or 'returns'}; {name} {their_error or 'returns'}"
        else:
            same = returned(ours) == returned(theirs)
            verdict = "same" if same else "DIFFERENT"
        different += not same
        different += "ANOTHER" in own(theirs)
        notes = " | ".join(filter(None, (flags(ours), flags(theirs) if flags(theirs) != flags(ours) else "", own(theirs))))
        print(f"  {verdict:<10} {case}" + (f"  [{notes}]" if notes else ""))
        if case == "against FP32 PyTorch" and ours:
            print("             " + ", ".join(f"{key} {value:.3g}" if isinstance(value, float) else f"{key} {value}"
                                              for key, value in ours.items()))
        if case == "what bad input raises" and ours:
            for key, value in ours.items():
                print(f"             {key}: {value[:110]}")
if reference:
    print(f"\ncases that differ between installs: {different}")

within = 0
if reference:
    print("\nwithin the reference: the same inputs on other streams, in a thread and as subclasses")
    for shape in ("kitchen", "h3"):
        base = {**reference["cases"].get(f"{shape} default stream ring", {}),
                **reference["cases"].get(f"{shape} default stream whole", {})}
        for variant in ("default stream ring again", "other stream", "other stream in another thread",
                        "subclass inputs", "one subclass input"):
            for name, report in checks.items():
                value = returned((report or {}).get("cases", {}).get(f"{shape} {variant}"))
                if value is None:
                    continue
                same = all(base.get(key) == item for key, item in value.items())
                within += not same
                print(f"  {'same' if same else 'DIFFERENT':<10} {name}: {shape} {variant}")
    print(f"variants that differ from the default stream: {within}")

times = {}
pair = 1
while load(f"time{pair}-reference") and load(f"time{pair}-candidate"):
    for arm in ("reference", "candidate"):
        times.setdefault(arm, []).append(load(f"time{pair}-{arm}"))
    pair += 1
if times:
    count = len(times["reference"])
    core = times["reference"][0]["setup"].get("core")
    print(f"\ntiming: {count} processes of each install, calling thread on CPU {core}, clock step "
          f"{times['reference'][0]['setup']['clock_ns']} ns; microseconds from call to return")
    print(f"{'':<50} {'reference':>10} {'candidate':>10} {'saved':>8} {'':>7}  per call   medians of each process, reference | candidate")
    outputs = set()
    for case, value in times["reference"][0]["cases"].items():
        if case.endswith("outputs"):
            for arm in times:
                for report in times[arm]:
                    outputs.add((case, json.dumps(report["cases"][case], sort_keys=True)))
            continue
        medians = {arm: [report["cases"][case]["median"] / 1000 for report in times[arm]] for arm in times}
        ours, theirs = (statistics.median(medians[arm]) for arm in ("reference", "candidate"))
        group = value["calls_per_sample"]
        show = lambda values: " ".join(f"{v:.1f}" for v in values)  # noqa: E731
        print(f"{case:<50} {ours:10.2f} {theirs:10.2f} {ours - theirs:8.2f} {(theirs / ours - 1) * 100:+6.1f}%  "
              f"{(ours - theirs) / group:8.2f}   {show(medians['reference'])} | {show(medians['candidate'])}")
    cases = {case for case, _ in outputs}
    print(f"outputs after timing: {len(outputs)} distinct values for {len(cases)} cases "
          f"({'equal in every process' if len(outputs) == len(cases) else 'NOT EQUAL'})")

pair = 1
spins = []
while load(f"settle{pair}-reference") and load(f"settle{pair}-candidate"):
    spins += [(f"settle{pair}", arm, load(f"settle{pair}-{arm}")) for arm in ("reference", "candidate")]
    pair += 1
if spins:
    print("\none call at a time at the rank shape, with the calling thread spinning between the wait for the "
          "device and the call;\nmedian / 90th percentile in microseconds / calls of 100 over 18 microseconds")
    for name, arm, report in spins:
        print(f"  {name} {arm}")
        for case, value in report["cases"].items():
            ordered = sorted(value["samples"])
            print(f"    {case:<34} {ordered[len(ordered) // 2] / 1000:6.1f} {ordered[9 * len(ordered) // 10] / 1000:6.1f} "
                  f"{sum(1 for sample in ordered if sample > 18000):4d}")
