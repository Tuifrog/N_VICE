#!/usr/bin/env python3
"""Standalone buffered file-I/O benchmark. Uses only freshly generated data."""
import argparse
import concurrent.futures
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
import zlib


def make_groups(offsets, block, max_group):
    groups = []
    for idx, offset in enumerate(offsets):
        if (groups and len(groups[-1][1]) < max_group
                and groups[-1][0] + len(groups[-1][1]) * block == offset):
            groups[-1][1].append(idx)
        else:
            groups.append((offset, [idx]))
    return groups


def percentile(values, q):
    values = sorted(values)
    return round(values[max(0, math.ceil(q * len(values)) - 1)] / 1e6, 3)


def run(path, offsets, block, workers, max_group):
    groups = make_groups(offsets, block, max_group)
    def read_partition(part):
        times, checks = [], []
        with open(path, "rb", buffering=0) as f:
            for offset, ids in part:
                start = time.perf_counter_ns()
                f.seek(offset)
                data = f.read(len(ids) * block)
                times.append(time.perf_counter_ns() - start)
                if len(data) != len(ids) * block:
                    raise IOError("Short read")
                for i, idx in enumerate(ids):
                    checks.append((idx, zlib.crc32(data[i * block:(i+1) * block])))
        return times, checks
    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        # Contiguous partitions; no cross-thread sharing of file positions.
        width = math.ceil(len(groups) / workers)
        parts = [groups[i:i+width] for i in range(0, len(groups), width)]
        results = list(pool.map(read_partition, parts))
    seconds = time.perf_counter() - start
    times = [t for ts, _ in results for t in ts]
    checks = sorted(c for _, cs in results for c in cs)
    return {
        "workers": workers, "group_limit": max_group, "requests": len(offsets),
        "logical_read_calls": len(groups), "bytes": len(offsets) * block,
        "seconds": round(seconds, 4),
        "mib_per_s": round(len(offsets) * block / 1048576 / seconds, 2),
        "call_p50_ms": percentile(times, .50), "call_p95_ms": percentile(times, .95),
        "call_p99_ms": percentile(times, .99), "call_max_ms": percentile(times, 1),
    }, checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", required=True, type=Path, help="Existing writable directory on the test volume")
    p.add_argument("--size-mib", type=int, default=256)
    p.add_argument("--requests", type=int, default=2048)
    p.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--seed", type=int, default=52)
    args = p.parse_args()
    block = 16 * 1024
    if not (8 <= args.size_mib <= 32768 and 1 <= args.requests <= 1000000
            and 1 <= args.repeats <= 10 and all(1 <= w <= 32 for w in args.workers)):
        p.error("Invalid size, requests, repeats or worker count")
    if not args.directory.is_dir():
        p.error("--directory must already exist")
    total_blocks = args.size_mib * 1048576 // block
    rng = random.Random(args.seed)
    seq = [(i % total_blocks) * block for i in range(args.requests)]
    rand = [rng.randrange(total_blocks) * block for _ in range(args.requests)]
    print(json.dumps({"kind": "buffered_file_test", "size_mib": args.size_mib,
        "block_bytes": block, "seed": args.seed,
        "note": "OS cache is NOT bypassed or flushed. Results are logical reads, not physical seeks."}))
    with tempfile.TemporaryDirectory(prefix="opt-io-bench-", dir=args.directory) as temp:
        path = Path(temp) / "synthetic.bin"
        with open(path, "wb") as f:
            for _ in range(args.size_mib):
                f.write(os.urandom(1048576))
            f.flush()
            os.fsync(f.fileno())
        for name, offsets in [("sequential", seq), ("random", rand)]:
            expected = None
            for rep in range(args.repeats):
                cases = [(w, g) for w in args.workers for g in (1, 8)]
                # Reverse ordering on alternate passes to reduce order bias.
                if rep % 2:
                    cases.reverse()
                for w, g in cases:
                    row, check = run(path, offsets, block, w, g)
                    if expected is None:
                        expected = check
                    elif check != expected:
                        raise RuntimeError("Payload mismatch between policies")
                    row.update(pattern=name, repeat=rep+1, crc32_match=True)
                    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
