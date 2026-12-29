"""Reproducible CLI comparisons on macOS and Linux, using local data only."""

import argparse
import csv
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter


def measure(command, *, warmup=False):
    if warmup and sys.platform.startswith("linux"):
        # A fork of this Python process can inherit its large resident set
        # as the child's high-water mark. GNU time launches the codec from
        # a small process instead. Keep its overhead out of timed trials.
        with tempfile.TemporaryDirectory() as work:
            report = Path(work) / "rss"
            subprocess.run(["/usr/bin/time", "-f", "%M", "-o", report, "--", *command],
                           check=True)
            return 0.0, int(report.read_text()) / 1024
    start = perf_counter()
    with subprocess.Popen(command) as process:
        _, status, usage = os.wait4(process.pid, 0)
        elapsed = perf_counter() - start
        process.returncode = os.waitstatus_to_exitcode(status)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command)
    if sys.platform.startswith("linux"):
        return elapsed, 0.0
    return elapsed, usage.ru_maxrss / 1048576


def inputs(tree):
    files = sorted(
        (p for p in (tree / "crates").rglob("*.rs") if "src" in p.relative_to(tree).parts),
        key=lambda p: p.as_posix(),
    )
    if not files:
        raise ValueError("use --tree to point to a Trit source tree")
    yield "source", b"".join(p.read_bytes() for p in files), ("fast", "baseline", "best")
    jobs = b"".join(
        b'{"id":%d,"status":"ok","group":%d,"message":"job complete"}\n' % (i, i % 37)
        for i in range(280000)
    )
    yield "jobs-small", jobs[:256 << 10], ("baseline", "best")
    yield "jobs", jobs[:16 << 20], ("fast",)
    rng = random.Random(44)
    logs = bytearray()
    for i in range(300000):
        logs.extend(
            b"%06d /api/file/%x/%d status=200 elapsed=%dms ip=%s\n"
            % (i, rng.getrandbits(30), rng.randrange(50), rng.randrange(250),
               rng.randbytes(4).hex().encode())
        )
    yield "logs", bytes(logs[:16 << 20]), ("fast",)
    yield "random", random.Random(42).randbytes(8 << 20), ("fast",)


def trial(binary, zstd, mode, workers, data, src, tmp, warmup):
    archive, decoded = tmp / "archive", tmp / "out"
    if zstd:
        level = "-3" if mode == "fast" else "-19"
        concurrency = "--single-thread" if workers == 1 else f"-T{workers}"
        enc = [binary, "-q", level, concurrency, src, "-o", archive]
        dec = [binary, "-q", "-d", archive, "-o", decoded]
    else:
        cmd = [binary, "--threads", str(workers)]
        flags = [] if mode == "fast" else ["--" + mode]
        enc = cmd + flags + ["-c", src, archive]
        dec = cmd + ["-d", archive, decoded]
    et, em = measure(enc, warmup=warmup)
    dt, dm = measure(dec, warmup=warmup)
    if decoded.read_bytes() != data:
        raise ValueError(f"{binary} failed a round trip")
    return archive.read_bytes(), (et, dt, em, dm)


def compare(args, writer, name, data, mode, workers):
    builds = [("before", args.before), ("after", args.after)]
    if mode != "baseline":
        builds.append(("zstd-3" if mode == "fast" else "zstd-19", args.zstd))
    results = {label: [] for label, _ in builds}
    sizes = {}
    references = {}
    if args.v16_before and mode == "fast":
        # Compare the old binary with the new compatibility writer outside
        # the timed section. The default v1.7 header and trailer differ.
        references["before"] = subprocess.check_output(
            [args.after, "--compat", "--threads", str(workers), "-c", "-", "-"],
            input=data,
        )
        if references["before"][4:8] != bytes([1, 6, 0, 16]):
            raise ValueError("expected a v1.6 compatibility archive")
    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / "input"
        source.write_bytes(data)
        for run in range(args.runs + 1):
            # One warmup per binary, then rotate execution order each trial.
            for label, binary in builds:
                zstd = label.startswith("zstd")
                with tempfile.TemporaryDirectory(dir=work) as tmp:
                    archive, metrics = trial(
                        binary, zstd, mode, workers, data, source, Path(tmp), warmup=run == 0
                    )
                if not zstd:
                    key = label if (args.v16_before or args.compare_sizes) and mode == "fast" else "shared"
                    if references.setdefault(key, archive) != archive:
                        raise ValueError(f"Trit archive changed for {name} {mode} {workers}")
                sizes[label] = len(archive)
                results[label].append(metrics)
            builds = builds[1:] + builds[:1]
    if args.v16_before and mode == "fast":
        if references["after"][4:8] != bytes([1, 7, 0, 32]) or sizes["before"] != sizes["after"]:
            raise ValueError(f"expected same-size v1.7 output for {name} {workers}")
    for label, samples in results.items():
        enc, dec, em, dm = zip(*samples)
        mb = len(data) / 1e6
        writer.writerow([name, mode, workers, label, args.runs, len(data), sizes[label],
                         round(mb / median(enc[1:]), 2), round(mb / median(dec[1:]), 2),
                         round(max(em), 2), round(max(dm), 2)])
        sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--tree", required=True, type=Path)
    parser.add_argument("--zstd", default="zstd")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--fast-only", action="store_true", help="measure everyday mode only")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-sizes", action="store_true",
                            help="allow different fast archives across builds, checking repeatability within each")
    comparison.add_argument("--v16-before", action="store_true",
                            help="compare v1.6 with v1.7 and verify --compat against v1.6")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("sample mode threads build runs bytes compressed encode_MB_s decode_MB_s encode_MiB decode_MiB".split())
    for name, data, modes in inputs(args.tree):
        for mode in modes:
            if args.fast_only and mode != "fast":
                continue
            for workers in {"fast": (1, 0), "baseline": (1,), "best": (1, 4)}[mode]:
                compare(args, writer, name, data, mode, workers)


if __name__ == "__main__":
    main()
