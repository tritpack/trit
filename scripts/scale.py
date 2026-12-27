"""Measure verified file round trips with process-level RSS on macOS and Linux."""
import argparse
import csv
import filecmp
import itertools
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time


def measure(command):
    mac = platform.system() == "Darwin"
    timer = ["/usr/bin/time", "-l"] if mac else ["/usr/bin/time", "-f", "%M maximum resident"]
    start = time.perf_counter()
    result = subprocess.run(timer + command, stderr=subprocess.PIPE, text=True)
    elapsed = time.perf_counter() - start
    if result.returncode:
        raise RuntimeError(result.stderr)
    rss = re.search(r"(\d+)\s+maximum resident", result.stderr)
    if not rss:
        raise RuntimeError("could not parse peak RSS from " + result.stderr)
    return elapsed, int(rss[1]) / (1048576 if mac else 1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--binary", nargs=2, action="append", metavar=("LABEL", "PATH"), required=True)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--modes", nargs="+", choices=["fast", "best", "baseline", "auto"], default=["fast"])
    args = parser.parse_args()
    if args.runs < 1 or min(args.threads) < 1:
        parser.error("runs and threads must be positive")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("file build mode threads runs original compressed encode_MB_s decode_MB_s encode_MiB decode_MiB".split())
    for path, mode, n in itertools.product(args.files, args.modes, args.threads):
        size = path.stat().st_size
        samples = [[] for _ in args.binary]
        flags = [] if mode == "fast" else ["--" + mode]
        for run in range(args.runs):
            order = list(enumerate(args.binary))
            for idx, (_, binary) in order[::(-1 if run % 2 else 1)]:
                with tempfile.TemporaryDirectory() as temp:
                    archive, decoded = Path(temp)/"archive", Path(temp)/"decoded"
                    cmd = [binary, "--threads", str(n)]
                    enc, em = measure(cmd + flags + ["-c", path, archive])
                    dec, dm = measure(cmd + ["-d", archive, decoded])
                    if not filecmp.cmp(path, decoded, shallow=False):
                        raise RuntimeError(f"round trip failed for {path}")
                    samples[idx].append((archive.stat().st_size, enc, dec, em, dm))
        for (label, _), rows in zip(args.binary, samples):
            sizes, enc, dec, em, dm = zip(*rows)
            if len(set(sizes)) != 1:
                raise RuntimeError("inconsistent compressed lengths")
            rates = [size / statistics.median(times) / 1e6 for times in (enc, dec)]
            writer.writerow([path.name, label, mode, n, args.runs, size, sizes[0],
                             *(round(x, 2) for x in (*rates, max(em), max(dm)))])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
