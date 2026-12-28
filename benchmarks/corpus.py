"""Verified file-to-file benchmarks on pinned public inputs, macOS and Linux."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import platform
from statistics import median, median_low
import subprocess
import sys
import tempfile
import zipfile

from speed import measure


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads(Path(__file__).with_suffix(".json").read_text())
SILESIA = "dickens mozilla mr nci ooffice osdb reymont samba sao webster xml x-ray".split()
SAMPLES = ["events", "logs", "source", *SILESIA, "enwik8"]
HEADER = ("sample sha256 bytes codec encode_threads decode_threads runs compressed "
          "encode_MB_s decode_MB_s encode_MiB decode_MiB").split()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verified(cache, name, fetch):
    item = MANIFEST[name]
    path = cache / name
    if not path.exists() and fetch:
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            download = Path(tmp) / "download"
            for url in [item["url"], *item.get("mirrors", [])]:
                result = subprocess.run(["curl", "-fsSL", "--proto", "=https", "--retry", "2",
                                         "--max-time", "180", "-o", download, url])
                if result.returncode == 0 and digest(download) == item["sha256"]:
                    download.replace(path)
                    break
                print(f"Failed to fetch a verified {name} from {url}", file=sys.stderr)
            else:
                raise ValueError(f"no verified download for {name}")
    if not path.is_file() or digest(path) != item["sha256"]:
        raise ValueError(f"missing or incorrect {path}, see benchmarks/CORPUS.md")
    return path


def inputs(cache, names, fetch):
    if "events" in names:
        with gzip.open(verified(cache, "events.gz", fetch)) as f:
            yield "events", f.read()
    if "logs" in names:
        logs = sorted(name for name in MANIFEST if name.endswith(".log"))
        yield "logs", b"\n".join(verified(cache, n, fetch).read_bytes() for n in logs)
    if "source" in names:
        paths = ROOT.glob("crates/*/src/**/*.rs")
        yield "source", b"".join(p.read_bytes() for p in sorted(paths))
    if set(names).intersection(SILESIA):
        with zipfile.ZipFile(verified(cache, "silesia.zip", fetch)) as z:
            for name in SILESIA:
                if name in names:
                    yield name, z.read(name)
    if "enwik8" in names:
        with zipfile.ZipFile(verified(cache, "enwik8.zip", fetch)) as z:
            yield "enwik8", z.read("enwik8")


def commands(binary, level, threads, src, archive, out):
    if level:
        flag = "--single-thread" if threads == 1 else f"-T{threads}"
        return ([binary, "-q", f"-{level}", flag, src, "-o", archive],
                [binary, "-q", "-d", archive, "-o", out])
    cmd = [binary, "--threads", str(threads)]
    return cmd + ["-c", src, archive], cmd + ["-d", archive, out]


def benchmark(args, writer, name, data):
    if not data:
        raise ValueError(f"empty sample: {name}")
    signature = hashlib.sha256(data).hexdigest()
    reference = {}
    trit = {"main": args.before, "candidate": args.after}
    codecs = [(label, binary, None) for label, binary in trit.items()]
    codecs.extend((f"zstd-{level}", args.zstd, level) for level in args.levels)
    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / "input"
        source.write_bytes(data)
        for threads in args.threads:
            rows = {label: [] for label, _, _ in codecs}
            for run in range(args.runs + 1):
                # Rotate which codec runs first. Discard one warmup per configuration.
                i = run % len(codecs)
                for label, binary, level in codecs[i:] + codecs[:i]:
                    with tempfile.TemporaryDirectory(dir=work) as tmp:
                        archive, out = Path(tmp) / "data", Path(tmp) / "out"
                        enc, dec = commands(binary, level, threads, source, archive, out)
                        et, em = measure(enc, warmup=run == 0)
                        dt, dm = measure(dec, warmup=run == 0)
                        if digest(out) != signature:
                            raise ValueError(f"{name} {label} failed round trip")
                        if not level:
                            fingerprint = digest(archive)
                            if label not in reference:
                                # Cross-read the first archive outside the timed section.
                                other = args.after if label == "main" else args.before
                                check = Path(tmp) / "check"
                                subprocess.run([other, "--threads", "1", "-d", archive, check],
                                               check=True)
                                if digest(check) != signature:
                                    raise ValueError(f"{name} {label} cross-read failed")
                                reference[label] = fingerprint
                            elif reference[label] != fingerprint:
                                raise ValueError(f"{name} {label} archive changed across runs or threads")
                        rows[label].append((archive.stat().st_size, et, dt, em, dm))
            for label, _, level in codecs:
                sizes, et, dt, em, dm = zip(*rows[label])
                rates = [round(len(data) / median(times[1:]) / 1e6, 2) for times in (et, dt)]
                writer.writerow([name, signature, len(data), label, threads,
                                 1 if level else threads, args.runs, median_low(sizes[1:]),
                                 *rates, round(max(em), 2), round(max(dm), 2)])
            sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, help="reference Trit executable")
    parser.add_argument("--after", required=True, help="candidate Trit executable")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true", help="download missing pinned files")
    parser.add_argument("--only", nargs="+", choices=SAMPLES, default=SAMPLES)
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 4, 0])
    parser.add_argument("--levels", nargs="*", type=int, choices=range(1, 20), default=[3])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--zstd", default="zstd")
    args = parser.parse_args()
    if args.runs < 1 or min(args.threads) < 0:
        parser.error("runs must be positive and thread counts nonnegative")
    if len(set(args.threads)) != len(args.threads) or len(set(args.levels)) != len(args.levels):
        parser.error("thread counts and levels must be unique")
    print(platform.system(), platform.release(), platform.machine(), file=sys.stderr)
    if args.levels:
        subprocess.run([args.zstd, "--version"], stdout=sys.stderr, check=True)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(HEADER)
    for name, data in inputs(args.cache, args.only, args.fetch):
        print(name, len(data), file=sys.stderr, flush=True)
        benchmark(args, writer, name, data)


if __name__ == "__main__":
    main()
