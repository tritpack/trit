import argparse
import csv
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import corpus
import speed


class CorpusTests(unittest.TestCase):
    def test_linux_rss_comes_from_the_codec_warmup(self):
        def fake_time(command, check):
            self.assertTrue(check)
            self.assertEqual(command[:4], ["/usr/bin/time", "-f", "%M", "-o"])
            self.assertEqual(command[5:], ["--", "trit", "--version"])
            Path(command[4]).write_text("2560\n")

        with patch.object(speed.sys, "platform", "linux"), \
                patch.object(speed.subprocess, "run", fake_time):
            self.assertEqual(speed.measure(["trit", "--version"], warmup=True), (0, 2.5))

    def test_bad_cache_is_rejected(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            (path / "events.gz").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "incorrect"):
                list(corpus.inputs(path, ["events"], False))

    def test_only_verified_downloads_are_cached(self):
        item = {"url": "primary", "mirrors": ["backup"],
                "sha256": hashlib.sha256(b"correct").hexdigest()}
        for data, status in [(b"correct", 0), (b"incorrect", 0), (b"correct", 1)]:
            def fetch(cmd):
                Path(cmd[-2]).write_bytes(b"bad" if cmd[-1] == "primary" else data)
                return argparse.Namespace(returncode=0 if cmd[-1] == "primary" else status)

            with tempfile.TemporaryDirectory() as work, \
                    patch.dict(corpus.MANIFEST, {"sample": item}), \
                    patch.object(corpus.subprocess, "run", fetch), \
                    patch.object(corpus.sys, "stderr", io.StringIO()):
                path = Path(work)
                if status or data != b"correct":
                    with self.assertRaisesRegex(ValueError, "no verified download"):
                        corpus.verified(path, "sample", True)
                    self.assertFalse((path / "sample").exists())
                else:
                    self.assertEqual(corpus.verified(path, "sample", True).read_bytes(), data)

    def test_zstd_threads_apply_only_to_compression(self):
        for threads, option in [(0, "-T0"), (1, "--single-thread"), (4, "-T4")]:
            enc, dec = corpus.commands("zstd", 12, threads, "in", "z", "out")
            self.assertIn(option, enc)
            self.assertIn("-12", enc)
            self.assertNotIn(option, dec)

    def simulate(self, change=False, corrupt=False):
        args = argparse.Namespace(before="a", after="b", threads=[1, 4], runs=2, levels=[])
        output = io.StringIO()

        def run(cmd, **kwargs):
            src, dst = cmd[-2:]
            data = src.read_bytes()
            if "-c" in cmd:
                data = (cmd[2] if change else cmd[0]).encode() + data
            else:
                data = b"wrong" if corrupt else data[1:]
            dst.write_bytes(data)
            return (0, 3) if kwargs.get("warmup") else (0.000001, 0)

        with patch.object(corpus, "measure", run), patch.object(corpus.subprocess, "run", run):
            corpus.benchmark(args, csv.writer(output), "test", b"sample")
        return list(csv.reader(io.StringIO(output.getvalue())))

    def test_different_builds_may_emit_different_archives(self):
        rows = self.simulate()
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0][3:8], ["main", "1", "1", "2", "7"])
        self.assertEqual(rows[0][8:], ["6.0", "6.0", "3", "3"])

    def test_archive_must_be_identical_across_thread_counts(self):
        with self.assertRaisesRegex(ValueError, "archive changed"):
            self.simulate(change=True)

    def test_invalid_output_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "round trip"):
            self.simulate(corrupt=True)
