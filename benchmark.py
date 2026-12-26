"""Reproduce offline benchmarks with generated data only."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import statistics
import tempfile
import time
import unittest

from blackflow.vision_pipeline import decode_png, encode_png_rgb
from tests._replay_tier import run_tiered_manifest_double_replay
from tests import test_board_annotator


def replay_case(root, count=32):
    width, height = 800, 450
    rng = random.Random(42)
    rows = []
    for i in range(count):
        data = encode_png_rgb(width, height, rng.randbytes(width * height * 3))
        path = root / f"{i}.png"
        path.write_bytes(data)
        rows.append(dict(frame_seq=i, timestamp_ms=i * 100, image_path=path.name,
                         sha256=hashlib.sha256(data).hexdigest()))
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(dict(instance_id="sample", width=width,
                                        height=height, frames=rows)), encoding="utf-8")

    def run():
        result = run_tiered_manifest_double_replay(
            manifest, frames_root=root, tier="full", expected_frame_count=count,
            expected_resolution=(width, height),
        )
        if result.pass1_digest != result.pass2_digest or result.replayed_frames != count:
            raise AssertionError("Replay mismatch")
        return result.pass1_digest

    return run


def board_case():
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_board_annotator)
    result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
    if not result.wasSuccessful() or result.testsRun != 5:
        raise AssertionError("Board tests failed")
    return result.testsRun, len(result.skipped)


def benchmark(case):
    with tempfile.TemporaryDirectory() as temp:
        if case == "frame":
            run = replay_case(Path(temp))
        elif case == "rgb":
            pixels = bytes(range(256)) * 16875
            png = encode_png_rgb(1600, 900, pixels)

            def run():
                return decode_png(png).rgba
        else:
            run = board_case
        reference = run()
        if case == "rgb":
            if (reference[3::4] != b"\xff" * 1440000 or
                    any(reference[i::4] != pixels[i::3] for i in range(3))):
                raise AssertionError("Unexpected channels")
        samples = []
        for _ in range(7):
            start = time.perf_counter()
            value = run()
            samples.append((time.perf_counter() - start) * 1000)
            if value != reference:
                raise AssertionError("Inconsistent output")
        if case == "rgb":
            reference = hashlib.sha256(reference).hexdigest()
        print(json.dumps(dict(case=case, median_ms=statistics.median(samples),
                              samples_ms=samples, output=reference)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=("frame", "rgb", "fixture"))
    benchmark(parser.parse_args().case)
