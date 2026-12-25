#!/usr/bin/env python3
"""Build the Phase 0 benchmark pk3 files.

phase0.pk3 : the mod + test lumps of 1, 4, 11 (one LFM2-MoE expert, int8) and 16 MB.
big.pk3    : (optional, --big) a >4 GB zip64 pk3 whose last lump sits past the 4 GB mark,
             to check that GZDoom can read lumps beyond 4 GB.

Usage: python3 make_phase0.py [--big] [--out DIR]
"""
import argparse
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EXPERT_BYTES = 3 * 2048 * 1792  # w1, w3, w2 of one LFM2-MoE expert at 1 byte per weight


def pattern(n, seed):
    return np.random.default_rng(seed).integers(0, 256, n, dtype=np.uint8).tobytes()


def sum1mb(data):
    return int(np.frombuffer(data[: 1 << 20], dtype=np.uint8).astype(np.int64).sum() % 1000000007)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", action="store_true", help="also write the >4 GB big.pk3")
    ap.add_argument("--out", default=str(ROOT / "build"))
    ap.add_argument("--big-mb", type=int, default=4300, help="filler size before the test lump")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lumps = {
        "data/b1.bin": pattern(1 << 20, 1),
        "data/b4.bin": pattern(4 << 20, 2),
        "data/expert.bin": pattern(EXPERT_BYTES, 3),
        "data/b16.bin": pattern(16 << 20, 4),
    }
    with zipfile.ZipFile(out / "phase0.pk3", "w", allowZip64=True) as z:
        for p in sorted((ROOT / "src").iterdir()):
            z.write(p, p.name, compress_type=zipfile.ZIP_DEFLATED)
        for name, data in lumps.items():
            z.writestr(name, data, compress_type=zipfile.ZIP_STORED)
    for name, data in lumps.items():
        print(f"expected {name} bytes={len(data)} sum1mb={sum1mb(data)}")

    if args.big:
        filler = args.big_mb * (1 << 20)  # zeros first, so the test lump sits near the end
        tail = pattern(1 << 20, 5)
        chunk = bytes(64 << 20)
        with zipfile.ZipFile(out / f"big{args.big_mb}.pk3", "w", allowZip64=True) as z:
            with z.open(zipfile.ZipInfo("filler/zeros.bin"), "w", force_zip64=filler >= (1 << 32) - (64 << 20)) as f:
                left = filler
                while left:
                    n = min(left, len(chunk))
                    f.write(chunk[:n])
                    left -= n
            z.writestr("data/after4g.bin", tail, compress_type=zipfile.ZIP_STORED)
            off = z.getinfo("data/after4g.bin").header_offset
        print(f"expected data/after4g.bin bytes={len(tail)} sum1mb={sum1mb(tail)} header_offset={off}")


if __name__ == "__main__":
    main()
