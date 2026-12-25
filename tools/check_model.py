#!/usr/bin/env python3
"""Run the NumPy reference on exported pk3 shards, before trying them in Doom.

  python3 tools/check_model.py "build/lfm25-*.pk3" --ids "$(python3 tools/tok.py 'What is Doom?')" -n 8
Prints the generated ids (decode them with tools/tok.py --decode) and the expert hit rate for a few cache sizes.
If the decoded text reads like English, the export is right.
"""
import argparse
import sys
import time

import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lru_sim import lru  # noqa: E402
from moe_ref import Model, Pk3Weights  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shards")
    ap.add_argument("--ids", required=True)
    ap.add_argument("-n", type=int, default=8)
    a = ap.parse_args()
    m = Model(Pk3Weights(a.shards, dtype=np.float32, low_ram=True))  # matvec from uint8 lumps: ~1.5 GB RAM
    prompt = [int(x) for x in a.ids.split()]
    t = time.time()
    ids, _ = m.generate(prompt, a.n)
    print("ids:", " ".join(map(str, ids)))
    print(f"{(time.time() - t) / (len(prompt) + len(ids)):.1f} s per token in NumPy")
    routes = m.trace[: len(prompt) + len(ids) - 1]
    for slots in (64, 128, 192, 256, 292):
        h, mi = lru(routes, slots)
        print(f"LRU {slots:3d} slots ({slots * 10.5 / 1024:.1f} GB): hit rate {h / (h + mi):.2f}")


if __name__ == "__main__":
    main()
