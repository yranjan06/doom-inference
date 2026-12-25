#!/usr/bin/env python3
"""Random weights at the real LFM2.5-8B-A1B size, to measure speed, load time and RAM in Doom.

The output is meaningless text: this only times the engine with real-size matrices and experts.
Writes build/synth-NN.pk3 shards (each under 2 GB), ~8.5 GB in total.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from moefmt import Writer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LAYER_TYPES = ["conv", "conv", "full_attention", "conv", "conv", "conv", "full_attention", "conv", "conv", "conv",
               "full_attention", "conv", "conv", "conv", "full_attention", "conv", "conv", "conv", "full_attention",
               "conv", "conv", "full_attention", "conv", "conv"]
CFG = dict(hidden=2048, layers=24, heads=32, kv_heads=8, head_dim=64, intermediate=7168, moe_intermediate=1792,
           experts=32, top_k=4, dense_layers=2, vocab=128000, conv_l=3, eos=124900, bos=124894, norm_topk=1,
           rope_positions=4096, rope_theta=5000000.0, norm_eps=1e-5, routed_scaling_factor=1.0)

rng = np.random.default_rng(0)


def mat(w, name, rows, cols):
    q = rng.integers(0, 256, rows * cols, dtype=np.uint8).tobytes()
    s = np.full(rows, 0.5 / (127.0 * np.sqrt(cols)), dtype="<f8").tobytes()
    w.raw(f"w/{name}.u8", q)
    w.raw(f"w/{name}.scale", s)


def main():
    D, I, EI, E = CFG["hidden"], CFG["intermediate"], CFG["moe_intermediate"], CFG["experts"]
    H, KV, HD = CFG["heads"], CFG["kv_heads"], CFG["head_dim"]
    w = Writer(ROOT / "build" / "synth.pk3", shard=True)
    w.config(CFG, LAYER_TYPES)
    mat(w, "embed", CFG["vocab"], D)
    w.vector("final_norm", np.ones(D))
    for l, t in enumerate(LAYER_TYPES):
        p = f"L{l}."
        w.vector(p + "operator_norm", np.ones(D))
        w.vector(p + "ffn_norm", np.ones(D))
        if t == "conv":
            mat(w, p + "conv_in", 3 * D, D)
            mat(w, p + "conv_out", D, D)
            w.vector(p + "conv_kernel", rng.normal(0, 0.3, D * CFG["conv_l"]))
        else:
            mat(w, p + "q", H * HD, D); mat(w, p + "k", KV * HD, D)
            mat(w, p + "v", KV * HD, D); mat(w, p + "o", D, H * HD)
            w.vector(p + "q_norm", np.ones(HD)); w.vector(p + "k_norm", np.ones(HD))
        if l < CFG["dense_layers"]:
            mat(w, p + "w1", I, D); mat(w, p + "w3", I, D); mat(w, p + "w2", D, I)
        else:
            mat(w, p + "router", E, D)
            w.vector(p + "expert_bias", np.zeros(E))
    for l in range(CFG["dense_layers"], CFG["layers"]):
        for e in range(E):
            n = 3 * EI * D
            w.raw(f"x/L{l}E{e}.u8", rng.integers(0, 256, n, dtype=np.uint8).tobytes())
            w.raw(f"x/L{l}E{e}.scale", np.full(2 * EI + D, 0.5 / (127.0 * 45.0), dtype="<f8").tobytes())
        print("layer", l, "experts written, shard", w.n, flush=True)
    w.close()
    for f in w.files:
        print(f, Path(f).stat().st_size)


if __name__ == "__main__":
    main()
