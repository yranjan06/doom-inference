#!/usr/bin/env python3
"""Export an LFM2-MoE GGUF (e.g. your LFM2.5-8B-A1B quant) into Doom MoE pk3 shards.

Every tensor is dequantized (Q4_K, Q3_K, Q6_K, Q8_0, F16, F32, ...) with the gguf library,
then stored as per-row int8 lumps (see moefmt.py). One expert at a time, so peak RAM stays low.

  pip install numpy gguf
  python3 tools/export_gguf.py ~/path/model.gguf --out build/lfm25.pk3      # writes lfm25-00.pk3, -01, ...
  python3 tools/export_gguf.py model.gguf --list                            # just print tensors and metadata
"""
import argparse
import resource
import sys
import time
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from moefmt import ROPE_POSITIONS, Writer, quantize_rows  # noqa: E402


def field(r, key, default=None):
    f = r.fields.get(key)
    if f is None:
        return default
    v = f.contents()
    return v


def squeeze_to(a, ndim):
    """Drop leading size-1 axes. Newer gguf versions give a 2D tensor as (1, 1, rows, cols)."""
    while a.ndim > ndim and a.shape[0] == 1:
        a = a[0]
    return a


def as_float(t, data=None, ndim=2):
    """Dequantize a reader tensor (or a slice of its raw data) to float32, numpy order (rows, cols)."""
    raw = squeeze_to(t.data, ndim) if data is None else data
    return squeeze_to(np.asarray(dequantize(raw, t.tensor_type), dtype=np.float32), ndim)


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


def matrix_chunked(w, name, t, chunk=2048):
    """Dequantize and int8-quantize a 2D tensor a few thousand rows at a time.
    A Q6_K 128000 x 2048 embedding dequantized in one go needs several GB, which an 8 GB laptop may not have."""
    data = squeeze_to(t.data, 2)
    rows = data.shape[0]
    qs, ss = [], []
    t0 = time.time()
    for a in range(0, rows, chunk):
        q, s = quantize_rows(as_float(t, data[a : a + chunk]))
        qs.append(q)
        ss.append(s)
        if rows > 50000 and (a // chunk) % 8 == 0:
            print(f"  {name}: rows {a + len(q)}/{rows}, {time.time() - t0:.0f}s, peak RSS {rss_mb()} MB", flush=True)
    q, s = np.concatenate(qs), np.concatenate(ss)
    w.raw(f"w/{name}.u8", q.tobytes())
    w.raw(f"w/{name}.scale", s.astype("<f8").tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--out", default="build/model.pk3")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--rope-positions", type=int, default=ROPE_POSITIONS)
    args = ap.parse_args()

    r = GGUFReader(args.gguf)
    arch = field(r, "general.architecture")
    if args.list:
        for k in r.fields:
            if not k.startswith("tokenizer.ggml.") or k.endswith("_id") or k.endswith(".model"):
                v = field(r, k)
                print(k, "=", v if not isinstance(v, list) or len(v) < 40 else f"[{len(v)} items]")
        for t in r.tensors:
            print(t.name, t.tensor_type.name, list(t.shape))
        return
    if arch != "lfm2moe":
        sys.exit(f"expected an lfm2moe GGUF, got {arch}")

    A = arch + "."
    kv_heads = field(r, A + "attention.head_count_kv")
    n_layers = int(field(r, A + "block_count"))
    if not isinstance(kv_heads, list):
        sys.exit("expected a per-layer attention.head_count_kv list (0 = conv layer)")
    layer_types = ["conv" if k == 0 else "full_attention" for k in kv_heads]
    tensors = {t.name: t for t in r.tensors}
    D = int(field(r, A + "embedding_length"))
    H = int(field(r, A + "attention.head_count"))
    vocab = tensors["token_embd.weight"].shape[1] if "token_embd.weight" in tensors else int(field(r, A + "vocab_size"))
    cfg = dict(
        hidden=D, layers=n_layers, heads=H, kv_heads=max(kv_heads), head_dim=D // H,
        intermediate=int(field(r, A + "feed_forward_length") if not isinstance(field(r, A + "feed_forward_length"), list)
                         else max(field(r, A + "feed_forward_length"))),
        moe_intermediate=int(field(r, A + "expert_feed_forward_length")),
        experts=int(field(r, A + "expert_count")), top_k=int(field(r, A + "expert_used_count")),
        dense_layers=int(field(r, A + "leading_dense_block_count")), vocab=int(vocab),
        conv_l=int(field(r, A + "shortconv.l_cache", 3)),
        eos=int(field(r, "tokenizer.ggml.eos_token_id", 0)), bos=int(field(r, "tokenizer.ggml.bos_token_id", 1)),
        norm_topk=1 if field(r, A + "expert_weights_norm", True) else 0, rope_positions=args.rope_positions,
        rope_theta=float(field(r, A + "rope.freq_base", 10000.0)),
        norm_eps=float(field(r, A + "attention.layer_norm_rms_epsilon", 1e-5)),
        routed_scaling_factor=float(field(r, A + "expert_weights_scale", 1.0)),
    )
    print("config:", cfg, flush=True)
    print("layers:", "".join("A" if t != "conv" else "c" for t in layer_types))

    def T(name):
        if name not in tensors:
            sys.exit(f"missing tensor {name} (run with --list and send the output)")
        return tensors[name]

    w = Writer(Path(args.out), shard=True)
    w.config(cfg, layer_types)
    matrix_chunked(w, "embed", T("token_embd.weight"))
    w.vector("final_norm", as_float(T("token_embd_norm.weight")))
    for l, t in enumerate(layer_types):
        b, p = f"blk.{l}.", f"L{l}."
        w.vector(p + "operator_norm", as_float(T(b + "attn_norm.weight")))
        w.vector(p + "ffn_norm", as_float(T(b + "ffn_norm.weight")))
        if t == "conv":
            matrix_chunked(w, p + "conv_in", T(b + "shortconv.in_proj.weight"))
            matrix_chunked(w, p + "conv_out", T(b + "shortconv.out_proj.weight"))
            k = as_float(T(b + "shortconv.conv.weight"))
            if k.shape == (cfg["conv_l"], D):
                k = k.T
            w.vector(p + "conv_kernel", k.reshape(D, cfg["conv_l"]))
        else:
            for ours, theirs in [("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("o", "attn_output")]:
                matrix_chunked(w, p + ours, T(b + theirs + ".weight"))
            w.vector(p + "q_norm", as_float(T(b + "attn_q_norm.weight")))
            w.vector(p + "k_norm", as_float(T(b + "attn_k_norm.weight")))
        if l < cfg["dense_layers"]:
            for ours, theirs in [("w1", "ffn_gate"), ("w3", "ffn_up"), ("w2", "ffn_down")]:
                matrix_chunked(w, p + ours, T(b + theirs + ".weight"))
        else:
            matrix_chunked(w, p + "router", T(b + "ffn_gate_inp.weight"))
            bias = tensors.get(b + "exp_probs_b.bias")
            w.vector(p + "expert_bias", as_float(bias) if bias is not None else np.zeros(cfg["experts"]))
            g, u, d = T(b + "ffn_gate_exps.weight"), T(b + "ffn_up_exps.weight"), T(b + "ffn_down_exps.weight")
            g3, u3, d3 = (squeeze_to(x.data, 3) for x in (g, u, d))
            assert g3.shape[0] == cfg["experts"], f"unexpected expert tensor shape {g.data.shape}"
            for e in range(cfg["experts"]):
                w.expert(l, e, as_float(g, g3[e]), as_float(u, u3[e]), as_float(d, d3[e]))
        print(f"layer {l} ({t}) done, shard {w.n}, peak RSS {rss_mb()} MB", flush=True)
    w.close()
    for f in w.files:
        print(f, Path(f).stat().st_size)
    # marker: written last, so a killed export is never mistaken for a finished one
    Path(args.out + ".done").write_text("\n".join(w.files) + "\n")


if __name__ == "__main__":
    main()
