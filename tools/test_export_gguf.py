#!/usr/bin/env python3
"""Test export_gguf.py: write the tiny model as an lfm2moe GGUF (llama.cpp tensor names), export it,
and check the NumPy reference on the exported pk3 gives the same tokens as build/tiny.pk3."""
import json
import subprocess
import sys
from pathlib import Path

import gguf
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiny_model as tm  # noqa: E402
from moe_ref import Model, Pk3Weights  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"


def write_gguf(path, quant_embed):
    m = tm.hf_model()
    mats, vecs, experts = tm.our_names(m)
    c = tm.CFG
    w = gguf.GGUFWriter(str(path), "lfm2moe")
    w.add_block_count(c["layers"]); w.add_embedding_length(c["hidden"]); w.add_feed_forward_length(c["intermediate"])
    w.add_expert_feed_forward_length(c["moe_intermediate"]); w.add_expert_count(c["experts"])
    w.add_expert_used_count(c["top_k"]); w.add_leading_dense_block_count(c["dense_layers"])
    w.add_head_count(c["heads"]); w.add_head_count_kv([c["kv_heads"] if t != "conv" else 0 for t in tm.LAYER_TYPES])
    w.add_rope_freq_base(c["rope_theta"]); w.add_layer_norm_rms_eps(c["norm_eps"]); w.add_shortconv_l_cache(c["conv_l"])
    w.add_vocab_size(c["vocab"]); w.add_eos_token_id(c["eos"]); w.add_bos_token_id(c["bos"])
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)  # noqa: E731
    emb = f32(mats["embed"])
    if quant_embed:
        w.add_tensor("token_embd.weight", gguf.quants.quantize(emb, gguf.GGMLQuantizationType.Q8_0),
                     raw_shape=gguf.quant_shape_to_byte_shape(emb.shape, gguf.GGMLQuantizationType.Q8_0),
                     raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    else:
        w.add_tensor("token_embd.weight", emb)
    w.add_tensor("token_embd_norm.weight", f32(vecs["final_norm"]))
    for l, t in enumerate(tm.LAYER_TYPES):
        b, p = f"blk.{l}.", f"L{l}."
        w.add_tensor(b + "attn_norm.weight", f32(vecs[p + "operator_norm"]))
        w.add_tensor(b + "ffn_norm.weight", f32(vecs[p + "ffn_norm"]))
        if t == "conv":
            w.add_tensor(b + "shortconv.in_proj.weight", f32(mats[p + "conv_in"]))
            w.add_tensor(b + "shortconv.out_proj.weight", f32(mats[p + "conv_out"]))
            w.add_tensor(b + "shortconv.conv.weight", f32(vecs[p + "conv_kernel"]))
        else:
            for ours, theirs in [("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("o", "attn_output")]:
                w.add_tensor(b + theirs + ".weight", f32(mats[p + ours]))
            w.add_tensor(b + "attn_q_norm.weight", f32(vecs[p + "q_norm"]))
            w.add_tensor(b + "attn_k_norm.weight", f32(vecs[p + "k_norm"]))
        if l < c["dense_layers"]:
            for ours, theirs in [("w1", "ffn_gate"), ("w3", "ffn_up"), ("w2", "ffn_down")]:
                w.add_tensor(b + theirs + ".weight", f32(mats[p + ours]))
        else:
            w.add_tensor(b + "ffn_gate_inp.weight", f32(mats[p + "router"]))
            w.add_tensor(b + "exp_probs_b.bias", f32(vecs[p + "expert_bias"]))
            for i, theirs in enumerate(["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"]):
                w.add_tensor(b + theirs + ".weight", f32(np.stack([experts[(l, e)][i] for e in range(c["experts"])])))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def main():
    exp = json.loads((BUILD / "tiny_expected.json").read_text())
    for quant in (False, True):
        g = BUILD / f"tiny{'_q8' if quant else ''}.gguf"
        out = BUILD / f"tiny_gguf{'_q8' if quant else ''}.pk3"
        write_gguf(g, quant)
        subprocess.run([sys.executable, str(ROOT / "tools/export_gguf.py"), str(g), "--out", str(out),
                        "--rope-positions", str(tm.CFG["rope_positions"])], check=True, stdout=subprocess.DEVNULL)
        shard = str(out).replace(".pk3", "-00.pk3")
        ids, _ = Model(Pk3Weights(shard)).generate(exp["prompt"], len(exp["ids"]))
        same = ids == exp["ids"]
        print(f"{'Q8_0 embed' if quant else 'F32       '}: {ids}  {'== tiny.pk3' if same else '(differs: expected for Q8_0)'}")
        if not quant:
            assert same, "F32 GGUF export must match the tiny.pk3 reference exactly"


if __name__ == "__main__":
    main()
