#!/usr/bin/env python3
"""A tiny random-weight LFM2-MoE with the real model's architecture, for testing the engine.

The real LFM2.5-8B-A1B cannot be downloaded on the build server, so every part of the
Doom engine is first checked on this tiny model:
  1. Hugging Face float model vs our NumPy float reference  -> do we understand the architecture?
  2. NumPy reference on the int8 pk3 lumps                  -> expected tokens/logits for ZScript

Writes build/tiny.pk3 (weights only; the mod's code goes in a separate pk3) and build/tiny_expected.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import Lfm2MoeConfig, Lfm2MoeForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from moefmt import Writer, rope_table  # noqa: E402
from moe_ref import DictWeights, Model, Pk3Weights  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"

LAYER_TYPES = ["conv", "conv", "full_attention", "conv", "full_attention", "conv"]
CFG = dict(
    hidden=64, layers=len(LAYER_TYPES), heads=4, kv_heads=2, head_dim=16, intermediate=96,
    moe_intermediate=48, experts=8, top_k=2, dense_layers=2, vocab=256, conv_l=3, eos=0, bos=1,
    norm_topk=1, rope_positions=512, rope_theta=5000000.0, norm_eps=1e-5, routed_scaling_factor=1.0,
)
PROMPT = [1] + list(b"What is Doom?")
NEW_TOKENS = 12


def hf_model():
    torch.manual_seed(7)
    hc = Lfm2MoeConfig(
        vocab_size=CFG["vocab"], hidden_size=CFG["hidden"], intermediate_size=CFG["intermediate"],
        moe_intermediate_size=CFG["moe_intermediate"], num_hidden_layers=CFG["layers"],
        num_attention_heads=CFG["heads"], num_key_value_heads=CFG["kv_heads"], num_experts=CFG["experts"],
        num_experts_per_tok=CFG["top_k"], num_dense_layers=CFG["dense_layers"], layer_types=LAYER_TYPES,
        norm_eps=CFG["norm_eps"], conv_L_cache=CFG["conv_l"], tie_word_embeddings=True,
        rope_parameters={"rope_type": "default", "rope_theta": CFG["rope_theta"]},
        eos_token_id=CFG["eos"], bos_token_id=CFG["bos"], pad_token_id=2,
    )
    hc._experts_implementation = "eager"
    m = Lfm2MoeForCausalLM(hc).double().eval()
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("norm.weight") or "layernorm" in name:
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g, dtype=p.dtype))
            else:
                p.copy_(0.15 * torch.randn(p.shape, generator=g, dtype=p.dtype))
        for name, b in m.named_buffers():
            if name.endswith("expert_bias"):
                b.copy_(0.05 * torch.randn(b.shape, generator=g, dtype=b.dtype))
    return m


def our_names(m):
    """Map HF tensors to our names. Returns (mats, vecs, experts) as float64 numpy."""
    sd = {k: v.detach().double().numpy() for k, v in m.state_dict().items()}
    mats, vecs, experts = {"embed": sd["model.embed_tokens.weight"]}, {"final_norm": sd["model.embedding_norm.weight"]}, {}
    I = CFG["moe_intermediate"]
    for l, t in enumerate(LAYER_TYPES):
        p = f"model.layers.{l}."
        vecs[f"L{l}.operator_norm"] = sd[p + "operator_norm.weight"]
        vecs[f"L{l}.ffn_norm"] = sd[p + "ffn_norm.weight"]
        if t == "conv":
            mats[f"L{l}.conv_in"] = sd[p + "conv.in_proj.weight"]
            mats[f"L{l}.conv_out"] = sd[p + "conv.out_proj.weight"]
            vecs[f"L{l}.conv_kernel"] = sd[p + "conv.conv.weight"].reshape(CFG["hidden"], CFG["conv_l"])
        else:
            for a, b in [("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"), ("o", "out_proj")]:
                mats[f"L{l}.{a}"] = sd[p + f"self_attn.{b}.weight"]
            vecs[f"L{l}.q_norm"] = sd[p + "self_attn.q_layernorm.weight"]
            vecs[f"L{l}.k_norm"] = sd[p + "self_attn.k_layernorm.weight"]
        if l < CFG["dense_layers"]:
            for a in ("w1", "w2", "w3"):
                mats[f"L{l}.{a}"] = sd[p + f"feed_forward.{a}.weight"]
        else:
            mats[f"L{l}.router"] = sd[p + "feed_forward.gate.weight"]
            vecs[f"L{l}.expert_bias"] = sd[p + "feed_forward.expert_bias"]
            gu, dn = sd[p + "feed_forward.experts.gate_up_proj"], sd[p + "feed_forward.experts.down_proj"]
            for e in range(CFG["experts"]):
                experts[(l, e)] = (gu[e, :I], gu[e, I:], dn[e])
    return mats, vecs, experts


def main():
    BUILD.mkdir(exist_ok=True)
    m = hf_model()
    mats, vecs, experts = our_names(m)

    # 1. architecture check: HF float vs our float reference
    with torch.no_grad():
        hf_out = m.generate(torch.tensor([PROMPT]), max_new_tokens=NEW_TOKENS, do_sample=False, use_cache=True)
        hf_ids = hf_out[0, len(PROMPT):].tolist()
        hf_logits = m(torch.tensor([PROMPT])).logits[0, -1].numpy()
    ref = Model(DictWeights(CFG, ["attn" if t != "conv" else "conv" for t in LAYER_TYPES], mats, vecs, experts,
                            rope_table(CFG["head_dim"], CFG["rope_theta"], CFG["rope_positions"])))
    f_ids, f_logits = ref.generate(PROMPT, NEW_TOKENS)
    err = float(np.abs(f_logits[0] - hf_logits).max())
    print(f"HF ids      {hf_ids}")
    print(f"float ref   {f_ids}  max|logit diff| on prompt = {err:.2e}")
    assert hf_ids == f_ids, "float reference disagrees with Hugging Face"
    assert err < 1e-4, "logits too far from Hugging Face"

    # 2. int8 pk3 + reference on exactly those lumps
    w = Writer(BUILD / "tiny.pk3")
    w.config(CFG, LAYER_TYPES)
    for k, v in mats.items():
        w.matrix(k, v)
    for k, v in vecs.items():
        w.vector(k, v)
    for (l, e), (w1, w3, w2) in experts.items():
        w.expert(l, e, w1, w3, w2)
    w.close()

    q = Model(Pk3Weights(BUILD / "tiny.pk3"))
    q_ids, q_logits = q.generate(PROMPT, NEW_TOKENS)
    print(f"int8 ref    {q_ids}")
    exp = {
        "prompt": PROMPT, "ids": q_ids,
        "prompt_logits_top5": [[int(i), float(q_logits[0][i])] for i in np.argsort(-q_logits[0])[:5]],
        "step_max_logit": [float(l.max()) for l in q_logits],
        "routes": q.trace, "hf_ids": hf_ids,
    }
    (BUILD / "tiny_expected.json").write_text(json.dumps(exp, indent=1))
    print("wrote", BUILD / "tiny.pk3", BUILD / "tiny_expected.json")


if __name__ == "__main__":
    main()
