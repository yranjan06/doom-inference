"""NumPy float64 reference for LFM2-MoE, token by token, with conv state and KV cache.

It reads weights through a provider, so the same code checks two things:
  Pk3Weights  : the int8 lumps inside a pk3, exactly what the ZScript engine reads
  DictWeights : float weights from a Hugging Face state dict (architecture check)
It also counts expert hits and misses for a given cache, so we can see routing traces.
"""
import struct
import zipfile

import numpy as np

from moefmt import CONFIG_INTS, dequantize_rows


class _Shards:
    """Read lumps by name across one pk3 or a set of shards (model-00.pk3, model-01.pk3, ...)."""

    def __init__(self, paths):
        self.where = {}
        for p in paths:
            z = zipfile.ZipFile(p)
            for n in z.namelist():
                self.where[n] = z

    def read(self, name):
        return self.where[name].read(name)


class Pk3Weights:
    def __init__(self, path, dtype=np.float64, low_ram=False):
        self.dtype = dtype
        self.low_ram = low_ram
        import glob
        paths = [path] if not isinstance(path, (list, tuple)) else list(path)
        if len(paths) == 1 and "*" in str(paths[0]):
            paths = sorted(glob.glob(str(paths[0])))
        self.z = _Shards(paths)
        ints = np.frombuffer(self.z.read("moe/config.i32"), dtype="<i4")
        n = len(CONFIG_INTS)
        self.cfg = dict(zip(CONFIG_INTS, (int(v) for v in ints[:n])))
        self.layer_types = ["attn" if t else "conv" for t in ints[n:]]
        theta, eps, rsf = struct.unpack("<3d", self.z.read("moe/config.f64"))
        self.cfg.update(rope_theta=theta, norm_eps=eps, routed_scaling_factor=rsf)
        self.rope = np.frombuffer(self.z.read("moe/rope.f64"), dtype="<f8").reshape(-1, self.cfg["head_dim"] // 2, 2)
        self._m = {}

    def _rows(self, stem, rows):
        q = np.frombuffer(self.z.read(stem + ".u8"), dtype=np.uint8).reshape(rows, -1)
        s = np.frombuffer(self.z.read(stem + ".scale"), dtype="<f8")
        return dequantize_rows(q, s, self.dtype)

    def mat(self, name, rows):
        if name not in self._m:
            self._m[name] = self._rows("w/" + name, rows)
        return self._m[name]

    def _q(self, name, rows):
        if name not in self._m:
            q = np.frombuffer(self.z.read(f"w/{name}.u8"), dtype=np.uint8).reshape(rows, -1)
            s = np.frombuffer(self.z.read(f"w/{name}.scale"), dtype="<f8")
            self._m[name] = (q, s)
        return self._m[name]

    def mv(self, name, rows, x, chunk=8192):
        """y = W x, computed from the uint8 rows in chunks: RAM stays near the size of the lumps."""
        if not self.low_ram:
            return self.mat(name, rows) @ x
        q, s = self._q(name, rows)
        bias = 128.0 * x.sum()
        y = np.empty(rows)
        for a in range(0, rows, chunk):
            y[a : a + chunk] = (q[a : a + chunk].astype(np.float32) @ x.astype(np.float32) - bias) * s[a : a + chunk]
        return y

    def row(self, name, rows, i):
        if not self.low_ram:
            return self.mat(name, rows)[i].copy()
        q, s = self._q(name, rows)
        return (q[i].astype(np.float64) - 128.0) * s[i]

    def vec(self, name):
        return np.frombuffer(self.z.read(f"v/{name}.f64"), dtype="<f8")

    def expert(self, layer, e):
        c = self.cfg
        D, I = c["hidden"], c["moe_intermediate"]
        q = np.frombuffer(self.z.read(f"x/L{layer}E{e}.u8"), dtype=np.uint8)
        s = np.frombuffer(self.z.read(f"x/L{layer}E{e}.scale"), dtype="<f8")
        w1 = dequantize_rows(q[: I * D].reshape(I, D), s[:I], self.dtype)
        w3 = dequantize_rows(q[I * D : 2 * I * D].reshape(I, D), s[I : 2 * I], self.dtype)
        w2 = dequantize_rows(q[2 * I * D :].reshape(D, I), s[2 * I :], self.dtype)
        return w1, w3, w2


class DictWeights:
    """Float weights keyed by our names (see export_hf_state)."""

    def __init__(self, cfg, layer_types, mats, vecs, experts, rope):
        self.cfg, self.layer_types = cfg, layer_types
        self.mats, self.vecs, self.experts, self.rope = mats, vecs, experts, rope

    def mat(self, name, rows):
        return self.mats[name]

    def mv(self, name, rows, x):
        return self.mats[name] @ x

    def row(self, name, rows, i):
        return self.mats[name][i].copy()

    def vec(self, name):
        return self.vecs[name]

    def expert(self, layer, e):
        return self.experts[(layer, e)]


def rmsnorm(x, w, eps):
    return w * (x / np.sqrt(np.mean(x * x) + eps))


def silu(x):
    return x / (1.0 + np.exp(-x))


class Model:
    def __init__(self, weights):
        self.w = weights
        self.c = weights.cfg
        self.reset()
        self.trace = []  # per token: list of (layer, [experts])

    def reset(self):
        c = self.c
        self.conv_state = {}
        self.k_cache, self.v_cache = {}, {}
        for l, t in enumerate(self.w.layer_types):
            if t == "conv":
                self.conv_state[l] = np.zeros((c["conv_l"] - 1, c["hidden"]))
            else:
                self.k_cache[l], self.v_cache[l] = [], []

    def step(self, tid, pos):
        c, w = self.c, self.w
        D, H, KV, hd = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"]
        eps = c["norm_eps"]
        x = w.row("embed", c["vocab"], tid)
        routes = []
        for l, t in enumerate(w.layer_types):
            h = rmsnorm(x, w.vec(f"L{l}.operator_norm"), eps)
            if t == "conv":
                bcx = w.mv(f"L{l}.conv_in", 3 * D, h)
                b, cc, xx = bcx[:D], bcx[D : 2 * D], bcx[2 * D :]
                bx = b * xx
                kern = w.vec(f"L{l}.conv_kernel").reshape(D, c["conv_l"])
                buf = np.vstack([self.conv_state[l], bx[None, :]])  # oldest first
                conv = np.einsum("kd,dk->d", buf, kern)
                self.conv_state[l] = buf[1:]
                out = w.mv(f"L{l}.conv_out", D, cc * conv)
            else:
                q = (w.mv(f"L{l}.q", H * hd, h)).reshape(H, hd)
                k = (w.mv(f"L{l}.k", KV * hd, h)).reshape(KV, hd)
                v = (w.mv(f"L{l}.v", KV * hd, h)).reshape(KV, hd)
                qn, kn = w.vec(f"L{l}.q_norm"), w.vec(f"L{l}.k_norm")
                q = np.stack([rmsnorm(r, qn, eps) for r in q])
                k = np.stack([rmsnorm(r, kn, eps) for r in k])
                cos, sin = w.rope[pos, :, 0], w.rope[pos, :, 1]
                half = hd // 2

                def rot(a):
                    a1, a2 = a[:, :half], a[:, half:]
                    return np.concatenate([a1 * cos - a2 * sin, a2 * cos + a1 * sin], axis=1)

                q, k = rot(q), rot(k)
                self.k_cache[l].append(k)
                self.v_cache[l].append(v)
                K, V = np.stack(self.k_cache[l]), np.stack(self.v_cache[l])  # [T][KV][hd]
                group = H // KV
                outs = []
                for hh in range(H):
                    kv = hh // group
                    s = K[:, kv, :] @ q[hh] / np.sqrt(hd)
                    p = np.exp(s - s.max())
                    p /= p.sum()
                    outs.append(p @ V[:, kv, :])
                out = w.mv(f"L{l}.o", D, np.concatenate(outs))
            x = x + out
            h2 = rmsnorm(x, w.vec(f"L{l}.ffn_norm"), eps)
            if l < c["dense_layers"]:
                I = c["intermediate"]
                ffn = w.mv(f"L{l}.w2", D, silu(w.mv(f"L{l}.w1", I, h2)) * w.mv(f"L{l}.w3", I, h2))
            else:
                r = w.mv(f"L{l}.router", c["experts"], h2)
                sig = 1.0 / (1.0 + np.exp(-r))
                score = sig + w.vec(f"L{l}.expert_bias")
                sel = np.argsort(-score, kind="stable")[: c["top_k"]]
                wts = sig[sel]
                if c["norm_topk"]:
                    wts = wts / (wts.sum() + 1e-6)
                wts = wts * c["routed_scaling_factor"]
                ffn = np.zeros(D)
                for e, a in zip(sel, wts):
                    w1, w3, w2 = w.expert(l, int(e))
                    ffn += a * (w2 @ (silu(w1 @ h2) * (w3 @ h2)))
                routes.append((l, [int(e) for e in sel]))
            x = x + ffn
        self.trace.append(routes)
        xf = rmsnorm(x, w.vec("final_norm"), eps)
        return w.mv("embed", c["vocab"], xf)

    def generate(self, prompt, n):
        self.reset()
        self.trace = []
        logits = None
        for pos, tid in enumerate(prompt):
            logits = self.step(tid, pos)
        out, all_logits = [], [logits]
        pos = len(prompt)
        for _ in range(n):
            nxt = int(np.argmax(logits))
            out.append(nxt)
            if nxt == self.c["eos"]:
                break
            logits = self.step(nxt, pos)
            all_logits.append(logits)
            pos += 1
        return out, all_logits
