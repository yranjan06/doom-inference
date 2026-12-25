"""Doom MoE weight format: how an LFM2-MoE model is laid out inside a pk3.

Every lump is little-endian and stored uncompressed (ZIP_STORED).

  moe/config.i32        int32 header, see CONFIG_INTS (+ one layer type per layer: 0 conv, 1 attention)
  moe/config.f64        float64 header: rope_theta, norm_eps, routed_scaling_factor
  moe/rope.f64          cos/sin table, [positions][head_dim/2][cos, sin]
  w/<name>.u8           matrix rows, uint8 = round(w / scale) + 128
  w/<name>.scale        float64 per row
  v/<name>.f64          vector (norm weights, conv kernel, expert bias)
  x/L<l>E<e>.u8         one routed expert: w1 rows, then w3 rows, then w2 rows, in one lump
  x/L<l>E<e>.scale      its row scales, same order

A matvec with a uint8 matrix is y[o] = (sum_j u8[o,j] * x[j] - 128 * sum(x)) * scale[o].
"""
import struct
import zipfile

import numpy as np

CONFIG_INTS = [
    "hidden", "layers", "heads", "kv_heads", "head_dim", "intermediate", "moe_intermediate",
    "experts", "top_k", "dense_layers", "vocab", "conv_l", "eos", "bos", "norm_topk", "rope_positions",
]
ROPE_POSITIONS = 4096


def quantize_rows(w, chunk=4096):
    """Per-row int8. Done in row chunks so a 128000 x 2048 embedding stays light on RAM."""
    w = np.asarray(w)
    q = np.empty(w.shape, dtype=np.uint8)
    scale = np.empty(w.shape[0], dtype=np.float64)
    for a in range(0, w.shape[0], chunk):
        part = np.asarray(w[a : a + chunk], dtype=np.float64)
        amax = np.abs(part).max(axis=1)
        s = np.where(amax > 0, amax / 127.0, 1.0)
        q[a : a + chunk] = (np.clip(np.rint(part / s[:, None]), -127, 127).astype(np.int16) + 128).astype(np.uint8)
        scale[a : a + chunk] = s
    return q, scale


def dequantize_rows(q, scale, dtype=np.float64):
    return ((q.astype(dtype) - 128.0) * scale[:, None].astype(dtype)).astype(dtype, copy=False)


def rope_table(head_dim, theta, positions=ROPE_POSITIONS):
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    ang = np.arange(positions, dtype=np.float64)[:, None] * inv[None, :]
    return np.stack([np.cos(ang), np.sin(ang)], axis=-1)  # [pos][half][2]


# GZDoom 4.14 reads wrong bytes from lumps that sit past 2 GB in a pk3 (Phase 0 test), so
# a model is split into several pk3 files, each kept under this size.
SHARD_LIMIT = 1800 * 1024 * 1024


class Writer:
    """Writes lumps into one pk3, or into numbered shards (name-00.pk3, name-01.pk3, ...) under SHARD_LIMIT."""

    def __init__(self, path, shard=False):
        self.path, self.shard, self.n, self.size, self.files = str(path), shard, 0, 0, []
        self._open()

    def _open(self):
        name = self.path.replace(".pk3", f"-{self.n:02d}.pk3") if self.shard else self.path
        self.files.append(name)
        self.z = zipfile.ZipFile(name, "w", allowZip64=False)
        self.size = 0

    def raw(self, name, data):
        cost = len(data) + len(name) * 2 + 200
        if self.shard and self.size + cost > SHARD_LIMIT and self.size > 0:
            self.z.close()
            self.n += 1
            self._open()
        if self.size + cost > SHARD_LIMIT:
            raise ValueError(f"{name} does not fit under the 2 GB pk3 limit")
        self.z.writestr(name, data, compress_type=zipfile.ZIP_STORED)
        self.size += cost

    def config(self, cfg, layer_types):
        ints = [int(cfg[k]) for k in CONFIG_INTS] + [1 if t != "conv" else 0 for t in layer_types]
        self.raw("moe/config.i32", struct.pack(f"<{len(ints)}i", *ints))
        self.raw("moe/config.f64", struct.pack("<3d", cfg["rope_theta"], cfg["norm_eps"], cfg["routed_scaling_factor"]))
        self.raw("moe/rope.f64", rope_table(cfg["head_dim"], cfg["rope_theta"], cfg["rope_positions"]).astype("<f8").tobytes())

    def matrix(self, name, w):
        q, s = quantize_rows(w)
        self.raw(f"w/{name}.u8", q.tobytes())
        self.raw(f"w/{name}.scale", s.astype("<f8").tobytes())
        return q, s

    def vector(self, name, v):
        self.raw(f"v/{name}.f64", np.asarray(v, dtype="<f8").reshape(-1).tobytes())

    def expert(self, layer, e, w1, w3, w2):
        parts = [quantize_rows(w) for w in (w1, w3, w2)]
        self.raw(f"x/L{layer}E{e}.u8", b"".join(q.tobytes() for q, _ in parts))
        self.raw(f"x/L{layer}E{e}.scale", b"".join(s.astype("<f8").tobytes() for _, s in parts))
        return parts

    def close(self):
        self.z.close()
