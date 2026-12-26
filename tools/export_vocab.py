#!/usr/bin/env python3
"""Write the tokenizer's vocabulary into a small pk3, so Doom can turn token ids into text.

  python3 tools/export_vocab.py model.gguf --out build/lfm25-vocab.pk3
  python3 tools/export_vocab.py --bytes --out build/tiny-vocab.pk3        # 256-token byte vocab (tiny test model)

Lumps:
  moe/vocab.bin   every token's UTF-8 bytes, back to back
  moe/vocab.idx   int32 offsets, vocab_size + 1 of them (token i = bin[idx[i]:idx[i+1]])
GGUF "gpt2" tokenizers store byte-level BPE strings (space = "Ġ", newline = "Ċ"); they are mapped back to bytes here.
"""
import argparse
import struct
import zipfile


def bytes_to_unicode():
    """GPT-2's byte <-> printable-character table."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def decode_tokens(tokens, types):
    dec = {c: b for b, c in bytes_to_unicode().items()}
    out = []
    for tok, typ in zip(tokens, types):
        if typ in (3, 4):  # control / user-defined: keep the literal text, e.g. <|im_end|>, <think>
            out.append(tok.encode("utf-8"))
        else:
            out.append(bytes(dec[c] if c in dec else ord(c) & 255 for c in tok))
    return out


def write(path, pieces):
    offs = [0]
    for p in pieces:
        offs.append(offs[-1] + len(p))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("moe/vocab.bin", b"".join(pieces), compress_type=zipfile.ZIP_STORED)
        z.writestr("moe/vocab.idx", struct.pack(f"<{len(offs)}i", *offs), compress_type=zipfile.ZIP_STORED)
    print(path, len(pieces), "tokens")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", nargs="?")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bytes", action="store_true")
    a = ap.parse_args()
    if a.bytes:
        write(a.out, [bytes([i]) if 32 <= i < 127 or i == 10 else b"?" for i in range(256)])
        return
    from gguf import GGUFReader
    r = GGUFReader(a.gguf)
    tokens = r.fields["tokenizer.ggml.tokens"].contents()
    tf = r.fields.get("tokenizer.ggml.token_type")
    types = tf.contents() if tf is not None else [1] * len(tokens)
    pieces = decode_tokens(tokens, types)
    for i in (207, 2992, 355, 3611):  # quick look: newline, "What", " is", " Doom" for LFM2.5
        if i < len(pieces):
            print(i, repr(pieces[i].decode("utf-8", "replace")))
    write(a.out, pieces)


if __name__ == "__main__":
    main()
