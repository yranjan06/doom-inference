#!/usr/bin/env python3
"""Plain-Python copy of the LFM2.5 tokenizer, written the same way the ZScript one is.

No regex library and no Hugging Face code: the pre-tokenizer regex is spelled out by hand, BPE works on
raw bytes and token ids. It exists to prove the hand-written algorithm gives the exact ids Hugging Face
gives, before the same algorithm is ported to ZScript. It also exports the lumps the ZScript side needs.

  python3 tools/bpe_ref.py build/tokenizer.json --test            # compare with HF on many strings
  python3 tools/bpe_ref.py build/tokenizer.json --export build/lfm25-tok.pk3
"""
import argparse
import json
import struct
import sys
import unicodedata
import zipfile

# ---- character classes, as the regex sees them -------------------------------------------------------
L, N, S, O = 1, 2, 3, 0          # letter, number, whitespace, other


def white_space(cp):
    # Unicode White_Space property (what \s means in the Rust regex crate)
    return cp in (0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85, 0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F,
                  0x3000) or 0x2000 <= cp <= 0x200A


def cls_of(cp):
    if white_space(cp):
        return S
    cat = unicodedata.category(chr(cp))
    if cat[0] == "L":
        return L
    if cat[0] == "N":
        return N
    return O


def class_ranges():
    """Runs of code points above 127 that share a class (other is the default, so not stored)."""
    out, start, cur = [], 128, cls_of(128)
    for cp in range(129, 0x110000):
        c = cls_of(cp)
        if c != cur:
            if cur != O:
                out.append((start, cp - 1, cur))
            start, cur = cp, c
    if cur != O:
        out.append((start, 0x10FFFF, cur))
    return out


# ---- GPT-2 byte <-> unicode map ------------------------------------------------------------------------
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class Tok:
    def __init__(self, path):
        t = json.load(open(path, encoding="utf-8"))
        u2b = bytes_to_unicode()
        tobytes = lambda s: bytes(u2b[ch] for ch in s)
        self.vocab = {tobytes(s): i for s, i in t["model"]["vocab"].items()}      # raw bytes -> id
        self.byte_id = [self.vocab[bytes([b])] for b in range(256)]
        self.merges = []                                                         # (a, b, result) by rank
        self.rank = {}
        for r, m in enumerate(t["model"]["merges"]):
            a, b = (m.split(" ", 1) if isinstance(m, str) else m)
            ia, ib, ic = self.vocab[tobytes(a)], self.vocab[tobytes(b)], self.vocab[tobytes(a) + tobytes(b)]
            self.merges.append((ia, ib, ic))
            self.rank[(ia, ib)] = (r, ic)
        self.added = sorted(((x["content"], x["id"]) for x in t["added_tokens"]), key=lambda p: -len(p[0]))

    # -- the pre-tokenizer regex, by hand ------------------------------------------------------------
    @staticmethod
    def split(text):
        cps = [ord(c) for c in text]
        cl = [cls_of(c) for c in cps]
        n, i, out = len(cps), 0, []
        nl = lambda k: cps[k] in (10, 13)
        while i < n:
            c, k = cl[i], cps[i]
            j = None
            # 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if k == 39 and i + 1 < n:
                nxt = text[i + 1:i + 3].lower()
                if nxt[:1] in ("s", "t", "m", "d"):
                    j = i + 2
                elif nxt in ("re", "ve", "ll"):
                    j = i + 3
            # 2. [^\r\n\p{L}\p{N}]?\p{L}+
            if j is None:
                if c == L:
                    j = i + 1
                elif c != N and not nl(i) and i + 1 < n and cl[i + 1] == L:
                    j = i + 2
                if j is not None:
                    while j < n and cl[j] == L:
                        j += 1
            # 3. \p{N}{1,3}
            if j is None and c == N:
                j = i + 1
                while j < n and j < i + 3 and cl[j] == N:
                    j += 1
            # 4. ' ?[^\s\p{L}\p{N}]+[\r\n]*'
            if j is None:
                s0 = i + 1 if (k == 32 and i + 1 < n and cl[i + 1] == O) else i
                if cl[s0] == O:
                    j = s0 + 1
                    while j < n and cl[j] == O:
                        j += 1
                    while j < n and nl(j):
                        j += 1
            if j is None:       # c is whitespace here
                e = i
                while e < n and cl[e] == S:
                    e += 1
                last_nl = max((q for q in range(i, e) if nl(q)), default=-1)
                if last_nl >= 0:                    # 5. \s*[\r\n]+
                    j = last_nl + 1
                elif e == n or e - 1 > i:           # 6. \s+(?!\S)
                    j = e if e == n else e - 1
                else:                               # 7. \s+
                    j = e
            out.append(text[i:j])
            i = j
        return out

    def bpe(self, b):
        if b in self.vocab:                         # ignore_merges: a whole known piece is one token
            return [self.vocab[b]]
        syms = [self.byte_id[x] for x in b]
        while len(syms) > 1:
            best, at = None, -1
            for p in range(len(syms) - 1):
                r = self.rank.get((syms[p], syms[p + 1]))
                if r and (best is None or r[0] < best[0]):
                    best, at = r, p
            if best is None:
                break
            syms[at:at + 2] = [best[1]]
        return syms

    def encode(self, text):
        ids, i, seg = [], 0, 0
        while i <= len(text):
            hit = None
            if i < len(text) and text[i] == "<":
                for s, tid in self.added:
                    if text.startswith(s, i):
                        hit = (s, tid)
                        break
            if hit or i == len(text):
                for piece in self.split(text[seg:i]):
                    ids += self.bpe(piece.encode("utf-8"))
                if not hit:
                    break
                ids.append(hit[1])
                i += len(hit[0])
                seg = i
            else:
                i += 1
        return ids


TESTS = [
    "What is Doom?", "What is Doom? Answer in one sentence.", "Hello world", "  leading spaces", "trailing   ",
    "tabs\tand\nnewlines\n\n\nok", "don't you're we've I'm they'll he'd IT'S", "numbers 1234567 and 3.14159",
    "e-mail: test@example.com, https://github.com/yranjan06/doom-inference", "emoji 😀🎮🔥 ok",
    "हिंदी में भी: डूम क्या है?", "日本語のテキスト", "Ünïcödé çàfé naïve", "C++ code: int x = a[i] * 2;",
    "    def f(x):\n        return x**2\n", "!!!???...", "a\r\nb\r\n\r\nc", "x  y   z    w",
    "Mixed123abc456", "'quoted' \"double\"", "100% sure, $5.00 or ₹500", "", " ", "\n", "a", "ﬁ ligature",
]


def chat(q):
    return f"<|startoftext|><|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think></think>"


def test_cases():
    cases = TESTS + [chat(x) for x in TESTS[:6]]
    import random
    random.seed(7)
    pool = (list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") * 4 + list("0123456789") * 2 +
            list(" " * 12 + "\t\n\r") + list("'\".,;:!?-_()[]{}<>/\\@#$%^&*+=|~`") +
            list("éüñçßøåœ") + list("डूमक्याहै") + list("日本語中文") + list("😀🎮🔥") + list("١٢٣²½\u00a0\u2003"))
    for _ in range(2000):
        cases.append("".join(random.choice(pool) for _ in range(random.randint(1, 40))))
    for frag in ["'s", "'S", "'ll", "'LL", "'Re", " '", "''s", "x'd", "a\n\n b", " \n x", "  \t x",
                 "1234 56789", "<|im_end|>x", "<think>a</think>", "a<b", "<|nope|>"]:
        cases.append(frag)
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokenizer")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--export")
    ap.add_argument("--tests", help="with --export: also write tok/tests.txt and the expected ids to this json")
    a = ap.parse_args()
    tok = Tok(a.tokenizer)
    if a.test:
        from tokenizers import Tokenizer
        hf = Tokenizer.from_file(a.tokenizer)
        cases = test_cases()

        bad = 0
        for s in cases:
            want = hf.encode(s, add_special_tokens=False).ids
            got = tok.encode(s)
            if want != got:
                bad += 1
                if bad <= 10:
                    print("MISMATCH", repr(s)[:80], "\n  hf ", want[:30], "\n  ref", got[:30])
        print(f"{len(cases) - bad}/{len(cases)} strings match Hugging Face")
        sys.exit(1 if bad else 0)
    if a.export:
        export(tok, a.export, a.tests)


def export(tok, path, tests_out=None):
    """Lumps for src/tok.zs. Everything is int32 little-endian unless named .txt/.bin."""
    inv = sorted(((i, b) for b, i in tok.vocab.items()))
    blob, offs = b"", [0]
    for _, b in inv:
        blob += b
        offs.append(len(blob))
    vsort = sorted(range(len(inv)), key=lambda i: inv[i][1])                 # ids by raw bytes
    recs = sorted((a, b, r, c) for r, (a, b, c) in enumerate(tok.merges))    # by (left, right)
    ranges = class_ranges()
    added = "\n".join(f"{tid} {s}" for s, tid in tok.added).encode("utf-8")
    i32 = lambda xs: struct.pack(f"<{len(xs)}i", *xs)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr("tok/merges.i32", b"".join(struct.pack("<4i", *r) for r in recs))
        z.writestr("tok/uni.i32", b"".join(struct.pack("<3i", *r) for r in ranges))
        z.writestr("tok/added.txt", added)
        z.writestr("tok/bytes.i32", i32(tok.byte_id))
        z.writestr("tok/vocab.bin", blob)
        z.writestr("tok/vocab.idx", i32(offs))
        z.writestr("tok/vsort.i32", i32(vsort))
        if tests_out:
            cases = test_cases()
            z.writestr("tok/tests.txt", "\x01".join(cases).encode("utf-8"))
            json.dump([tok.encode(c) for c in cases], open(tests_out, "w"))
    print(f"{path}: {len(recs)} merges, {len(inv)} base tokens, {len(ranges)} unicode ranges, {len(tok.added)} added tokens")

if __name__ == "__main__":
    main()
