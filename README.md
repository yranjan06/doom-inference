# Doom MoE
**Demo:** typing a question into Doom's console, then LFM2.5-8B-A1B answers inside the game (clock on screen is real time, video is sped up)


https://github.com/user-attachments/assets/89294ef4-0266-438d-90df-4da7120abb26


LFM2-MoE inference inside Doom (GZDoom 4.14, ZScript). Routed experts stay in the model's pk3 files and are
read into a fixed-size RAM cache only when the router picks them. Built and tested first on a cloud server
with a tiny random model and a random model at the real LFM2.5-8B-A1B size.

## What is here

| Path | What |
| --- | --- |
| `src/engine.zs` | The engine: config from lumps, int8 matvec, short conv, attention + KV cache, router, LRU expert cache |
| `src/zscript.zs` | Console commands and the scheduler (work runs in small slices on UI ticks and frames) |
| `tools/moefmt.py` | The pk3 weight format, and sharding into files under 1.8 GB |
| `tools/export_gguf.py` | Your LFM2.5-8B-A1B GGUF -> pk3 shards |
| `tools/moe_ref.py` | NumPy reference (same math, same lumps) to check the engine against |
| `tools/check_model.py` | Run the reference on exported shards, plus expert hit rate for a few cache sizes |
| `tools/tok.py` | Question -> token ids, ids -> text |
| `tools/export_vocab.py` | GGUF vocab -> `moe/vocab.bin` + `moe/vocab.idx` lumps, so Doom shows text (detokenizer) |
| `tools/run_doom.py` | Start GZDoom, wait for a log marker, stop it (`--window` to see the game, `--record out.mp4` for headless Xvfb + ffmpeg) |
| `tools/make_video.py` | Raw recording -> short clip (slow intro, fast prompt reading, medium answer, hold at the end) |
| `laptop_run.sh` | One script for the laptop: install, export, vocab, run in Doom, record, report |
| `tools/tiny_model.py`, `tools/test_export_gguf.py` | Tests (need torch + transformers) |
| `phase0/` | The lump speed benchmark mod, and `phase0/mvbench/` (8 ZScript matvec variants) |
| `build/moe.pk3` | The packed engine mod |
| `build/tiny.pk3`, `build/tiny_expected.json` | Tiny test model and the tokens it must produce |

## Server results (26 Dec 2026, Xeon 2.1 GHz, GZDoom 4.14.2 built from source, JIT on)

Correctness:
- NumPy reference vs Hugging Face `Lfm2MoeForCausalLM` (tiny random model, float): same 12 tokens, max logit diff 1.2e-6.
- Doom engine vs NumPy int8 reference: same 12 tokens, top logit equal to ~1e-15, with 32, 16, 8 and 3 cache slots.
- Cache hits/misses in Doom equal an LRU replay of the routing trace (168/32, 94/106, 44/156, 0/200).

Phase 0 (lump speed):
- `Wads.ReadLump` of one 11 MB expert: 18.8 ms first time, 4.9 ms when the file is in the OS cache.
- Copying it byte by byte into an `Array<uint8>`: ~5.4 ms per MB (57 ms per expert).
- A dot product straight from the lump string is only ~4% slower than from an array (5.4 vs 5.2 ms per MB),
  so the engine skips the copy and keeps weights in the string.
- pk3 size: a 4.3 GB zip64 pk3 is rejected ("ZIP file corrupt"), and a 2.4 GB pk3 returns wrong bytes, with no
  error, for a lump past 2 GB. A 1.6 GB pk3 reads correctly. So models are split into shards under 1.8 GB.

Real-size random model (LFM2.5-8B-A1B shapes, 5 shards, 8.5 GB):
- Resident weights loaded in 0.9 s.
- ~10.8 s per token while decoding. Expert reads took 3.0 s of a 98 s run: compute is the bottleneck, not I/O.
  The ZScript int8 matvec runs at ~5.3 ms per MB of weights, and one token touches ~1.6 GB.
- Peak RAM 2.9 GB with 169 experts cached (budget 3 GB = 292 experts).
- Longest frame slice while inferring: 29.5 ms (a cache miss). Loading has one 244 ms slice (the embedding lump).

## On your laptop

1. GZDoom 4.14 + Freedoom: install the GZDoom `.deb` from its GitHub releases, then `sudo apt install freedoom`.
2. Tiny test, no model needed:
   ```sh
   python3 tools/run_doom.py --window --file build/moe.pk3 --file build/tiny.pk3 --cvar moe_autorun=1 \
     --cvar "moe_prompt_ids=1 87 104 97 116 32 105 115 32 68 111 111 109 63" --cvar moe_max_tokens=12 --done MOE_DONE
   ```
   It must print `MOE_DONE ids=116 62 6 13 104 23 66 152 184 243 222 162`.
3. Export your GGUF (needs ~9 GB free disk, `pip install numpy gguf`):
   ```sh
   python3 tools/export_gguf.py /path/to/LFM2.5-8B-A1B.gguf --list | head -40   # check names first
   python3 tools/export_gguf.py /path/to/LFM2.5-8B-A1B.gguf --out build/lfm25.pk3
   ```
4. Check the export with NumPy before Doom (`pip install tokenizers`):
   ```sh
   IDS=$(python3 tools/tok.py "What is Doom?")
   python3 tools/check_model.py "build/lfm25-*.pk3" --ids "$IDS" -n 8
   python3 tools/tok.py --decode "<the ids it printed>"
   ```
5. In Doom: load `build/moe.pk3` and every `build/lfm25-*.pk3`, then in the console (`~`):
   `moe_prompt_ids "<ids>"`, `moe_max_tokens 8`, `moe_cache_mb 2500`, `moe`.

## Laptop results (26 Dec 2026, MacBook Air 2017, i5-5350U, 7.7 GB RAM, Linux Mint)

Model: LFM2.5-8B-A1B, exported from the user's Q8_0 GGUF to int8 pk3 (5 shards, 7.9 GB), in 392 s, peak RSS 3.8 GB.

| Run | Speed (prompt / answer) | Hit rate | Notes |
| --- | --- | --- | --- |
| First engine, headless 640x480 | 22.5 / 23.3 s per token | 56% | |
| Packed resident weights, 640x480 | 17.2 / 17.6 s per token | | |
| Same, headless 320x200 at 15 fps, slice 30 ms | 8.0 / 6.9 s per token | | CPU share ~92% |
| Video run: 854x480, 20 fps, recording on | 9.4 / 8.4 s per token | 63% | 80 tokens in 874 s, 34 GB read from pk3, 1.9 GB cache, peak RSS 3.2 GB |

Output of the video run, prompt "What is Doom? Answer in one sentence.", decoded inside Doom:
"Doom is a 1993 first-person shooter video game developed by id Software and published by Microsoft, known for
its fast-paced gameplay and iconic demons and monsters." ("published by Microsoft" is the model's mistake.)

Where the time goes (320x200 run, ms): expert matvec 143616, expert load 25225, conv 20392, dense 5966,
logits 5373, attention 4363. The int8 matvec in ZScript is the bottleneck, not disk.

Things learned on the laptop:
- earlyoom kills anything at 3% free RAM. The export reads the GGUF in 2048-row chunks to stay under it
  (newer gguf-py returns tensors as `(1,1,rows,bytes)`, which `squeeze_to()` fixes).
- Windowed GZDoom runs sometimes exited on their own (exit 0, no log, no OOM). Headless runs never did,
  so recording uses its own Xvfb display.
- Rendering steals CPU from inference: a smaller view or lower fps = faster tokens.
- LFM2.5 re-opens `<think>` even after an empty think block. `moe_ban_ids "124901 124902"` (ban `<think>`,
  `</think>`) makes it answer directly. The script does this unless `THINK=1`.
- The model may not emit `<|im_end|>` after its answer and keeps going until `moe_max_tokens`.

## Recording a video on the laptop

```sh
SKIP_TINY=1 RECORD=1 MAX_TOKENS=80 bash laptop_run.sh
```
Gives `build/doom_moe_raw.mp4` (full run) and `build/doom_moe_fast.mp4` (~90 s, 720p). Options: `PROMPT=`,
`REC_W`/`REC_H` (default 854x480), `MAXFPS` (20), `VIDEO_SECONDS` (90), `THINK=1`.
The player walks around by itself (`moe_walk`, `moe_walk_speed`), with god mode; monsters are off.
The HUD shows the expert grid (green hit, red miss, grey cached), hit rate, GB read, speed and the real elapsed
time, so a sped-up clip stays honest.

## Console variables

`moe_cache_mb` (expert cache budget), `moe_cache_slots` (exact slot count, for tests), `moe_budget_ms` (work per
slice), `moe_max_tokens`, `moe_prompt_ids`, `moe_prompt_text` (shown on the HUD), `moe_ban_ids`, `moe_hud`,
`moe_walk`, `moe_walk_speed`, `moe_autorun`, `moe_debug` (prints the routing per token).

## Not done yet

- Tokenizer (text -> ids) inside Doom. Today `tools/tok.py` does it outside and passes ids in a cvar.
  Decoding (ids -> text) already runs inside Doom.
- A cheaper scale format for expert loads (f64 scales are decoded on every load).
- Why windowed runs exit on their own.

## Credits

- doollm by Karthik Ramanathan (an LLM running inside Doom) gave the idea of using Doom as an inference runtime, and the runner structure (time-sliced RunSlice loop, console/overlay event handling) is adapted from it. The MoE engine, expert streaming, cache, tokenizer and HUD are new.
- LiquidAI for LFM2.5-8B-A1B and the LFM2-MoE architecture.
- GZDoom (ZScript and its JIT) and Freedoom.
- llama.cpp / gguf-py for the GGUF format.

Built with the help of AI coding agents.
