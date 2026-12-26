#!/usr/bin/env bash
# Doom MoE on the laptop, all steps. Run from this folder:  bash laptop_run.sh
# Every step writes to build/laptop_report.txt, so the results can be checked afterwards.
# Nothing is deleted. sudo is used only for apt (you type the password yourself).
set -u
cd "$(dirname "$0")"
mkdir -p build iwad
REPORT=build/laptop_report.txt
GGUF="${GGUF:-$HOME/Downloads/moe-phase0/models/LFM2.5-8B-A1B-e3k-A-from-q8_0.gguf}"
log() { echo "$*" | tee -a "$REPORT"; }
avail_gb() { awk '/MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo; }
need_ram() {  # need_ram <GB> <step name>
  if [ "$(avail_gb)" -lt "${MIN_RAM_GB:-$1}" ]; then
    log "only $(avail_gb) GB RAM free, $2 needs ~$1 GB. Close the browser / VS Code / other apps, then run: bash laptop_run.sh"
    exit 1
  fi
}
: > "$REPORT"
log "== Doom MoE laptop run $(date)"
log "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
log "ram: $(free -h | awk '/Mem:/{print $2" total, "$7" available"}')"
log "disk free here: $(df -h . | awk 'NR==2{print $4}')"

# 1. packages
log "== 1. apt packages (freedoom, python venv)"
sudo apt-get install -y freedoom python3-venv xvfb ffmpeg >/dev/null && log "ok" || log "apt failed"
cp -n /usr/share/games/doom/freedoom2.wad iwad/ 2>/dev/null
IWAD="$PWD/iwad/freedoom2.wad"
[ -f "$IWAD" ] && log "iwad: $IWAD" || log "freedoom2.wad not found"

# 2. GZDoom 4.14: already installed, else the .deb from GitHub, else Flatpak
log "== 2. GZDoom"
GZ=""
if command -v gzdoom >/dev/null; then GZ="gzdoom"; fi
if [ -z "$GZ" ]; then
  DEB=build/gzdoom_4.14.2_amd64.deb
  if wget -q -O "$DEB" https://github.com/ZDoom/gzdoom/releases/download/g4.14.2/gzdoom_4.14.2_amd64.deb && \
     sudo apt-get install -y "./$DEB" >/dev/null; then GZ="gzdoom"; fi
fi
if [ -z "$GZ" ] && command -v flatpak >/dev/null; then
  log "using Flatpak GZDoom"
  flatpak install -y --user flathub org.zdoom.GZDoom >/dev/null && \
  flatpak override --user --filesystem="$PWD" org.zdoom.GZDoom && GZ="flatpak run org.zdoom.GZDoom"
fi
[ -n "$GZ" ] && log "gzdoom: $GZ" || { log "GZDoom not installed, stopping"; exit 1; }

# 3. python
log "== 3. python venv"
python3 -m venv .venv && . .venv/bin/activate && pip install -q numpy gguf "tokenizers<1" && log "ok" || log "pip failed"

# 4. tiny model in Doom (must print the expected ids)
python3 tools/package.py >/dev/null   # rebuild build/moe.pk3 from src/
if [ "${SKIP_TINY:-0}" != "1" ]; then
log "== 4. tiny test (expected: 116 62 6 13 104 23 66 152 184 243 222 162)"
python3 tools/package.py >/dev/null
python3 tools/run_doom.py --window --gzdoom "$GZ" --iwad "$IWAD" --file build/moe.pk3 --file build/tiny.pk3 \
  --cvar moe_autorun=1 --cvar "moe_prompt_ids=1 87 104 97 116 32 105 115 32 68 111 111 109 63" \
  --cvar moe_max_tokens=12 --done MOE_DONE --log "$PWD/build/tiny_laptop.log" --timeout 300 2>&1 | tee -a "$REPORT"
fi

# 5. GGUF tensor list
log "== 5. GGUF: $GGUF"
[ -f "$GGUF" ] || { log "GGUF not found, set GGUF=/path/to/model.gguf and run again"; exit 1; }
[ -s build/gguf_list.txt ] || python3 tools/export_gguf.py "$GGUF" --list > build/gguf_list.txt 2>&1
head -60 build/gguf_list.txt >> "$REPORT"

# 6. export (needs ~9 GB free)
log "== 6. export to build/lfm25-NN.pk3"
FREE_GB=$(df -BG . | awk 'NR==2{gsub("G","",$4); print $4}')
if [ -f build/lfm25.pk3.done ]; then log "already exported, skipping"
elif [ "$FREE_GB" -lt 10 ]; then log "only ${FREE_GB} GB free, need ~10 GB. Free some space and run again"; exit 1
else
  need_ram 2 "export"
  T0=$(date +%s)
  python3 -u tools/export_gguf.py "$GGUF" --out build/lfm25.pk3 2>&1 | tee -a "$REPORT"
  log "export exit code ${PIPESTATUS[0]} (137 = killed, usually out of RAM), took $(( $(date +%s) - T0 )) s"
  journalctl -k --since "-15 min" 2>/dev/null | grep -i -E "out of memory|oom|killed process" | tail -3 | tee -a "$REPORT"
fi

# vocab lump, so Doom can show text instead of token ids
if [ ! -f build/lfm25-vocab.pk3 ]; then
  python3 tools/export_vocab.py "$GGUF" --out build/lfm25-vocab.pk3 2>&1 | tee -a "$REPORT"
fi

# 7. NumPy check: does the exported model speak English?
[ -f build/lfm25.pk3.done ] || { log "export did not finish (if it stopped with no error, it ran out of RAM)"; exit 1; }
PROMPT="${PROMPT:-What is Doom? Answer in one sentence.}"
# LFM2.5 re-opens <think> even after an empty think block; banning <think>/</think> makes it answer directly.
# THINK=1 lets it think (much longer runs).
if [ "${THINK:-0}" = "1" ]; then BAN=""; else BAN="124901 124902"; fi
# tokenizer lumps, so Doom can turn text into ids itself (needs build/tokenizer.json, saved once from HF)
if [ ! -f build/lfm25-tok.pk3 ] && [ -f build/tokenizer.json ]; then
  python3 tools/bpe_ref.py build/tokenizer.json --export build/lfm25-tok.pk3 --tests build/tok_expected.json 2>&1 | tee -a "$REPORT"
fi
IDS=$(python3 tools/tok.py "$PROMPT")
log "prompt ids: $IDS"
if [ "${CHECK:-0}" = "1" ]; then
  log "== 7. NumPy check (slow: ~30-60 s per token)"
  python3 tools/check_model.py "build/lfm25-*.pk3" --ids "$IDS" -n 4 2>&1 | tee build/check_model.txt | tee -a "$REPORT"
  OUT=$(grep '^ids:' build/check_model.txt | cut -d' ' -f2-)
  log "numpy text: $(python3 tools/tok.py --decode "$OUT")"
else
  log "== 7. NumPy check skipped (run with CHECK=1 if Doom's text looks wrong)"
fi

# 8. the real thing: 8B MoE inside Doom
MAX_TOKENS="${MAX_TOKENS:-4}"
log "== 8. LFM2.5-8B-A1B inside Doom ($MAX_TOKENS new tokens), prompt: $PROMPT"
need_ram 2 "Doom"
CACHE_MB=${CACHE_MB:-$(awk '/MemAvailable/{m=int($2/1024)-2000; if(m>2500)m=2500; if(m<400)m=400; print m}' /proc/meminfo)}
log "expert cache: ${CACHE_MB} MB (from free RAM)"
FILES=""; for f in build/lfm25-*.pk3; do FILES="$FILES --file $f"; done
# DOOM_TOK=1: Doom tokenizes the prompt itself (moe_prompt_ids left empty); else Python's ids are passed in
if [ "${DOOM_TOK:-0}" = "1" ] && [ -f build/lfm25-tok.pk3 ]; then PIDS=""; log "tokenizer: inside Doom"; else PIDS="$IDS"; log "tokenizer: Python (tools/tok.py)"; fi
WIN="--window"; VIEW="--width 640 --height 480 --maxfps 35"; SLICE="${BUDGET:-20}"
REC=""
if [ "${RECORD:-0}" = "1" ]; then
  # recording: our own 640x480 X display, grabbed by ffmpeg
  WIN=""; VIEW="--width ${REC_W:-854} --height ${REC_H:-480} --maxfps ${MAXFPS:-20}"; SLICE="${BUDGET:-30}"
  REC="--record $PWD/build/doom_moe_raw.mp4 --record-fps ${MAXFPS:-20}"
  log "recording to build/doom_moe_raw.mp4, view: $VIEW, slice ${SLICE} ms"
elif [ "${HEADLESS:-0}" = "1" ]; then
  # Xvfb renders on the CPU: a smaller, slower-framed view leaves more of the 2 cores to the model
  WIN=""; VIEW="--width ${W:-320} --height ${H:-200} --maxfps ${MAXFPS:-15}"; SLICE="${BUDGET:-30}"
  log "headless: no Doom window (xvfb), view: $VIEW, slice ${SLICE} ms"
fi
python3 tools/run_doom.py $WIN $VIEW $REC --gzdoom "$GZ" --iwad "$IWAD" --file build/moe.pk3 $FILES --cvar moe_budget_ms=$SLICE \
  --cvar moe_autorun=1 --cvar "moe_prompt_ids=$PIDS" --cvar "moe_prompt=$PROMPT" --cvar "moe_prompt_text=$PROMPT" --cvar "moe_ban_ids=$BAN" --cvar moe_max_tokens=$MAX_TOKENS --cvar moe_cache_mb=$CACHE_MB \
  --done MOE_DONE --log "$PWD/build/real_laptop.log" --timeout 3600 2>&1 | tee -a "$REPORT"
journalctl --since "-60 min" 2>/dev/null | grep -i -E "earlyoom.*(SIGTERM|SIGKILL)|out of memory" | tail -3 | tee -a "$REPORT"
DOOM=$(grep -o 'MOE_DONE ids=.*' build/real_laptop.log | cut -d= -f2)
grep -o 'MOE_TEXT .*' build/real_laptop.log | tee -a "$REPORT"
DIDS=$(grep -o 'MOE_PROMPT_IDS .*' build/real_laptop.log | head -1 | cut -d' ' -f2-)
if [ -n "$DIDS" ]; then
  grep -o 'MOE_TOKENIZE .*' build/real_laptop.log | tee -a "$REPORT"
  if [ "$DIDS" = "$IDS" ]; then log "tokenizer check: Doom ids == Hugging Face ids"; else log "tokenizer check: MISMATCH doom=[$DIDS] hf=[$IDS]"; fi
fi
if [ -n "$REC" ] && [ -f build/doom_moe_raw.mp4 ]; then
  python3 tools/make_video.py build/doom_moe_raw.mp4 --log build/real_laptop.log --seconds "${VIDEO_SECONDS:-90}" --out build/doom_moe_fast.mp4 2>&1 | tee -a "$REPORT"
fi
log "doom text: $(python3 tools/tok.py --decode "$DOOM")"
log "== done. Report: build/laptop_report.txt"
