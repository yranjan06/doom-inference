#!/usr/bin/env python3
"""Turn the raw recording into a short clip that is easy to follow.

Not one speed for the whole thing. Using the timings from the Doom log:
  1. intro  (map + HUD + prompt appear)      slow, ~1.5x, so the prompt can be read
  2. prompt (model reads the prompt tokens)  fast, nothing new to read here
  3. answer (model writes, text grows)       medium, so each new word is visible
  4. hold   (last frame)                     a few seconds still, to read the answer
The HUD shows the real elapsed time, so the sped-up clip stays honest.

  python3 tools/make_video.py build/doom_moe_raw.mp4 --log build/real_laptop.log --seconds 90 --out build/doom_moe_fast.mp4
"""
import argparse
import re
import subprocess


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def stats(log):
    if not log:
        return None
    try:
        text = open(log, errors="replace").read()
    except OSError:
        return None
    m = re.search(r"MOE_STATS .*?total_ms=(\d+) prefill_ms=(\d+)", text)
    return (int(m.group(1)) / 1000.0, int(m.group(2)) / 1000.0) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--log", help="Doom log with MOE_STATS (for the phase timings)")
    ap.add_argument("--seconds", type=float, default=90, help="target length of the clip")
    ap.add_argument("--intro-speed", type=float, default=1.5)
    ap.add_argument("--hold", type=float, default=5, help="seconds to hold the last frame")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = duration(a.raw)
    st = stats(a.log)
    if st:
        total, prefill = st
        start = max(0.0, d - total - 1.0)          # recording ends right after MOE_DONE
        intro_end = min(d, start + 6.0)
        prefill_end = min(d, max(intro_end, start + prefill))
    else:                                           # no log: guess the split
        intro_end, prefill_end = min(d, 8.0), min(d, d * 0.35)

    budget = max(10.0, a.seconds - a.hold - intro_end / a.intro_speed)
    p_len, w_len = prefill_end - intro_end, d - prefill_end
    p_out, w_out = budget * 0.2, budget * 0.8      # most of the clip goes to the answer being written
    segs = [(0.0, intro_end, a.intro_speed),
            (intro_end, prefill_end, max(1.0, p_len / p_out) if p_len > 0 else 1.0),
            (prefill_end, d, max(1.0, w_len / w_out) if w_len > 0 else 1.0)]
    segs = [s for s in segs if s[1] - s[0] > 0.05]

    parts, labels = [], []
    for i, (t0, t1, k) in enumerate(segs):
        parts.append(f"[0:v]trim={t0:.3f}:{t1:.3f},setpts=(PTS-STARTPTS)/{k:.3f}[s{i}]")
        labels.append(f"[s{i}]")
    parts.append("".join(labels) + f"concat=n={len(segs)}:v=1:a=0,fps=30,"
                 f"tpad=stop_mode=clone:stop_duration={a.hold},scale='trunc(iw*720/ih/2)*2':720:flags=lanczos[v]")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a.raw, "-filter_complex", ";".join(parts),
                    "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-pix_fmt", "yuv420p", a.out], check=True)
    desc = ", ".join(f"{t1 - t0:.0f}s at {k:.1f}x" for t0, t1, k in segs)
    print(f"{a.out}: {d:.0f} s recording -> {duration(a.out):.0f} s clip ({desc}, then {a.hold:.0f}s hold)")


if __name__ == "__main__":
    main()
