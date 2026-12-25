#!/usr/bin/env python3
"""Run GZDoom headless (or in a window), wait for a marker in the log, then stop it.

Example:
  python3 tools/run_doom.py --file build/moe.pk3 --file build/tiny.pk3 \
      --cvar moe_autorun=1 --cvar "moe_prompt_ids=1 87 104" --done MOE_DONE --log build/run.log

On a laptop with a screen, add --window to see the game instead of using Xvfb.
"""
import argparse
import shlex
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

IWADS = ["/usr/share/games/doom/freedoom2.wad", "/usr/share/games/doom/doom2.wad"]


def peak_rss_mb(log):
    """Peak resident memory (VmHWM) of the gzdoom process writing this log, in MB."""
    best = 0
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().split(b"\0")
            if not cmd or not any(b"gzdoom" in c.lower() for c in cmd[:3]) or str(log).encode() not in cmd:
                continue
            for line in (d / "status").read_text().splitlines():
                if line.startswith("VmHWM:"):
                    best = max(best, int(line.split()[1]) // 1024)
        except OSError:
            pass
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gzdoom", default=shutil.which("gzdoom") or "/opt/src/gzdoom/build/gzdoom",
                    help='command to start GZDoom, e.g. "flatpak run org.zdoom.GZDoom"')
    ap.add_argument("--iwad", default=next((p for p in IWADS if os.path.exists(p)), IWADS[0]))
    ap.add_argument("--file", action="append", default=[])
    ap.add_argument("--cvar", action="append", default=[], help="name=value")
    ap.add_argument("--done", action="append", default=[], help="stop when a log line contains this")
    ap.add_argument("--log", default="build/run.log")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--window", action="store_true")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--maxfps", type=int, default=35, help="frame cap; fewer frames leave more CPU for inference")
    ap.add_argument("--record", default=None, help="headless only: record the screen to this .mp4 with ffmpeg")
    ap.add_argument("--record-fps", type=int, default=15)
    args = ap.parse_args()

    log = Path(args.log).resolve()
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.exists():
        log.unlink()
    cmd = shlex.split(args.gzdoom) + ["-iwad", args.iwad, "-nosound", "-nomonsters", "-width", str(args.width), "-height", str(args.height),
           "+vid_fullscreen", "0", "+win_w", str(args.width), "+win_h", str(args.height),
           "+win_x", "0", "+win_y", "0", "+vid_preferbackend", "1", "+vid_maxfps", str(args.maxfps), "+screenblocks", "12", "+map", "MAP01", "+logfile", str(log)]
    for f in args.file:
        cmd += ["-file", str(Path(f).resolve())]
    for c in args.cvar:
        k, v = c.split("=", 1)
        cmd += ["+" + k, v]
    env = dict(os.environ)
    xvfb = rec = None
    if args.record:
        # our own X display, exactly the game's size, so ffmpeg can grab it
        disp = ":77"
        xvfb = subprocess.Popen(["Xvfb", disp, "-screen", "0", f"{args.width}x{args.height}x24"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        time.sleep(2)
        env["DISPLAY"] = disp
    elif not args.window:
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1024x768x24"] + cmd
    t0 = time.time()
    err = open(str(log) + ".stderr", "w")
    p = subprocess.Popen(cmd, stdout=err, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    if args.record:
        time.sleep(3)
        rec = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "x11grab", "-framerate", str(args.record_fps),
                                "-video_size", f"{args.width}x{args.height}", "-i", env["DISPLAY"] + ".0",
                                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", args.record],
                               stdin=subprocess.PIPE, start_new_session=True)
    done = None
    peak = 0
    try:
        while time.time() - t0 < args.timeout and p.poll() is None:
            time.sleep(1)
            peak = max(peak, peak_rss_mb(log))
            if log.exists():
                text = log.read_text(errors="replace")
                hit = [m for m in args.done + ["MOE_ERROR", "Script error", "Execution could not continue"] if m in text]
                if hit:
                    done = hit[0]
                    time.sleep(1)
                    break
    finally:
        if rec is not None:
            try:
                rec.communicate(b"q", timeout=30)  # ffmpeg finishes the file cleanly on "q"
            except subprocess.TimeoutExpired:
                rec.kill()
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
    if xvfb is not None:
        xvfb.terminate()
    who = "stopped by run_doom" if done or time.time() - t0 >= args.timeout else "GZDoom exited on its own"
    print(f"stopped after {time.time() - t0:.0f}s, marker={done}, exit={p.returncode}, peak_rss_mb={peak} ({who})")
    err.close()
    tail = Path(str(log) + ".stderr").read_text(errors="replace").strip().splitlines()[-8:]
    if not done and tail:
        print("gzdoom stderr (last lines):")
        for line in tail:
            print("  " + line[:300])
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            if any(k in line for k in ("MOE", "BENCH", "rror", "ZScript", "zscript")):
                print(line)


if __name__ == "__main__":
    main()
