"""Record real demo.py runs on CPU and render them as a terminal-style MP4 (backup for a live demo).

  python streaming/render_demo_video.py --run runs/kaggle_weights/runs/mbert_multi \
      --out results/phase2/final/demo_cpu.mp4

Each sentence is streamed by demo.py (--device cpu --delay D); every output line is time-stamped
as it arrives and replayed at that time. Only the model-loading wait is shortened (caption says so).
"""
import argparse
import json
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# test-set sentences: two correct sentence-boundary switches, one sentence with missed intra-sentence switches
TEST_IDS = ["zh:4329:s0", "zh:7899:s2", "zh:34:s2"]
NOISE = ("UNEXPECTED", "Loading", "Key  ", "-----", "Notes:", "can be ignored", "LOAD REPORT", "Redirects")
W, H, FS, LH, CW = 1600, 900, 18, 25, 10.8
BG, FG, DIM, ACC, GRN = (24, 26, 33), (220, 223, 228), (130, 136, 150), (255, 196, 92), (126, 211, 140)
RED = (240, 113, 113)


def record(run, delay):
    events, t0 = [], time.perf_counter()
    for rid in TEST_IDS:
        cmd = f'$ python streaming/demo.py --run RUN --device cpu --delay {delay} --id {rid}'
        events.append((time.perf_counter() - t0, cmd, "cmd"))
        p = subprocess.Popen([sys.executable, "-u", "demo.py", "--run", str(Path(run).resolve()), "--device", "cpu",
                              "--delay", str(delay), "--id", rid], cwd=Path(__file__).parent,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            line = line.rstrip("\n")
            if line.strip() and not any(n in line for n in NOISE):
                events.append((time.perf_counter() - t0, line, "out"))
        p.wait()
        events.append((time.perf_counter() - t0, "", "out"))
    return events


def compress_loading(events, max_gap=1.2):
    """Shorten waits before a table header (model loading); keep every per-word gap as recorded."""
    out, shift, prev = [], 0.0, 0.0
    for t, line, kind in events:
        gap = t - prev
        if gap > max_gap and (line.startswith(("model ", "test sentence")) or kind == "cmd"):
            shift += gap - max_gap
        prev = t
        out.append((t - shift, line, kind))
    return out


def width(ch):
    return 2 if unicodedata.east_asian_width(ch) in "WF" else 1


def render(events, out, fps=12, tail=2.5):
    mono = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", FS)
    cjk = ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", FS)
    small = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 14)
    rows = (H - 70) // LH
    dur = events[-1][0] + tail
    tmp = Path(out).with_suffix(".frames")
    tmp.mkdir(exist_ok=True)
    for f in range(int(dur * fps)):
        now = f / fps
        lines = [(l, k) for t, l, k in events if t <= now][-rows:]
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, W, 34], fill=(40, 43, 52))
        d.text((16, 9), "mBERT causal dual-head - streaming demo (real CPU run on MacBook Air M2, replayed; "
                        "model-loading wait shortened)", font=small, fill=DIM)
        y = 48
        for line, kind in lines:
            col = (ACC if kind == "cmd" else RED if ("MISSED" in line or "FALSE ALARM" in line)
                   else GRN if "correct" in line else DIM if line.startswith(("[", "model", "test sentence")) else FG)
            x = 16.0
            for ch in line:
                font = cjk if width(ch) == 2 else mono
                d.text((x, y), ch, font=font, fill=col)
                x += CW * width(ch)
            y += LH
        im.save(tmp / f"{f:05d}.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(tmp / "%05d.png"),
                    "-c:v", "h264_videotoolbox", "-b:v", "2M", "-pix_fmt", "yuv420p", str(out)], check=True)
    for p in tmp.iterdir():
        p.unlink()
    tmp.rmdir()
    return dur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--delay", type=float, default=0.3)
    args = ap.parse_args()
    ev = compress_loading(record(args.run, args.delay))
    json.dump(ev, open(Path(args.out).with_suffix(".events.json"), "w"), ensure_ascii=False, indent=1)
    print(f"rendered {render(ev, args.out):.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
