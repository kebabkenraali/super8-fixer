"""Create a *synthetic* training video whose slip pattern mimics a real repair report.

Privacy-safe workflow: reads ONLY the text repair report (<video>_repair_report.txt) and
optionally .s8edits.json for which runs the user accepted. It never reads frames/pixels from
the private video. Slips are rendered onto PUBLIC source footage (images or slip-free videos),
so the resulting training data contains no private frames.

This lets you fine-tune/train on "the same kind of problem" without putting your own video into
the training set and without shipping a model trained on private pixels.

Usage:
  python emulate_from_report.py --report "C:\\...\\myfilm_repair_report.txt" \
      --videos sources_public --out emu_myfilm_like --seed 1

  # use a specific frame rate / duration if not inferring from report:
  python emulate_from_report.py --report myfilm_repair_report.txt --fps 25 --frames 46000 \
      --images C:\\public\\images --out emu_myfilm_like
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import find_ffmpeg, seconds, video_info  # noqa: E402
import emulate as E  # noqa: E402

VIDEO_FPS_DEFAULT = 25.0
FILM_FPS = E.FILM_FPS


@dataclass
class ReportRun:
    start: int
    end: int
    confidence: float
    model_p: float | None
    line_pct: float
    action: str


def parse_report(path: str, fps: float) -> list[ReportRun]:
    runs = []
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    # The current report has an "after" column at index 5, which shifts the frame line to 6.
    # finetune_from_edits.py detects the same format from the header; use the same rule here so a
    # numeric "after" is never mistaken for the frame-line percentage.
    has_after = bool(lines) and "after" in lines[0].lower()
    for row in lines[1:]:
        o = row.split()
        if len(o) < (8 if has_after else 7):
            continue
        try:
            a = int(round(seconds(o[0]) * fps))
            b = int(round(seconds(o[1]) * fps))
            frames_n = int(o[2])
            conf = float(o[3])
            mp = None if o[4] == "-" else float(o[4])
            if has_after:
                line = float(o[6])
                action = " ".join(o[7:])
            else:
                line = float(o[5])
                action = " ".join(o[6:])
        except Exception:
            continue
        if b <= a:
            b = a + max(frames_n, 1)
        runs.append(ReportRun(a, b, conf, mp, line, action))
    return runs


def load_edit_repairs(edits_path: str) -> list[tuple[int, int]]:
    """Ranges the user explicitly marked for repair in .s8edits.json (metadata only)."""
    if not os.path.exists(edits_path):
        return []
    try:
        with open(edits_path, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        return []
    out = []
    for r in d.get("runs", []):
        if r.get("repair") is True:
            out.append((int(r["start"]), int(r["end"])))
    return out


def build_slip_schedule(n: int, runs: list[ReportRun], edits_repairs: list[tuple[int, int]], rng: np.random.Generator,
                        include_splice_as_slip: bool = False):
    """Return (slip[n], kind[n]) arrays.
    kind: 0 none, 1 slide, 2 roll, 3 small, 4 irregular (matches emulate.py truth).
    """
    s = np.zeros(n, np.float32)
    kind = np.zeros(n, np.int8)

    def overlaps(a, b, ranges):
        return any(a < rb and ra < b for ra, rb in ranges)

    selected = []
    for r in runs:
        act = r.action
        if "skipped (by user)" in act or "model rejected" in act or "demoted:" in act:
            continue
        if act.startswith("skipped"):
            if not overlaps(r.start, r.end, edits_repairs):
                continue
        if not act.startswith("REPAIRED") and not overlaps(r.start, r.end, edits_repairs):
            continue
        if ("splice" in act.lower()) and not include_splice_as_slip:
            selected.append((r, True))
        else:
            selected.append((r, False))

    for r, is_splice in selected:
        a = max(0, min(n - 1, r.start))
        b = max(a + 1, min(n, r.end))
        m = b - a
        target_line = (r.line_pct / 100.0) * E.H
        base_shift = (E.PIC_H - target_line) % E.P
        if is_splice or m <= 3:
            k = 3
            prof = np.full(m, base_shift, np.float32)
        elif m > 80 and (r.model_p or 0) > 0.8 and r.confidence > 0.7:
            k = rng.choice([1, 2], p=[0.45, 0.55])
            if k == 1:
                rise = max(4, min(m, int(0.5 * VIDEO_FPS_DEFAULT)))
                prof = base_shift * np.clip((np.arange(m) + 1) / rise, 0, 1)
            else:
                v = rng.uniform(10, 90) * rng.choice([-1, 1])
                prof = (np.arange(m) * v + base_shift) % E.P
        elif r.confidence < 0.35:
            k = 4
            speed = rng.uniform(-40, 40, size=m) * (rng.random(m) < 0.55)
            prof = np.mod(np.cumsum(speed) + base_shift, E.P)
        else:
            k = rng.choice([1, 3, 4], p=[0.5, 0.25, 0.25])
            if k == 1:
                rise = max(4, min(m, int(0.5 * VIDEO_FPS_DEFAULT)))
                prof = base_shift * np.clip((np.arange(m) + 1) / rise, 0, 1)
            elif k == 3:
                prof = np.full(m, base_shift, np.float32)
            else:
                speed = rng.uniform(-50, 50, size=m) * (rng.random(m) < 0.5)
                prof = np.mod(np.cumsum(speed) + base_shift, E.P)
        s[a:b] = prof.astype(np.float32)
        kind[a:b] = k
    return s, kind


def main():
    ap = argparse.ArgumentParser(description="Privacy-safe: emulate slips from a repair report onto public sources (no private frames).")
    ap.add_argument("--report", required=True, help="text repair report (metadata only)")
    ap.add_argument("--edits", help=".s8edits.json (optional, to include user-forced repairs)")
    ap.add_argument("--images", help="PUBLIC source: folder of pictures")
    ap.add_argument("--videos", nargs="+", help="PUBLIC source: slip-free video files/folder")
    ap.add_argument("-o", "--out", default="emu_from_report")
    ap.add_argument("--fps", type=float, default=VIDEO_FPS_DEFAULT)
    ap.add_argument("--frames", type=int, help="output frame count (default: inferred from report end)")
    ap.add_argument("--compress-to", type=int, help="remap the report timeline into this many frames (keeps slip pattern/density)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--include-splice-as-slip", action="store_true", help="also emulate splice-marked runs as slips")
    ap.add_argument("--no-reference", action="store_true")
    ap.add_argument("--ffmpeg")
    a = ap.parse_args()

    if not (a.images or a.videos):
        sys.exit("Give PUBLIC --images or --videos (never your private film).")
    if not os.path.exists(a.report):
        sys.exit(f"Report not found: {a.report}")

    rng = np.random.default_rng(a.seed)
    ff = find_ffmpeg(a.ffmpeg)

    edits_path = a.edits or os.path.splitext(a.report.replace("_repair_report", ""))[0] + ".s8edits.json"
    if not os.path.exists(edits_path):
        edits_path = a.report.replace("_repair_report.txt", ".s8edits.json")

    runs = parse_report(a.report, a.fps)
    if not runs:
        sys.exit("No runs parsed from report.")
    src_n = max(r.end for r in runs) + int(10 * a.fps)
    if a.compress_to:
        n = max(int(a.compress_to), int(30 * a.fps))
        scale = n / max(src_n, 1)
        runs = [ReportRun(max(0, int(r.start * scale)), min(n, max(1, int(r.end * scale))), r.confidence, r.model_p, r.line_pct, r.action) for r in runs]
        edits_repairs = [(max(0, int(a * scale)), min(n, max(1, int(b * scale)))) for a, b in load_edit_repairs(edits_path)]
    else:
        n = a.frames or src_n
        n = max(n, int(30 * a.fps))
        edits_repairs = load_edit_repairs(edits_path)

    E.draw_geometry(rng)
    s, kind = build_slip_schedule(n, runs, edits_repairs, rng, a.include_splice_as_slip)

    if a.videos:
        videos = []
        for v in a.videos:
            videos += sorted(glob.glob(os.path.join(v, "*.mp4"))) if os.path.isdir(v) else [v]
        if not videos:
            sys.exit("No public source videos found.")
        n_film = max(2, int(n * FILM_FPS / E.VIDEO_FPS) + 2)
        scenes = E.video_scenes(ff, videos, max(10.0, n_film / FILM_FPS), rng)
        source = E.video_frames(ff, scenes, rng)
        n_film = sum(sc[2] for sc in scenes)
    else:
        images = sorted(p for e in ("jpg", "jpeg", "png")
                        for p in glob.glob(os.path.join(a.images, "**", "*." + e), recursive=True))
        if not images:
            sys.exit("No public pictures found in: " + a.images)
        n_film = max(2, int(n * FILM_FPS / E.VIDEO_FPS) + 2)
        scenes = E.image_scenes(images, max(10.0, n_film / FILM_FPS), rng)
        source = E.image_frames(scenes, rng)
        n_film = sum(sc[3] for sc in scenes)

    n = min(n, int(n_film * E.VIDEO_FPS / FILM_FPS))
    s = s[:n]
    kind = kind[:n]
    film_index = np.minimum((np.arange(n) * FILM_FPS) // E.VIDEO_FPS, n_film - 1)
    wv = E.weave(n_film, rng)
    phase = rng.uniform(-E.LINE - 10, max(E.OVER, 0) + 6)

    film = E.Film(rng, real_film=bool(a.videos))
    scanner = E.Scanner(rng)
    crf = int(rng.integers(14, 29))
    ready, scene, next_f = {}, np.zeros(n_film, np.int32), [0]

    def strip(f):
        f = min(max(f, 0), n_film - 1)
        while next_f[0] <= f:
            pic, sn = next(source)
            ready[next_f[0]] = film.frame(pic)
            scene[next_f[0]] = sn
            next_f[0] += 1
        return ready[f]

    def encoder(name):
        return subprocess.Popen([ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{E.W}x{E.H}",
                                 "-r", str(E.VIDEO_FPS), "-i", "-", "-c:v", "libx264", "-crf", str(crf),
                                 "-preset", "veryfast", "-pix_fmt", "yuv420p", name], stdin=subprocess.PIPE)

    e1 = encoder(a.out + ".mp4")
    e2 = None if a.no_reference else encoder(a.out + "_reference.mp4")
    line_row = np.zeros(n, np.float32)
    for t in range(n):
        f = int(film_index[t])
        dx, dy = int(round(wv[f, 0])), wv[f, 1]
        O0 = f * E.P + dy + phase
        e1.stdin.write(scanner(E.window(strip, O0 + float(s[t]), dx)).tobytes())
        if e2:
            e2.stdin.write(scanner(E.window(strip, O0, dx)).tobytes())
        line_row[t] = (E.PIC_H - float(s[t]) - dy - phase) % E.P
        for old in [k for k in ready if k < f - 2]:
            del ready[old]
        if t % 250 == 0:
            print(f"\rEmulating from report profile: {t}/{n}", end="", flush=True)
    e1.stdin.close(); e1.wait()
    if e2:
        e2.stdin.close(); e2.wait()
    np.savez(a.out + "_truth.npz", slip=s, kind=kind, line_row=line_row,
             film_frame=film_index, duplicate=np.r_[False, film_index[1:] == film_index[:-1]],
             weave=wv[film_index], scene=scene[film_index], P=E.P, H=E.H, line=E.LINE)
    print(f"\nDone (privacy-safe, public sources only): {a.out}.mp4 ({n} frames, slip frames {(kind > 0).sum()})")
    print("Next: python train_emulated.py {0} --negatives <public_slipfree> -o slip_classifier_ft.pt --steps 3000".format(a.out))
    print("Then: python export_onnx.py slip_classifier_ft.pt ..\\Super8Fixer\\models --name slip_classifier.onnx")


if __name__ == "__main__":
    main()
