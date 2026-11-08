r"""Privacy-safe fine-tuning: learn from a repair report's slip pattern without using private video frames.

Reads ONLY text metadata (repair report + optional .s8edits.json), generates synthetic "same problem"
videos on PUBLIC/SLIP-FREE source footage, trains from the shipped base model, and exports a LOCAL
personal ONNX model. Never reads pixels from the private film.

Usage:
  python teach_privacy_safe.py --report "D:\films\my_repair_report.txt" ^
      --public-videos "D:\public-slipfree" --app ..\Super8Fixer

  python teach_privacy_safe.py --report "...\my_repair_report.txt" ^
      --public-images "D:\public-images" --variants 3 --frames 4000 --steps 2000
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import find_ffmpeg  # noqa: E402
import slip_model as SM  # noqa: E402


EDGE_PX = 30


def load_truth(name):
    T = np.load(name + "_truth.npz")
    return int(T["H"]), T["line_row"], T["kind"]


def collect_emus(names, ff):
    normals, lines, slips = [], [], []
    for name in names:
        H, rr, kind = load_truth(name)
        norm = np.flatnonzero(kind == 0)[::2]
        real = np.flatnonzero((kind > 0) & (rr > EDGE_PX) & (rr < H - EDGE_PX))
        frames = SM.read_frames(ff, name + ".mp4", np.r_[norm, real])
        normals += [frames[t] for t in norm if t in frames]
        lines += [float(np.minimum(np.round(rr[t] * SM.MH / H), SM.MH)) for t in norm if t in frames]
        slips += [frames[t] for t in real if t in frames and frames[t].std() > 8]
        print(f"{name}: {sum(1 for t in norm if t in frames)} normal, {sum(1 for t in real if t in frames and frames[t].std() > 8)} slip")
    return normals, lines, slips


def collect_negatives(ff, sources, per_video):
    raw = []
    videos = []
    for v in sources:
        videos += sorted(glob.glob(os.path.join(v, "*.mp4"))) if os.path.isdir(v) else sorted(glob.glob(v)) or [v]
    from common import video_info
    for v in videos:
        try:
            _, _, fps, secs, _ = video_info(ff, v)
        except SystemExit:
            continue
        n = int(fps * secs)
        if n <= 0:
            continue
        idx = np.linspace(int(fps * 5), max(n - int(fps * 5), int(fps * 5) + 1), min(per_video, max(1, n - 1))).astype(int)
        frames = SM.read_frames(ff, v, np.unique(idx))
        got = [f for f in frames.values() if f.std() > 8]
        raw += got
        print(f"negative {os.path.basename(v)}: {len(got)} frames")
    return np.stack(raw) if raw else np.zeros((0, SM.MH, SM.MW, 3), np.uint8)


def main():
    ap = argparse.ArgumentParser(description="Privacy-safe fine-tune from repair report (no private frames).")
    ap.add_argument("--report", required=True, help="repair report text (metadata only)")
    ap.add_argument("--edits", help=".s8edits.json (optional)")
    ap.add_argument("--public-videos", nargs="*", default=[], help="PUBLIC slip-free source videos/folders")
    ap.add_argument("--public-images", help="PUBLIC source image folder")
    ap.add_argument("--app", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Super8Fixer"),
                    help="Super8Fixer folder (receives slip_classifier_personal.onnx)")
    ap.add_argument("--base", help="base .pt model (default: ../models/slip_classifier.pt)")
    ap.add_argument("--workdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "emu", "privacy_work"))
    ap.add_argument("--variants", type=int, default=2, help="number of emulated variants (different seeds)")
    ap.add_argument("--frames", type=int, default=4000, help="frames per variant (compressed from report timeline)")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--slip-share", type=float, default=0.8)
    ap.add_argument("--step-share", type=float, default=0.15)
    ap.add_argument("--negatives-per-video", type=int, default=250)
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    ap.add_argument("--name", default="slip_classifier_personal.onnx", help="exported ONNX name (keep *_personal for local use)")
    ap.add_argument("--ffmpeg")
    a = ap.parse_args()

    if not a.public_videos and not a.public_images:
        sys.exit("Give --public-videos and/or --public-images (NON-PRIVATE, public/licensed sources). Never your own film.")
    if not os.path.exists(a.report):
        sys.exit(f"Report not found: {a.report}")
    if a.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    ff = find_ffmpeg(a.ffmpeg)
    base = a.base or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "slip_classifier.pt"))
    if not os.path.exists(base):
        print(f"Warning: base model not found: {base} (training from scratch)")
        base = None

    os.makedirs(a.workdir, exist_ok=True)
    print("PRIVACY: reading only report/edits metadata + PUBLIC sources. No private video frames.")
    emu_names = []
    for i in range(max(1, a.variants)):
        out = os.path.join(a.workdir, f"report_like_s{i+1}")
        cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "emulate_from_report.py"),
               "--report", a.report, "--out", out, "--seed", str(i + 1),
               "--compress-to", str(a.frames), "--no-reference"]
        if a.edits:
            cmd += ["--edits", a.edits]
        if a.public_videos:
            cmd += ["--videos"] + a.public_videos
        elif a.public_images:
            cmd += ["--images", a.public_images]
        if a.ffmpeg:
            cmd += ["--ffmpeg", a.ffmpeg]
        print("\n== emulate variant", i + 1, "==")
        subprocess.run(cmd, check=True)
        emu_names.append(out)

    print("\n== collect training data ==")
    normals, lines, slips = collect_emus(emu_names, ff)
    if not normals or not slips:
        sys.exit("Not enough examples from emulated data.")
    negatives = collect_negatives(ff, a.public_videos, a.negatives_per_video) if a.public_videos else np.zeros((0, SM.MH, SM.MW, 3), np.uint8)

    pt = os.path.join(a.workdir, "slip_classifier_ft.pt")
    print(f"\n== train (steps={a.steps}, lr={a.lr}, start_from={base}) ==")
    SM.train(np.stack(normals), negatives, np.array(lines), a.steps, pt,
             start_from=base, edge=7, slips=np.stack(slips), slip_share=a.slip_share,
             step_share=a.step_share, lr=a.lr)

    # copy base operating-point metadata if present
    if base:
        meta = os.path.splitext(base)[0] + ".json"
        if os.path.exists(meta):
            shutil.copyfile(meta, os.path.splitext(pt)[0] + ".json")

    target_models = os.path.join(a.app, "models")
    os.makedirs(target_models, exist_ok=True)
    print(f"\n== export -> {target_models}\\{a.name} ==")
    subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "export_onnx.py"),
                    pt, target_models, "--name", a.name], check=True)
    print("\nDone. Local model ready (kept out of distribution zip by package.ps1 when named *_personal.onnx).")
    print("Privacy note: no private video frames were used. Do not publish a model if you consider the report/timing metadata sensitive.")


if __name__ == "__main__":
    main()
