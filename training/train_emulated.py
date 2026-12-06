"""Train the shareable slip classifier on emulated videos only (emulate.py).

The model never sees anybody's own home movies, so it can be distributed with the application.

Usage:
    python emulate.py --videos sources -o emu1 --seed 1 --no-reference      (etc. with different seeds)
    python train_emulated.py emu1 emu2 emu3 -o slip_classifier.pt [--steps 3000]
    python train_emulated.py emu1 -o ft.pt --start-from ../models/slip_classifier.pt --steps 1500 --lr 3e-4
    python export_onnx.py slip_classifier.pt ../Super8Fixer/models
(emuN = the -o name of emulate.py; emuN.mp4 and emuN_truth.npz are needed)
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import slip_model as SM  # noqa: E402
from common import find_ffmpeg, seconds, video_info  # noqa: E402

EDGE_PX = 30          # a slip counts as real when the frame line is at least this far from the edges (1080 picture)


def load_truth(name):
    """(picture height, frame-line row per frame, slip kind per frame)"""
    f = name + "_truth.npz"
    if not os.path.exists(f):
        sys.exit("Truth file not found: " + f)
    T = np.load(f)
    return int(T["H"]), T["line_row"], T["kind"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("emulated", nargs="+")
    ap.add_argument("-o", "--out", default="slip_classifier.pt")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--slip-share", type=float, default=1.0,
                    help="share of positives taken from emulated slips; the rest are rolled normal frames")
    ap.add_argument("--negatives", nargs="*", default=[],
                    help="original slip-free film transfers: their frames are used as negatives as they are")
    ap.add_argument("--negatives-per-video", type=int, default=400)
    ap.add_argument("--hard-negatives", nargs="*", default=[],
                    help="slip-free PUBLIC film transfers analysed with Super8Fixer.exe (--analyze-only --no-model): "
                         "the runs of their <video>_repair_report.txt whose line is inside the picture are edges in the "
                         "picture (horizons, windows, shadows) and are used as negatives")
    ap.add_argument("--hard-weight", type=int, default=3, help="how many times every hard negative frame is added")
    ap.add_argument("--start-from", help="continue training from this PyTorch state dict (.pt)")
    ap.add_argument("--lr", type=float, default=0.002, help="learning rate (use a small value like 3e-4 for fine-tuning)")
    ap.add_argument("--step-share", type=float, default=0.25, help="share of negatives that get a brightness step without a frame line")
    ap.add_argument("--ffmpeg")
    a = ap.parse_args()
    ff = find_ffmpeg(a.ffmpeg)
    normals, lines, slips = [], [], []
    for name in a.emulated:
        H, rr, kind = load_truth(name)
        norm = np.flatnonzero(kind == 0)[::2]
        real = np.flatnonzero((kind > 0) & (rr > EDGE_PX) & (rr < H - EDGE_PX))
        frames = SM.read_frames(ff, name + ".mp4", np.r_[norm, real])
        normals += [frames[t] for t in norm]
        lines += list(np.minimum(np.round(rr[norm] * SM.MH / H), SM.MH).astype(int))  # MH: frame line hidden
        visible = [t for t in real if frames[t].std() > 8]      # in a black frame (leader) a slip does not show
        slips += [frames[t] for t in visible]
        print(f"{name}: {len(norm)} normal, {len(visible)} slip frames")
    raw = []
    videos = []
    for v in a.negatives:                 # files, folders or wildcards (cmd does not expand them)
        videos += sorted(glob.glob(os.path.join(v, "*.mp4"))) if os.path.isdir(v) else sorted(glob.glob(v)) or [v]
    for v in videos:
        _, _, fps, secs, _ = video_info(ff, v)
        n = int(fps * secs)
        idx = np.linspace(int(fps * 5), max(n - int(fps * 5), int(fps * 5) + 1), a.negatives_per_video).astype(int)
        frames = SM.read_frames(ff, v, idx)
        raw += [f for f in frames.values() if f.std() > 8]
        print(f"{os.path.basename(v)}: {len(frames)} original frames as negatives")
    hard = []
    for v in a.hard_negatives:
        rep = os.path.splitext(v)[0] + "_repair_report.txt"
        if not os.path.exists(rep):
            sys.exit(f"Repair report not found: {rep}")
        _, _, fps, _, _ = video_info(ff, v)
        idx = []
        with open(rep, encoding="utf-8") as f:
            rows = f.read().splitlines()
        has_after = bool(rows) and "after" in rows[0].lower()
        for row in rows[1:]:
            o = row.split()
            if len(o) < (8 if has_after else 7) or not o[0][0].isdigit():
                continue
            # columns: start end frames confidence model [after] line% action
            start, end, line = seconds(o[0]), seconds(o[1]), float(o[6] if has_after else o[5])
            if 5 <= line <= 95 and int(o[2]) >= 2:
                a0, b0 = int(round(start * fps)), int(round(end * fps))
                idx += np.linspace(a0, b0 - 1, min(b0 - a0, 12)).round().astype(int).tolist()
        frames = SM.read_frames(ff, v, idx) if idx else {}
        got = [f for f in frames.values() if f.std() > 8]
        hard += got * a.hard_weight
        print(f"{os.path.basename(v)}: {len(got)} edge frames as hard negatives")
    raw += hard
    negatives = np.stack(raw) if raw else np.zeros((0, SM.MH, SM.MW, 3), np.uint8)
    slips_arr = np.stack(slips) if slips else None
    SM.train(np.stack(normals), negatives, np.array(lines), a.steps, a.out,
             start_from=a.start_from, edge=7, slips=slips_arr, slip_share=a.slip_share,
             step_share=a.step_share, lr=a.lr)
    print("Model saved:", a.out)


if __name__ == "__main__":
    main()
