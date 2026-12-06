"""Evaluate slip classifiers on HELD-OUT synthetic emulated videos (public sources only).

Usage:
  python evaluate_models.py out.json ../models/slip_classifier.pt slip_classifier_kf_v1.pt ...

For every emulated test video the truth file gives the true frame-line row and slip kind.
A frame counts as a positive when the frame line is inside the picture (>= EDGE_PX from
both edges), the same definition used by train_emulated.py. Predictions use the PyTorch
model directly (no onnxruntime needed). The output JSON contains TP/FP/FN, precision,
recall and F1 for every model, plus the number of sampled frames.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import slip_model as SM  # noqa: E402
from common import find_ffmpeg  # noqa: E402

EDGE_PX = 30
EMU = os.path.join(HERE, "emu")
# Held out: not used for training the kaitafilmi-profile models.
TESTS = ["emu_fixed_oregon_v2", "ia_098244_like", "michigan_98594_like_v2", "oregon_v42", "emu_fixed_098244"]
MAX_PER_CLASS = 400


def truth_frames(name):
    T = np.load(os.path.join(EMU, name + "_truth.npz"))
    H = int(T["H"])
    kind, row = T["kind"], T["line_row"]
    pos = np.flatnonzero((kind > 0) & (row > EDGE_PX) & (row < H - EDGE_PX))
    neg = np.flatnonzero(kind == 0)
    rng = np.random.default_rng(7)
    pos = rng.choice(pos, min(MAX_PER_CLASS, len(pos)), replace=False)
    neg = rng.choice(neg, min(MAX_PER_CLASS, len(neg)), replace=False)
    idx = np.sort(np.r_[pos, neg])
    is_pos = np.isin(idx, pos)
    return idx, is_pos


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out = sys.argv[1]
    model_paths = sys.argv[2:]
    ff = find_ffmpeg()
    nets = []
    for p in model_paths:
        net = SM.network()
        net.load_state_dict(torch_load(p))
        nets.append((os.path.basename(p), net.to(SM.device()).eval()))
    result = {}
    for name in TESTS:
        idx, is_pos = truth_frames(name)
        frames = SM.read_frames(ff, os.path.join(EMU, name + ".mp4"), idx)
        keep = np.array([int(t) in frames for t in idx])
        idx, is_pos = idx[keep], is_pos[keep]
        arr = np.stack([frames[int(t)] for t in idx])
        print(f"{name}: {len(idx)} frames ({int(is_pos.sum())} slip, {int((~is_pos).sum())} normal)")
        for label, net in nets:
            p = SM.predict(net, arr)
            pred = p > 0.5
            tp = int(np.sum(pred & is_pos))
            fp = int(np.sum(pred & ~is_pos))
            fn = int(np.sum(~pred & is_pos))
            tn = int(np.sum(~pred & ~is_pos))
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            key = f"{name}|{label}"
            result[key] = {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
                           "precision": round(precision, 4), "recall": round(recall, 4),
                           "f1": round(f1, 4)}
            print(f"  {label}: TP={tp} FP={fp} FN={fn}  P={precision:.3f} R={recall:.3f} F1={f1:.3f}")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("Written:", out)


def torch_load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


if __name__ == "__main__":
    main()
