"""Kouluta default-malli oikeilla slip-kehyksillä (korjatun parse_reportin jälkeen)."""
import subprocess
import os
import sys
import numpy as np

TRAIN_DIR = r"C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\training"
EMU_DIR = os.path.join(TRAIN_DIR, "emu")
SF_MODELS = r"C:\AI_Projektit\Kaitafilmi korjaus\super8-fixer\Super8Fixer\models"
PUB = os.path.join(EMU_DIR, "public_verified")

def check_slip_frames(name):
    """Näytä montako slip-kehystä emuloidussa truthissa on."""
    p = os.path.join(EMU_DIR, name + "_truth.npz")
    if not os.path.exists(p):
        return None
    t = np.load(p)
    kind = t["kind"]
    rr = t["line_row"]
    H = int(t["H"])
    # Sama logiikka kuin train_emulated.py: EDGE_PX = 30
    real = np.flatnonzero((kind > 0) & (rr > 30) & (rr < H - 30))
    return len(real)

def main():
    emulated = [
        "emu_fixed_098244",   # uusi, oikeilla slip-kehyksillä
    ]
    # Lisää muut jos ne on olemassa
    for extra in ["emu_fixed_oregon", "emu_fixed_baby", "emu_fixed_michigan"]:
        if os.path.exists(os.path.join(EMU_DIR, extra + ".mp4")):
            emulated.append(extra)

    print("Emuloidut videot ja slip-kehykset:")
    for name in emulated:
        n = check_slip_frames(name)
        print(f"  {name}: {n} slip-kehystä")

    emu_paths = [os.path.join(EMU_DIR, n) for n in emulated]
    out_pt = os.path.join(TRAIN_DIR, "slip_classifier_real_slips.pt")
    start_from = os.path.join(PUB, "slip_classifier_public_v2.pt")
    negatives = [os.path.join(PUB, f"e{i}.mp4") for i in range(1, 4)]

    cmd = [sys.executable, os.path.join(TRAIN_DIR, "train_emulated.py")] + emu_paths + [
        "-o", out_pt,
        "--start-from", start_from,
        "--steps", "2000",
        "--lr", "3e-4",
        "--negatives"] + negatives
    print(f"\nKomento: {' '.join(cmd)}\n")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    print(result.stdout[-800:])
    if result.returncode != 0:
        print(f"ERROR: {result.stderr[-500:]}")
        return

    # Export ONNX
    print("Exportataan ONNX...")
    export_cmd = [sys.executable, os.path.join(TRAIN_DIR, "export_onnx.py"),
                  out_pt, SF_MODELS, "--name", "slip_classifier.onnx"]
    result = subprocess.run(export_cmd, capture_output=True, text=True, timeout=600)
    print(result.stdout[-100:])
    print("\nValmis!")

if __name__ == "__main__":
    main()
